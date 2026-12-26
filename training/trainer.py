"""训练、加载模型与不依赖未来标签的独立预测。"""

from __future__ import annotations

import json
import multiprocessing as mp
import multiprocessing.connection
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.stats import rankdata

from dataset.build import (
    DatasetConfig,
    DEFAULT_SEQ_LEN,
    cmm_artifact_dirs,
    experiment_model_tag,
    load_model_experiment_config,
    period_name,
    sample_dir,
    save_model_experiment_config,
    label_spec,
    write_dataset_labels,
    build_panel,
    DayFeatureEngine,
    ModelConfig,
    TrainConfig,
    load_panel_meta,
    make_time_decay,
    LossType,
)
from models import CMMModel
from data.data import minute_data_dir
from training.dataset import (
    CMMSampleDataset,
    default_sample_folder,
    feature_lookback_days,
    sample_day_indices,
    split_rolling_period,
)
from utils.logger import close_logger, setup_logger, setup_run_logger


def trainModel(*args, **kwargs):
    """单 seed 训练入口，内部复用现有训练循环。"""

    return train_and_evaluate(*args, **kwargs)


def loadModel(
    checkpoint: str | Path,
    model_cfg: Optional[ModelConfig] = None,
    device: str = "cpu",
) -> Tuple[CMMModel, dict]:
    """加载验证选出的权重和预处理参数。独立预测不依赖训练进程中的变量。"""

    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = model_cfg or ModelConfig.from_dict(payload["model_cfg"])
    model = CMMModel(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, payload


def _engine_from_cfg(
    dataset_dir: str | Path,
    train_cfg: TrainConfig,
    payload: Optional[dict] = None,
) -> DayFeatureEngine:
    engine = DayFeatureEngine(
        panel_dir=dataset_dir,
        dataset_version=train_cfg.resolved_dataset_version(),
        freq=train_cfg.freq,
        seq_len=train_cfg.resolved_seq_len(),
        week_bar_days=train_cfg.week_bar_days,
        feature_nan_tolerance=train_cfg.feature_nan_tolerance,
        winsorize_method=train_cfg.winsorize_method,
        mad_n=train_cfg.mad_n,
        quantile_limits=train_cfg.quantile_limits,
        x_preprocess=train_cfg.x_preprocess,
        frozen_end=train_cfg.frozen_end,
        frozen_mad_n=train_cfg.frozen_mad_n,
        T=train_cfg.T,
        load_y=False,
        fit_frozen=payload is None,
        apply_frozen=True,
    )
    if payload is not None:
        engine.restore_preprocess(payload.get("preprocess"))
    return engine


@torch.no_grad()
def predictModel(
    model: CMMModel,
    dataset_dir: str | Path,
    day_indices: Sequence[int],
    train_cfg: TrainConfig,
    device: Optional[str] = None,
    asof_by_day: Optional[dict[int, int]] = None,
    payload: Optional[dict] = None,
) -> pd.DataFrame:
    """按决策日重算特征并打分。不读取未来收益，也不复用训练时的缓存输入。"""

    resolved = resolve_device(device or train_cfg.device)
    model.to(resolved)
    model.eval()
    engine = _engine_from_cfg(dataset_dir, train_cfg, payload=payload)
    lam = torch.from_numpy(make_time_decay(train_cfg.T, train_cfg.half_life)).to(resolved)
    rows = []
    for t in day_indices:
        asof = int(asof_by_day[t]) if asof_by_day is not None else int(t)
        computed = engine.compute_day(int(t), asof=asof)
        if computed is None:
            continue
        x = torch.from_numpy(np.ascontiguousarray(computed["x"], dtype=np.float32)).to(resolved)
        r = torch.from_numpy(np.ascontiguousarray(computed["r"], dtype=np.float32)).to(resolved)
        out = model(x, r, lam)
        rows.append(
            pd.DataFrame(
                {
                    "tradeDate": engine.dates[int(t)],
                    "secID": computed["stock_id"],
                    "alpha": out.alpha.detach().cpu().numpy().astype(np.float32),
                }
            )
        )
    if not rows:
        raise ValueError("预测日为空或当天没有有效特征")
    long_df = pd.concat(rows, ignore_index=True)
    wide = factors_to_wide(long_df.assign(y_label=np.nan))
    wide.index.name = "date"
    return wide

# ---- loss ----



def neg_ic_loss(alpha: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative cross-sectional Pearson correlation (-IC) between alpha and y."""
    a_c = alpha - alpha.mean()
    t_c = y - y.mean()
    cov = torch.sum(a_c * t_c)
    denom = torch.sqrt(torch.sum(a_c * a_c) * torch.sum(t_c * t_c) + eps)
    return -cov / denom


def mse_loss(
    alpha: torch.Tensor,
    y: torch.Tensor,
    standardize_alpha: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Cross-sectional MSE loss.

    By default (`standardize_alpha=False`), computes raw MSE between `alpha` and
    the neutralized, cross-sectionally standardized label `y`, preserving scale
    constraints on `alpha`. When `standardize_alpha=True`, both `alpha` and `y`
    are z-score standardized on the same cross-section so MSE = 2 * (1 - IC),
    equivalent to `neg_ic_loss`.
    """
    a = alpha
    t = y
    if standardize_alpha:
        a = (a - a.mean()) / torch.sqrt(torch.var(a, unbiased=False) + eps)
        t = (t - t.mean()) / torch.sqrt(torch.var(t, unbiased=False) + eps)
    return torch.mean((a - t) ** 2)


def compute_loss(
    alpha: torch.Tensor,
    y: torch.Tensor,
    loss_type: LossType = "neg_ic",
    mse_standardize_alpha: bool = False,
) -> torch.Tensor:
    if loss_type == "neg_ic":
        return neg_ic_loss(alpha, y)
    if loss_type == "mse":
        return mse_loss(alpha, y, standardize_alpha=mse_standardize_alpha)
    raise ValueError(f"Unsupported loss_type: {loss_type}")


# ---- metrics ----



@dataclass
class EvaluationSummary:
    """训练与验证阶段的截面指标及 CMM 权重统计（不含回测）。"""

    n_days: int
    mean_ic: float
    icir: float
    ic_win_rate: float
    mean_rank_ic: float
    rank_icir: float
    rank_ic_win_rate: float
    mean_weight_by_lag: Optional[np.ndarray] = None      # (T,) lag(T-1) .. lag0
    mean_abs_weight_by_lag: Optional[np.ndarray] = None  # (T,) lag(T-1) .. lag0

    def to_dict(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "n_days": self.n_days,
            "mean_ic": round(self.mean_ic, 6),
            "icir": round(self.icir, 6),
            "ic_win_rate": round(self.ic_win_rate, 6),
            "mean_rank_ic": round(self.mean_rank_ic, 6),
            "rank_icir": round(self.rank_icir, 6),
            "rank_ic_win_rate": round(self.rank_ic_win_rate, 6),
        }
        if self.mean_weight_by_lag is not None:
            payload["mean_weight_by_lag"] = [
                round(float(v), 5) for v in self.mean_weight_by_lag
            ]
        if self.mean_abs_weight_by_lag is not None:
            payload["mean_abs_weight_by_lag"] = [
                round(float(v), 5) for v in self.mean_abs_weight_by_lag
            ]
        return payload


def cross_sectional_ic(alpha: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(alpha, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    a_c = a - np.mean(a)
    t_c = t - np.mean(t)
    denom = float(np.sqrt(np.sum(a_c * a_c) * np.sum(t_c * t_c)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(a_c * t_c) / denom)


def cross_sectional_rank_ic(alpha: np.ndarray, y: np.ndarray) -> float:
    return cross_sectional_ic(rankdata(alpha), rankdata(y))


def evaluate_predictions(
    alphas: Sequence[np.ndarray],
    ys: Sequence[np.ndarray],
    weights: Optional[Sequence[np.ndarray]] = None,
) -> EvaluationSummary:
    """汇总各交易日的 IC / RankIC 及 CMM 权重按 lag 的均值。"""
    paired_ic: List[float] = []
    paired_ric: List[float] = []
    for alpha, y in zip(alphas, ys):
        a = np.asarray(alpha, dtype=np.float64)
        t = np.asarray(y, dtype=np.float64)
        keep = np.isfinite(a) & np.isfinite(t)
        if int(keep.sum()) < 2:
            continue
        paired_ic.append(cross_sectional_ic(a[keep], t[keep]))
        paired_ric.append(cross_sectional_rank_ic(a[keep], t[keep]))
    ic_arr = np.array(paired_ic, dtype=np.float64)
    ric_arr = np.array(paired_ric, dtype=np.float64)
    n_days = int(len(ic_arr))
    if n_days == 0:
        mean_ic = icir = ic_win = float("nan")
        mean_ric = ricir = ric_win = float("nan")
    else:
        mean_ic = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr, ddof=1)) if n_days > 1 else 0.0
        icir = mean_ic / ic_std if ic_std > 1e-12 else 0.0
        ic_win = float(np.mean(ic_arr > 0))

        mean_ric = float(np.mean(ric_arr))
        ric_std = float(np.std(ric_arr, ddof=1)) if n_days > 1 else 0.0
        ricir = mean_ric / ric_std if ric_std > 1e-12 else 0.0
        ric_win = float(np.mean(ric_arr > 0))

    mean_w: Optional[np.ndarray] = None
    mean_abs_w: Optional[np.ndarray] = None
    if weights is not None:
        mean_w = np.mean(np.stack([np.mean(w, axis=0) for w in weights], axis=0), axis=0)
        mean_abs_w = np.mean(
            np.stack([np.mean(np.abs(w), axis=0) for w in weights], axis=0), axis=0
        )

    return EvaluationSummary(
        n_days=n_days,
        mean_ic=mean_ic,
        icir=icir,
        ic_win_rate=ic_win,
        mean_rank_ic=mean_ric,
        rank_icir=ricir,
        rank_ic_win_rate=ric_win,
        mean_weight_by_lag=mean_w,
        mean_abs_weight_by_lag=mean_abs_w,
    )


# ---- train loop ----




@dataclass(frozen=True)
class SeedTask:
    """Execution plan for one seed in a multi-seed training run."""

    index: int
    seed: int
    device: str
    gpu_id: Optional[int]  # None when running serially without CUDA multi-GPU dispatch
    batch: int             # 0-based wave index (for logging & testing)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def resolve_device(device_str: str) -> torch.device:
    if device_str != "auto":
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _validate_model_and_data(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
) -> Tuple[str, str, ModelConfig]:
    meta = load_panel_meta(train_cfg.dataset_dir)
    n_features = len(meta["features"])
    if model_cfg.T != train_cfg.T:
        raise ValueError(
            f"model_cfg.T ({model_cfg.T}) 与 train_cfg.T ({train_cfg.T}) 不一致"
        )
    if model_cfg.input_dim != n_features:
        raise ValueError(
            f"model_cfg.input_dim ({model_cfg.input_dim}) 与数据集特征维数 ({n_features}) 不一致"
        )
    if train_cfg.epochs < 1:
        raise ValueError(f"epochs 必须 >= 1，得到 {train_cfg.epochs}")
    dataset_version = train_cfg.resolved_dataset_version()
    model_version = str(model_cfg.model_version)
    return dataset_version, model_version, model_cfg


def _resolve_seed_run_dir(
    output_dir: str | Path,
    model_tag: str,
    seed: int,
    run_name: Optional[str],
) -> Path:
    parent = Path(output_dir)
    if run_name:
        run_dir = parent / run_name
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        candidate = parent / f"{model_tag}_s{seed}_{ts}"
        idx = 1
        while candidate.exists():
            candidate = parent / f"{model_tag}_s{seed}_{ts}_{idx:02d}"
            idx += 1
        run_dir = candidate
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _allocate_ensemble_dirs(
    output_dir: str | Path,
    model_tag: str,
    seeds: Sequence[int],
    run_name: Optional[str],
) -> Tuple[List[Path], Path]:
    parent = Path(output_dir)
    if run_name:
        seed_dirs = [parent / f"{run_name}_s{s}" for s in seeds]
        ens_dir = parent / f"{run_name}_ens"
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = ts
        idx = 1
        while True:
            seed_dirs = [parent / f"{model_tag}_s{s}_{suffix}" for s in seeds]
            ens_dir = parent / f"{model_tag}_ens_{suffix}"
            if not ens_dir.exists() and not any(d.exists() for d in seed_dirs):
                break
            suffix = f"{ts}_{idx:02d}"
            idx += 1

    for d in seed_dirs:
        d.mkdir(parents=True, exist_ok=True)
    ens_dir.mkdir(parents=True, exist_ok=True)
    return seed_dirs, ens_dir


def plan_seed_schedule(
    seeds: Sequence[int],
    device: str = "auto",
    jobs_per_gpu: int = 1,
    cuda_available: Optional[bool] = None,
    gpu_count: Optional[int] = None,
) -> List[SeedTask]:
    """Plan GPU binding and batching for multi-seed training (never uses DataParallel).

    - With CUDA (`device` in `{"auto", "cuda"}`):
      bind seed `i` to `cuda:{i % gpu_count}` (on 4 GPUs: `i % 4`),
      running at most `jobs_per_gpu` concurrent processes per GPU
      (`jobs_per_gpu=1` -> 4+2 batches on 4 GPUs; `jobs_per_gpu=2` -> all 6 concurrently).
    - Without CUDA (or explicit cpu/mps/single cuda:k): run serially.
    """
    if not seeds:
        raise ValueError("seeds 不能为空")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds 包含重复值: {list(seeds)}")
    if jobs_per_gpu < 1:
        raise ValueError(f"jobs_per_gpu 必须 >= 1，得到 {jobs_per_gpu}")

    has_cuda = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    n_gpus = torch.cuda.device_count() if gpu_count is None else int(gpu_count)

    if device == "cuda" and (not has_cuda or n_gpus <= 0):
        raise RuntimeError("指定 device='cuda' 但当前环境无可用 CUDA GPU")

    if device in ("auto", "cuda") and has_cuda and n_gpus > 0:
        wave_size = n_gpus * jobs_per_gpu
        return [
            SeedTask(
                index=i,
                seed=int(s),
                device=f"cuda:{i % n_gpus}",
                gpu_id=i % n_gpus,
                batch=i // wave_size,
            )
            for i, s in enumerate(seeds)
        ]

    # Serial fallback: no CUDA or explicit single device (cpu / mps / cuda:k)
    serial_dev = str(resolve_device(device)) if device == "auto" else device
    return [
        SeedTask(
            index=i,
            seed=int(s),
            device=serial_dev,
            gpu_id=None,
            batch=i,
        )
        for i, s in enumerate(seeds)
    ]


def _sample_folder(train_cfg: TrainConfig) -> Path:
    return default_sample_folder(train_cfg.dataset_dir, train_cfg.resolved_dataset_version())


def yearly_day_splits(
    train_cfg: TrainConfig,
    year: Optional[int] = None,
) -> Tuple[List[int], List[int], List[int]]:
    """按开仓年滚动切分一期。训练和验证要求有效 y，预测只要求有效 X。"""

    folder = _sample_folder(train_cfg)
    dates = load_panel_meta(train_cfg.dataset_dir)["dates"]
    eligible_y = sample_day_indices(
        dates, folder, train_cfg.min_stocks_per_day, require_y=True
    )
    eligible_x = sample_day_indices(
        dates, folder, train_cfg.min_stocks_per_day, require_y=False
    )
    lookback = feature_lookback_days(
        freq=train_cfg.freq,
        seq_len=train_cfg.resolved_seq_len(),
        week_bar_days=train_cfg.week_bar_days,
        return_window=train_cfg.T,
    )
    predict_year = int(train_cfg.test_start_year if year is None else year)
    min_train_open_year = 2016 if train_cfg.freq == "ms" else None
    return split_rolling_year(
        dates,
        eligible_y,
        predict_year,
        purge_days=train_cfg.purge_days,
        label_end=int(train_cfg.label_end),
        lookback=lookback,
        min_train_open_year=min_train_open_year,
        max_train_years=10,
        predict_eligible=eligible_x,
    )


def period_frozen_end(
    dates: Sequence[str],
    year: int,
    train_cfg: TrainConfig,
    lookback: int,
) -> str:
    """该滚动期验证段的第一个决策日。冻结统计量只用这一天之前的样本。"""

    split = split_rolling_period(
        dates,
        year,
        label_end=int(train_cfg.label_end),
        lookback=lookback,
        min_train_open_year=2016 if train_cfg.freq == "ms" else None,
        max_train_years=10,
    )
    return str(dates[split["valid_candidates"][0]])


def fit_period_frozen_stats(train_cfg: TrainConfig, frozen_end: str) -> Optional[dict]:
    """按该期截止日估计冻结统计量。半小时截面标准化不走这一步。"""

    if train_cfg.x_preprocess != "frozen_2016":
        return None
    engine = DayFeatureEngine(
        panel_dir=train_cfg.dataset_dir,
        dataset_version=train_cfg.resolved_dataset_version(),
        freq=train_cfg.freq,
        seq_len=train_cfg.resolved_seq_len(),
        week_bar_days=train_cfg.week_bar_days,
        feature_nan_tolerance=train_cfg.feature_nan_tolerance,
        winsorize_method=train_cfg.winsorize_method,
        mad_n=train_cfg.mad_n,
        quantile_limits=train_cfg.quantile_limits,
        x_preprocess=train_cfg.x_preprocess,
        frozen_end=frozen_end,
        frozen_mad_n=train_cfg.frozen_mad_n,
        T=train_cfg.T,
        load_y=False,
        fit_frozen=True,
        apply_frozen=False,
    )
    return engine.frozen_stats


def make_day_splits(
    train_cfg: TrainConfig,
    seq_len: int,
    cache_path: Optional[str | Path] = None,
    frozen_stats: Optional[dict] = None,
) -> Tuple[CMMSampleDataset, CMMSampleDataset, CMMSampleDataset, Path]:
    """按开仓年滚动切分，并从每日样本构造训练输入。"""

    del cache_path
    folder = _sample_folder(train_cfg)
    train_idx, val_idx, test_idx = yearly_day_splits(train_cfg)
    common = dict(
        dataset_dir=train_cfg.dataset_dir,
        sample_folder=folder,
        T=train_cfg.T,
        L=seq_len,
        half_life=train_cfg.half_life,
        min_stocks=2,
        frozen_stats=frozen_stats,
    )
    return (
        CMMSampleDataset(day_indices=train_idx, require_y=True, **common),
        CMMSampleDataset(day_indices=val_idx, require_y=True, **common),
        CMMSampleDataset(day_indices=test_idx, require_y=False, **common),
        folder,
    )


def loss_on_one_day(
    model: CMMModel,
    sample: CrossSectionSample,
    device: torch.device,
    train_cfg: TrainConfig,
) -> torch.Tensor:
    out = model(
        sample.x.to(device),
        sample.r.to(device),
        sample.lam.to(device),
    )
    return compute_loss(
        out.alpha,
        sample.y.to(device),
        loss_type=train_cfg.loss_type,
        mse_standardize_alpha=train_cfg.mse_standardize_alpha,
    )


def train_one_epoch(
    model: CMMModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train_cfg: TrainConfig,
    n_steps: int,
) -> float:
    """遍历训练集。每累积 batch_days 个交易日，按需裁剪梯度并更新一次。"""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    epoch_losses: List[float] = []
    accum_count = 0
    cur_batch = train_cfg.batch_days
    for step, sample in enumerate(loader, start=1):
        if accum_count == 0:
            cur_batch = min(train_cfg.batch_days, n_steps - step + 1)
        loss = loss_on_one_day(model, sample, device, train_cfg)
        epoch_losses.append(float(loss.item()))
        (loss / cur_batch).backward()
        accum_count += 1
        if accum_count == cur_batch:
            if train_cfg.grad_clip > 0:
                if train_cfg.grad_clip_mode == "value":
                    torch.nn.utils.clip_grad_value_(model.parameters(), train_cfg.grad_clip)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
    return float(np.mean(epoch_losses))


@torch.no_grad()
def evaluate_dataset(
    model: CMMModel,
    dataset: CMMSampleDataset,
    device: torch.device,
    num_workers: int = 0,
) -> Tuple[EvaluationSummary, pd.DataFrame]:
    """在一段交易日上做前向，汇总训练/验证阶段指标并输出每日 alpha 表。"""
    model.eval()
    loader = DataLoader(dataset, batch_size=None, shuffle=False, num_workers=num_workers)

    alphas: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    weights: List[np.ndarray] = []
    factor_frames: List[pd.DataFrame] = []

    for sample in loader:
        out = model(
            sample.x.to(device),
            sample.r.to(device),
            sample.lam.to(device),
        )
        alpha_np = out.alpha.detach().cpu().numpy()
        w_np = out.w.detach().cpu().numpy()
        y_np = sample.y.numpy()

        weights.append(w_np)
        finite = np.isfinite(y_np)
        if int(finite.sum()) >= 2:
            alphas.append(alpha_np[finite])
            ys.append(y_np[finite])

        factor_frames.append(
            pd.DataFrame(
                {
                    "tradeDate": sample.date,
                    "secID": sample.stock,
                    "alpha": alpha_np.astype(np.float32),
                    "y_label": y_np.astype(np.float32),
                }
            )
        )

    summary = evaluate_predictions(alphas=alphas, ys=ys, weights=weights)
    factors_df = pd.concat(factor_frames, ignore_index=True)
    return summary, factors_df


def split_rolling_year(
    dates: Sequence[str],
    eligible: Sequence[int],
    year: int,
    purge_days: int = 11,
    *,
    label_end: int = 11,
    lookback: int = 20,
    min_train_open_year: Optional[int] = None,
    max_train_years: Optional[int] = None,
    predict_eligible: Optional[Sequence[int]] = None,
) -> Tuple[List[int], List[int], List[int]]:
    """按开仓年滚动切分。训练和验证按卖出日 purge，预测段保留全部候选决策日。

    `purge_days` 仅保留兼容旧调用；实际剔除按 `label_end` 与监督截止日逐日判断。
    回看天数由调用方按该频率的真实窗口传入，不套用示例里的固定天数。
    训练和验证使用带 y 的 eligible；预测使用 predict_eligible（默认与 eligible 相同）。
    """
    del purge_days
    split = split_rolling_period(
        dates,
        year,
        label_end=label_end,
        lookback=lookback,
        min_train_open_year=min_train_open_year,
        max_train_years=max_train_years,
    )
    supervised = {int(i) for i in eligible}
    scored = {int(i) for i in (predict_eligible if predict_eligible is not None else eligible)}
    train = [i for i in split["train"] if i in supervised]
    val = [i for i in split["valid"] if i in supervised]
    test = [i for i in split["predict"] if i in scored]
    if not train or not val or not test:
        raise ValueError(
            f"{year} 年滚动切分不足: train={len(train)}, val={len(val)}, test={len(test)}"
        )
    return train, val, test


def train_and_evaluate(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    verbose: bool = True,
    run_dir: Optional[str | Path] = None,
    cache_path: Optional[str | Path] = None,
    day_splits: Optional[Tuple[Sequence[int], Sequence[int], Sequence[int]]] = None,
    extra_split: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """单个 seed 完整训练并在测试段上输出因子与截面指标。组合回测不在本仓库内。

    Outputs saved under `runs/{experiment}/P{n}/seed{seed}/`:
      - best.pt               : best checkpoint
      - config.json           : full model/train/version config snapshot (top-level `run_dir`)
      - train.log             : timestamped training & evaluation log
      - train_metrics.json    : validation/test IC/RankIC metrics, weight stats, epoch history
      - test_factors.parquet  : test cross-sectional factors (tradeDate, secID, alpha, y_label)
    """
    device = resolve_device(train_cfg.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    set_seed(train_cfg.seed)
    seq_len = train_cfg.resolved_seq_len()

    _, model_version, model_cfg = _validate_model_and_data(model_cfg, train_cfg)
    dataset_version = train_cfg.resolved_dataset_version()
    model_tag = experiment_model_tag(train_cfg.freq, model_version, dataset_version)

    sample_folder = _sample_folder(train_cfg)
    if not sample_folder.is_dir():
        raise FileNotFoundError(f"缺少每日样本 {sample_folder}，请先执行 python -B run.py build")
    dates = load_panel_meta(train_cfg.dataset_dir)["dates"]
    lookback = feature_lookback_days(
        freq=train_cfg.freq,
        seq_len=seq_len,
        week_bar_days=train_cfg.week_bar_days,
        return_window=train_cfg.T,
    )
    if extra_split and extra_split.get("frozen_end"):
        frozen_end = str(extra_split["frozen_end"])
    elif day_splits is not None:
        frozen_end = str(dates[int(day_splits[1][0])])
    else:
        frozen_end = period_frozen_end(dates, int(train_cfg.test_start_year), train_cfg, lookback)
    train_cfg = replace(train_cfg, frozen_end=frozen_end)
    frozen_stats = fit_period_frozen_stats(train_cfg, frozen_end)

    if day_splits is None:
        train_ds, val_ds, test_ds, resolved_cache = make_day_splits(
            train_cfg, seq_len, cache_path=cache_path, frozen_stats=frozen_stats
        )
    else:
        train_idx, val_idx, test_idx = day_splits
        resolved_cache = sample_folder
        common = dict(
            dataset_dir=train_cfg.dataset_dir,
            sample_folder=sample_folder,
            T=train_cfg.T,
            L=seq_len,
            half_life=train_cfg.half_life,
            min_stocks=2,
            frozen_stats=frozen_stats,
        )
        train_ds = CMMSampleDataset(day_indices=train_idx, require_y=True, **common)
        val_ds = CMMSampleDataset(day_indices=val_idx, require_y=True, **common)
        test_ds = CMMSampleDataset(day_indices=test_idx, require_y=False, **common)

    split_info = {
        "mode": "custom" if day_splits is not None else "yearly",
        "purge_days": int(train_cfg.purge_days),
        "label_end": int(train_cfg.label_end),
        "predict_year": int(train_cfg.test_start_year),
        "train": {"n_days": len(train_ds), "start": train_ds.dates[0], "end": train_ds.dates[-1]},
        "val": {"n_days": len(val_ds), "start": val_ds.dates[0], "end": val_ds.dates[-1]},
        "test": {"n_days": len(test_ds), "start": test_ds.dates[0], "end": test_ds.dates[-1]},
    }
    if extra_split:
        split_info.update(extra_split)

    if run_dir is not None:
        out_dir = Path(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = _resolve_seed_run_dir(
            output_dir=train_cfg.output_dir,
            model_tag=model_tag,
            seed=train_cfg.seed,
            run_name=train_cfg.run_name,
        )

    ckpt_path = out_dir / "best.pt"
    log_path = out_dir / "train.log"
    config_path = out_dir / "config.json"
    metrics_path = out_dir / "train_metrics.json"
    factors_path = out_dir / "test_factors.parquet"
    pred_path = out_dir / "predict_pred.parquet"
    seed_log_path = None
    if out_dir.parent.name.startswith("P"):
        seed_log_path = Path(__file__).resolve().parents[1] / "logs" / "training" / out_dir.parent.parent.name / f"seed{train_cfg.seed}.log"

    save_model_experiment_config(
        config_path,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        dataset_version=dataset_version,
        run_dir=out_dir,
        split_info=split_info,
    )
    logger = setup_run_logger(log_path, verbose=verbose)
    seed_logger = setup_run_logger(seed_log_path, verbose=False) if seed_log_path is not None else None

    try:
        model = CMMModel(model_cfg).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
        )
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(train_cfg.epochs, 1)
            )
            if train_cfg.lr_schedule == "cosine"
            else None
        )

        best_val_ric = -float("inf")
        best_epoch = 0
        bad_epochs = 0
        history: List[Dict[str, float]] = []

        logger.info(
            "Start run=%s | model=%s | freq=%s | seed=%d | device=%s | out_dir=%s",
            out_dir.name,
            model_tag,
            train_cfg.freq,
            train_cfg.seed,
            device,
            out_dir,
        )
        logger.info(
            "样本: %s | feature_nan_tolerance=%d",
            resolved_cache,
            train_cfg.feature_nan_tolerance,
        )
        logger.info(
            "Split: train=%d (%s~%s), val=%d (%s~%s), test=%d (%s~%s), purge=%d",
            len(train_ds),
            train_ds.dates[0],
            train_ds.dates[-1],
            len(val_ds),
            val_ds.dates[0],
            val_ds.dates[-1],
            len(test_ds),
            test_ds.dates[0],
            test_ds.dates[-1],
            train_cfg.purge_days,
        )
        logger.info(
            "Input: L=%d, F=%d, T=%d, H=%.2f | layers=%d, hidden=%d | loss=%s (mse_std=%s) | "
            "abs_r=%s | x=%s (log_to=%s) | lr=%.4g (%s) | batch_days=%d | wd=%.6g | clip_%s=%.6g",
            seq_len,
            model_cfg.input_dim,
            model_cfg.T,
            train_cfg.half_life,
            model_cfg.num_layers,
            model_cfg.hidden_size,
            train_cfg.loss_type,
            train_cfg.mse_standardize_alpha,
            model_cfg.use_abs_return,
            train_cfg.x_preprocess,
            train_cfg.resolved_log_turnover(),
            train_cfg.lr,
            train_cfg.lr_schedule,
            train_cfg.batch_days,
            train_cfg.weight_decay,
            train_cfg.grad_clip_mode,
            train_cfg.grad_clip,
        )

        gen = torch.Generator().manual_seed(train_cfg.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=None,
            shuffle=True,
            num_workers=train_cfg.num_workers,
            generator=gen,
        )

        for epoch in range(1, train_cfg.epochs + 1):
            epoch_t0 = time.time()
            train_loss = train_one_epoch(
                model, train_loader, optimizer, device, train_cfg, n_steps=len(train_ds)
            )
            if scheduler is not None:
                scheduler.step()

            val_summary, _ = evaluate_dataset(
                model,
                val_ds,
                device,
                num_workers=train_cfg.num_workers,
            )
            epoch_sec = time.time() - epoch_t0
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_ic": val_summary.mean_ic,
                    "val_rank_ic": val_summary.mean_rank_ic,
                    "val_rank_icir": val_summary.rank_icir,
                }
            )

            improved = np.isfinite(val_summary.mean_rank_ic) and (
                val_summary.mean_rank_ic > best_val_ric
            )
            epoch_msg = (
                f"P seed{train_cfg.seed} 第 {epoch} 轮，训练损失 {train_loss:.4f}，"
                f"训练日 {len(train_ds)}，验证日 {len(val_ds)}，"
                f"验证 RankIC {val_summary.mean_rank_ic:+.4f}，耗时 {epoch_sec:.1f} 秒"
                + ("，保存最佳模型" if improved else "")
            )
            logger.info(epoch_msg)
            if seed_logger is not None:
                seed_logger.info(epoch_msg)

            if improved:
                best_val_ric = val_summary.mean_rank_ic
                best_epoch = epoch
                bad_epochs = 0
                engine = DayFeatureEngine(
                    panel_dir=train_cfg.dataset_dir,
                    dataset_version=dataset_version,
                    freq=train_cfg.freq,
                    seq_len=seq_len,
                    week_bar_days=train_cfg.week_bar_days,
                    feature_nan_tolerance=train_cfg.feature_nan_tolerance,
                    winsorize_method=train_cfg.winsorize_method,
                    mad_n=train_cfg.mad_n,
                    quantile_limits=train_cfg.quantile_limits,
                    x_preprocess=train_cfg.x_preprocess,
                    frozen_end=train_cfg.frozen_end,
                    frozen_mad_n=train_cfg.frozen_mad_n,
                    T=train_cfg.T,
                    fit_frozen=False,
                    apply_frozen=True,
                )
                if frozen_stats is not None:
                    engine.frozen_stats = frozen_stats
                torch.save(
                    {
                        "model_name": model_tag,
                        "dataset_version": dataset_version,
                        "model_version": model_version,
                        "seed": train_cfg.seed,
                        "model_state": model.state_dict(),
                        "model_cfg": asdict(model_cfg),
                        "train_cfg": asdict(train_cfg),
                        "best_epoch": best_epoch,
                        "best_val_rank_ic": best_val_ric,
                        "preprocess": engine.preprocess_payload(),
                        "stocks": load_panel_meta(train_cfg.dataset_dir)["stocks"],
                    },
                    ckpt_path,
                )
            else:
                bad_epochs += 1
                if bad_epochs >= train_cfg.patience:
                    logger.info(
                        "[s%d] Early stopping at epoch %d (best_epoch=%d, best_val_RankIC=%+.4f)",
                        train_cfg.seed,
                        epoch,
                        best_epoch,
                        best_val_ric,
                    )
                    break

        if best_epoch == 0 or not ckpt_path.is_file():
            raise RuntimeError(
                f"训练未产生有限的验证集 RankIC（可能出现 NaN/Inf），未保存 checkpoint: {ckpt_path}"
            )
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

        val_summary, _ = evaluate_dataset(
            model, val_ds, device, num_workers=train_cfg.num_workers
        )
        test_summary, test_factors_df = evaluate_dataset(
            model, test_ds, device, num_workers=train_cfg.num_workers
        )

        factors_tmp = factors_path.with_name(f"{factors_path.name}.tmp.{os.getpid()}")
        test_factors_df.to_parquet(factors_tmp, index=False)
        os.replace(factors_tmp, factors_path)
        wide = factors_to_wide(test_factors_df)
        wide.index.name = "date"
        wide_tmp = pred_path.with_name(f"{pred_path.name}.tmp.{os.getpid()}")
        wide.to_parquet(wide_tmp, index=True)
        os.replace(wide_tmp, pred_path)

        result: Dict[str, object] = {
            "model_name": model_tag,
            "dataset_version": dataset_version,
            "model_version": model_version,
            "freq": train_cfg.freq,
            "seed": train_cfg.seed,
            "device": str(device),
            "run_dir": str(out_dir),
            "cache_dir": str(resolved_cache),
            "checkpoint": str(ckpt_path),
            "factors_file": str(factors_path),
            "log_file": str(log_path),
            "config_file": str(config_path),
            "split": split_info,
            "best_epoch": best_epoch,
            "val": val_summary.to_dict(),
            "test": test_summary.to_dict(),
            "model_cfg": asdict(model_cfg),
            "train_cfg": asdict(train_cfg),
            "history": history,
        }

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        logger.info(
            "[TEST:%s:s%d] %s best_epoch=%d | IC=%+.4f (IR=%+.2f, win=%.1f%%) | "
            "RankIC=%+.4f (IR=%+.2f, win=%.1f%%)",
            train_cfg.freq,
            train_cfg.seed,
            model_tag,
            best_epoch,
            test_summary.mean_ic,
            test_summary.icir,
            test_summary.ic_win_rate * 100.0,
            test_summary.mean_rank_ic,
            test_summary.rank_icir,
            test_summary.rank_ic_win_rate * 100.0,
        )
        if test_summary.mean_weight_by_lag is not None:
            weights_20 = [round(float(v), 6) for v in test_summary.mean_weight_by_lag]
            abs_weights_20 = (
                [round(float(v), 6) for v in test_summary.mean_abs_weight_by_lag]
                if test_summary.mean_abs_weight_by_lag is not None
                else []
            )
            weight_msg = (
                f"seed{train_cfg.seed} 生产alpha的20个日权重 mean_w={weights_20} mean_abs_w={abs_weights_20}"
            )
            logger.info(weight_msg)
            if seed_logger is not None:
                seed_logger.info(weight_msg)
            done_msg = (
                f"seed{train_cfg.seed} 预测完成，预测日 {test_ds.dates[0]}~{test_ds.dates[-1]}，"
                f"证券 {test_factors_df['secID'].nunique()}，有效分数 {int(np.isfinite(test_factors_df['alpha']).sum())}，"
                f"最佳轮次 {best_epoch}"
            )
            logger.info(done_msg)
            if seed_logger is not None:
                seed_logger.info(done_msg)
        logger.info(
            "Saved artifacts: ckpt=%s, factors=%s (%d rows), metrics=%s, config=%s",
            ckpt_path.name,
            factors_path.name,
            len(test_factors_df),
            metrics_path.name,
            config_path.name,
        )
        return result
    finally:
        close_logger(logger)
        if seed_logger is not None:
            close_logger(seed_logger)


def _run_seed_worker(
    model_cfg: ModelConfig,
    seed_train_cfg: TrainConfig,
    seed_dir: str,
    cache_path: str,
    verbose: bool,
    day_splits: Optional[Tuple[List[int], List[int], List[int]]] = None,
    extra_split: Optional[Dict[str, object]] = None,
) -> None:
    """Top-level spawn worker for training a single seed on its bound GPU."""
    train_and_evaluate(
        model_cfg=model_cfg,
        train_cfg=seed_train_cfg,
        verbose=verbose,
        run_dir=Path(seed_dir),
        cache_path=Path(cache_path),
        day_splits=day_splits,
        extra_split=extra_split,
    )


def average_seed_factors(factor_paths: Sequence[str | Path]) -> pd.DataFrame:
    """Equal-weight average of test `alpha` across seeds grouped by `(tradeDate, secID)`."""
    if not factor_paths:
        raise ValueError("factor_paths 不能为空")

    frames: List[pd.DataFrame] = []
    base_keys: Optional[pd.DataFrame] = None
    for p in factor_paths:
        df = pd.read_parquet(p)
        expected_cols = ["tradeDate", "secID", "alpha", "y_label"]
        if list(df.columns) != expected_cols:
            raise ValueError(f"因子文件列不匹配 {p}: {list(df.columns)}")
        df = df.sort_values(["tradeDate", "secID"], kind="mergesort").reset_index(drop=True)
        if df.duplicated(subset=["tradeDate", "secID"]).any():
            raise ValueError(f"因子文件存在重复 (tradeDate, secID): {p}")
        keys = df[["tradeDate", "secID"]]
        if base_keys is None:
            base_keys = keys
        elif len(keys) != len(base_keys) or not keys.equals(base_keys):
            raise ValueError(f"不同 seed 的测试集 (tradeDate, secID) 不一致: {p}")
        frames.append(df)

    assert base_keys is not None
    alpha_stack = np.stack([f["alpha"].to_numpy(dtype=np.float64) for f in frames], axis=0)
    if not np.isfinite(alpha_stack).all():
        raise ValueError("存在非有限测试集 alpha，无法集成")
    ens_alpha = np.mean(alpha_stack, axis=0).astype(np.float32)

    y_ref = frames[0]["y_label"].to_numpy(dtype=np.float64)
    for f in frames[1:]:
        if not np.allclose(
            f["y_label"].to_numpy(dtype=np.float64), y_ref, atol=1e-6, equal_nan=True
        ):
            raise ValueError("不同 seed 的测试集 y_label 不一致")

    return pd.DataFrame(
        {
            "tradeDate": base_keys["tradeDate"].to_numpy(),
            "secID": base_keys["secID"].to_numpy(),
            "alpha": ens_alpha,
            "y_label": frames[0]["y_label"].to_numpy(dtype=np.float32),
        }
    )


def factors_to_wide(factors: pd.DataFrame) -> pd.DataFrame:
    """日期 × 通联 secID 的因子宽表。index 为 int YYYYMMDD，缺样本为 NaN。"""
    dates = (
        factors["tradeDate"]
        .astype(str)
        .str.replace("-", "", regex=False)
        .str.slice(0, 8)
        .astype("int64")
    )
    wide = factors.assign(tradeDate=dates).pivot(
        index="tradeDate", columns="secID", values="alpha"
    )
    wide = wide.sort_index()
    wide = wide.reindex(columns=sorted(wide.columns.astype(str)))
    wide.index.name = "tradeDate"
    wide.columns.name = "secID"
    return wide


def evaluate_factor_frame(factors_df: pd.DataFrame) -> EvaluationSummary:
    """Compute cross-sectional IC / RankIC summary from a `(tradeDate, secID, alpha, y_label)` table."""
    alphas: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for _, grp in factors_df.groupby("tradeDate", sort=True):
        alphas.append(grp["alpha"].to_numpy(dtype=np.float64))
        ys.append(grp["y_label"].to_numpy(dtype=np.float64))
    return evaluate_predictions(alphas=alphas, ys=ys, weights=None)


def train_ensemble(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    verbose: bool = True,
    cache_path: Optional[str | Path] = None,
    day_splits: Optional[Tuple[Sequence[int], Sequence[int], Sequence[int]]] = None,
) -> Dict[str, object]:
    """完整训练多个 seed 并按 `tradeDate + secID` 等权平均测试集 alpha 写入 `_ens` 目录。

    - 每日样本只读取一次，所有 seed 与所有 epoch 共用，禁止重复建库。
    - 每个 seed 的目录保留 `best.pt` 与 `test_factors.parquet` 供单独回测，禁止删除。
    - 仅对测试集 alpha 等权平均，不平均模型参数。
    - 多卡 CUDA 环境下通过 `spawn` 子进程按 `i % n_gpus` 绑卡并发，默认每卡 1 进程（4 卡时 4+2），
      `jobs_per_gpu=2` 时按卡并发；无 CUDA 时串行执行，不使用 DataParallel。
    """
    _, model_version, model_cfg = _validate_model_and_data(model_cfg, train_cfg)
    dataset_version = train_cfg.resolved_dataset_version()
    model_tag = experiment_model_tag(train_cfg.freq, model_version, dataset_version)
    seq_len = train_cfg.resolved_seq_len()

    tasks = plan_seed_schedule(
        seeds=train_cfg.seeds,
        device=train_cfg.device,
        jobs_per_gpu=train_cfg.jobs_per_gpu,
    )

    del cache_path, seq_len
    resolved_cache = _sample_folder(train_cfg)
    if not resolved_cache.is_dir():
        raise FileNotFoundError(f"缺少每日样本 {resolved_cache}，请先执行 python -B run.py build")
    normalized_splits: Optional[Tuple[List[int], List[int], List[int]]] = (
        ([int(i) for i in day_splits[0]], [int(i) for i in day_splits[1]], [int(i) for i in day_splits[2]])
        if day_splits is not None
        else None
    )

    seed_dirs, ens_dir = _allocate_ensemble_dirs(
        output_dir=train_cfg.output_dir,
        model_tag=model_tag,
        seeds=[t.seed for t in tasks],
        run_name=train_cfg.run_name,
    )

    ens_log_path = ens_dir / "ensemble.log"
    ens_config_path = ens_dir / "config.json"
    ens_metrics_path = ens_dir / "train_metrics.json"
    ens_factors_path = ens_dir / "test_factors.parquet"

    all_dates = load_panel_meta(train_cfg.dataset_dir)["dates"]
    if normalized_splits is not None:
        tr, va, te = normalized_splits
        split_mode = "custom"
    else:
        tr, va, te = yearly_day_splits(train_cfg)
        split_mode = "yearly"
    split_info: Dict[str, object] = {
        "mode": split_mode,
        "purge_days": int(train_cfg.purge_days),
        "train": {"n_days": len(tr), "start": all_dates[tr[0]], "end": all_dates[tr[-1]]},
        "val": {"n_days": len(va), "start": all_dates[va[0]], "end": all_dates[va[-1]]},
        "test": {"n_days": len(te), "start": all_dates[te[0]], "end": all_dates[te[-1]]},
    }

    save_model_experiment_config(
        ens_config_path,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        dataset_version=dataset_version,
        run_dir=ens_dir,
        split_info=split_info,
    )

    logger = setup_run_logger(ens_log_path, verbose=verbose)
    try:
        parallel = tasks[0].gpu_id is not None
        logger.info(
            "Start ensemble=%s | model=%s | freq=%s | seeds=%s | mode=%s | jobs_per_gpu=%d",
            ens_dir.name,
            model_tag,
            train_cfg.freq,
            [t.seed for t in tasks],
            "cuda-multiprocess" if parallel else "serial",
            train_cfg.jobs_per_gpu,
        )
        logger.info("Shared feature cache: %s", resolved_cache)

        seed_results: List[Dict[str, object]] = []

        if not parallel:
            for task, sdir in zip(tasks, seed_dirs):
                seed_t_cfg = replace(train_cfg, seed=task.seed, device=task.device)
                res = train_and_evaluate(
                    model_cfg=model_cfg,
                    train_cfg=seed_t_cfg,
                    verbose=verbose,
                    run_dir=sdir,
                    cache_path=resolved_cache,
                    day_splits=normalized_splits,
                )
                seed_results.append(res)
        else:
            ctx = mp.get_context("spawn")
            pending: List[Tuple[SeedTask, Path]] = list(zip(tasks, seed_dirs))
            active: List[Tuple[SeedTask, mp.Process]] = []
            failed: List[Tuple[int, int]] = []

            while pending or active:
                still_pending: List[Tuple[SeedTask, Path]] = []
                for task, sdir in pending:
                    assert task.gpu_id is not None
                    on_gpu = sum(1 for t, _ in active if t.gpu_id == task.gpu_id)
                    if on_gpu < train_cfg.jobs_per_gpu:
                        seed_t_cfg = replace(train_cfg, seed=task.seed, device=task.device)
                        logger.info(
                            "Launch seed=%d on %s (batch=%d, dir=%s)",
                            task.seed,
                            task.device,
                            task.batch,
                            sdir.name,
                        )
                        proc = ctx.Process(
                            target=_run_seed_worker,
                            args=(
                                model_cfg,
                                seed_t_cfg,
                                str(sdir),
                                str(resolved_cache),
                                verbose,
                                normalized_splits,
                            ),
                        )
                        proc.start()
                        active.append((task, proc))
                    else:
                        still_pending.append((task, sdir))
                pending = still_pending

                if not active:
                    break

                ready = set(mp.connection.wait([proc.sentinel for _, proc in active]))
                next_active: List[Tuple[SeedTask, mp.Process]] = []
                for task, proc in active:
                    if proc.sentinel in ready or not proc.is_alive():
                        proc.join()
                        if proc.exitcode != 0:
                            failed.append((task.seed, int(proc.exitcode or -1)))
                    else:
                        next_active.append((task, proc))
                active = next_active

                if failed:
                    for _, proc in active:
                        if proc.is_alive():
                            proc.terminate()
                    for _, proc in active:
                        proc.join(timeout=5.0)
                    raise RuntimeError(f"并行 seed 训练失败: {failed}")

            for sdir in seed_dirs:
                with open(sdir / "train_metrics.json", "r", encoding="utf-8") as f:
                    seed_results.append(json.load(f))

        # Equal-weight average of test alpha by (tradeDate, secID); keep all seed dirs intact
        factor_paths = [Path(str(res["factors_file"])) for res in seed_results]
        ens_factors_df = average_seed_factors(factor_paths)
        ens_factors_tmp = ens_factors_path.with_name(f"{ens_factors_path.name}.tmp.{os.getpid()}")
        factors_to_wide(ens_factors_df).to_parquet(ens_factors_tmp, index=True)
        os.replace(ens_factors_tmp, ens_factors_path)

        ens_summary = evaluate_factor_frame(ens_factors_df)

        result: Dict[str, object] = {
            "model_name": model_tag,
            "dataset_version": dataset_version,
            "model_version": model_version,
            "freq": train_cfg.freq,
            "run_dir": str(ens_dir),
            "cache_dir": str(resolved_cache),
            "factors_file": str(ens_factors_path),
            "log_file": str(ens_log_path),
            "config_file": str(ens_config_path),
            "split": split_info,
            "seeds": [t.seed for t in tasks],
            "seed_runs": [
                {
                    "seed": res["seed"],
                    "device": res["device"],
                    "run_dir": res["run_dir"],
                    "checkpoint": res["checkpoint"],
                    "factors_file": res["factors_file"],
                    "best_epoch": res["best_epoch"],
                    "val": res["val"],
                    "test": res["test"],
                }
                for res in seed_results
            ],
            "test": ens_summary.to_dict(),
            "model_cfg": asdict(model_cfg),
            "train_cfg": asdict(train_cfg),
        }

        with open(ens_metrics_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        logger.info(
            "[TEST:%s:ENS] %s seeds=%d | IC=%+.4f (IR=%+.2f, win=%.1f%%) | "
            "RankIC=%+.4f (IR=%+.2f, win=%.1f%%)",
            train_cfg.freq,
            model_tag,
            len(tasks),
            ens_summary.mean_ic,
            ens_summary.icir,
            ens_summary.ic_win_rate * 100.0,
            ens_summary.mean_rank_ic,
            ens_summary.rank_icir,
            ens_summary.rank_ic_win_rate * 100.0,
        )
        logger.info(
            "Saved ensemble artifacts: factors=%s (%d rows), metrics=%s, config=%s",
            ens_factors_path.name,
            len(ens_factors_df),
            ens_metrics_path.name,
            ens_config_path.name,
        )
        return result
    finally:
        close_logger(logger)


# ---- rolling ----

# Keys compared when resuming an existing seed directory so factors from incompatible configs are never mixed.
_RESUME_TRAIN_KEYS = (
    "freq",
    "T",
    "L",
    "week_bar_days",
    "half_life",
    "feature_nan_tolerance",
    "winsorize_method",
    "mad_n",
    "quantile_limits",
    "x_preprocess",
    "log_turnover",
    "frozen_end",
    "frozen_mad_n",
    "min_stocks_per_day",
    "purge_days",
    "loss_type",
    "mse_standardize_alpha",
    "epochs",
    "lr",
    "lr_schedule",
    "weight_decay",
    "grad_clip",
    "grad_clip_mode",
    "batch_days",
    "patience",
)


def _write_parquet_atomic(df: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=index)
    os.replace(tmp, path)


def _publish_seed_artifacts(run_dir: Path, train_cfg: TrainConfig) -> None:
    """把单 seed 结果同步成指南中的 best.pt 与 predict_pred.parquet。"""

    factors = run_dir / "test_factors.parquet"
    best = run_dir / "best.pt"
    if not factors.is_file() or not best.is_file():
        return
    wide = factors_to_wide(pd.read_parquet(factors))
    wide.index.name = "date"
    _write_parquet_atomic(wide, run_dir / "predict_pred.parquet", index=True)


def _normalize_val(v: object) -> object:
    if isinstance(v, tuple):
        return list(v)
    return v


def _panel_signature(dataset_dir: Path) -> dict:
    meta = load_panel_meta(dataset_dir)
    dates = list(meta["dates"])
    return {
        "n_dates": int(meta["n_dates"]),
        "n_stocks": int(meta["n_stocks"]),
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
    }


def _check_resume_compatibility(
    run_dir: Path,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    seed: int,
    label_spec_now: dict,
    panel_sig: dict,
) -> None:
    """Verify an already-completed seed directory matches the requested configuration."""
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        raise RuntimeError(
            f"已有目录 {run_dir} 缺少 config.json，无法确认配置一致性。请删掉该期目录后重跑"
        )
    with open(cfg_path, "r", encoding="utf-8") as f:
        saved = json.load(f)

    expected_model = asdict(model_cfg)
    saved_model = saved.get("model", {})
    diffs: List[str] = []
    for k, exp in expected_model.items():
        got = saved_model.get(k)
        if _normalize_val(got) != _normalize_val(exp):
            diffs.append(f"model.{k}: saved={got!r} != current={exp!r}")

    expected_train = asdict(train_cfg)
    saved_train = saved.get("train", {})
    if saved_train.get("seed") != seed:
        diffs.append(f"train.seed: saved={saved_train.get('seed')!r} != current={seed!r}")
    for k in _RESUME_TRAIN_KEYS:
        exp = expected_train.get(k)
        got = saved_train.get(k)
        if k == "L":
            exp = DEFAULT_SEQ_LEN[train_cfg.freq] if exp is None else exp
            saved_freq = saved_train.get("freq", train_cfg.freq)
            got = DEFAULT_SEQ_LEN.get(saved_freq, got) if got is None else got
        elif k == "log_turnover":
            exp = False if exp is None else bool(exp)
            got = False if got is None else bool(got)
        if _normalize_val(got) != _normalize_val(exp):
            diffs.append(f"train.{k}: saved={got!r} != current={exp!r}")

    saved_split = saved.get("split") or {}
    if saved_split.get("label_spec") != label_spec_now:
        diffs.append("split.label_spec 与当前数据集配置不一致")
    if saved_split.get("panel") != panel_sig:
        diffs.append("split.panel 与当前行情面板不一致")

    if diffs:
        summary = "; ".join(diffs[:6])
        if len(diffs) > 6:
            summary += f" ... (共 {len(diffs)} 项不一致)"
        raise RuntimeError(
            f"断点续跑冲突：目录 {run_dir} 的已有结果与当前配置不一致 ({summary})。"
            "请删掉该期目录后重跑"
        )


def _check_frozen_leakage(
    dates: Sequence[str],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    year: int,
    train_cfg: TrainConfig,
) -> None:
    if train_cfg.x_preprocess != "frozen_2016":
        return
    if not str(train_cfg.frozen_end):
        raise ValueError(f"样本外年份 {year} 缺少冻结统计量截止日")
    val_start = str(dates[val_idx[0]])
    if val_start < str(train_cfg.frozen_end):
        raise ValueError(
            f"样本外年份 {year} 对应的验证段起始日 {val_start} 早于 frozen_end={train_cfg.frozen_end!r}，"
            "会导致冻结统计量包含验证集信息"
        )
    test_start = str(dates[test_idx[0]])
    if test_start < str(train_cfg.frozen_end):
        raise ValueError(
            f"样本外年份 {year} 起始日 {test_start} 早于 frozen_end={train_cfg.frozen_end!r}，"
            "会导致冻结统计量包含测试集信息"
        )


def _run_year_seeds(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    cache_path: Path,
    out_dir: Path,
    year: int,
    day_splits: Tuple[List[int], List[int], List[int]],
    label_spec_now: dict,
    panel_sig: dict,
    overwrite: bool = False,
) -> List[Path]:
    tasks = plan_seed_schedule(
        seeds=train_cfg.seeds,
        device=train_cfg.device,
        jobs_per_gpu=train_cfg.jobs_per_gpu,
    )
    factor_paths: List[Path] = []
    todo: List[Tuple[SeedTask, Path]] = []
    for task in tasks:
        run_dir = out_dir / period_name(year, train_cfg.period_origin) / f"seed{task.seed}"
        factors = run_dir / "test_factors.parquet"
        metrics = run_dir / "train_metrics.json"
        factor_paths.append(factors)
        if not overwrite and factors.is_file() and metrics.is_file():
            _check_resume_compatibility(
                run_dir,
                model_cfg,
                train_cfg,
                seed=task.seed,
                label_spec_now=label_spec_now,
                panel_sig=panel_sig,
            )
            continue
        todo.append((task, run_dir))

    if not todo:
        return factor_paths

    parallel = todo[0][0].gpu_id is not None and len(todo) > 1
    if not parallel:
        for task, run_dir in todo:
            train_and_evaluate(
                model_cfg,
                replace(train_cfg, seed=task.seed, device=task.device),
                verbose=True,
                run_dir=run_dir,
                cache_path=cache_path,
                day_splits=day_splits,
                extra_split={
                    "label_spec": label_spec_now,
                    "panel": panel_sig,
                    "frozen_end": train_cfg.frozen_end,
                },
            )
    else:
        ctx = mp.get_context("spawn")
        pending = list(todo)
        active: List[Tuple[SeedTask, mp.Process]] = []
        failed: List[Tuple[int, int]] = []
        while pending or active:
            still_pending: List[Tuple[SeedTask, Path]] = []
            for task, sdir in pending:
                assert task.gpu_id is not None
                on_gpu = sum(1 for t, _ in active if t.gpu_id == task.gpu_id)
                if on_gpu < train_cfg.jobs_per_gpu:
                    seed_t_cfg = replace(train_cfg, seed=task.seed, device=task.device)
                    proc = ctx.Process(
                        target=_run_seed_worker,
                        args=(
                            model_cfg,
                            seed_t_cfg,
                            str(sdir),
                            str(cache_path),
                            True,
                            day_splits,
                            {
                                "label_spec": label_spec_now,
                                "panel": panel_sig,
                                "frozen_end": train_cfg.frozen_end,
                            },
                        ),
                    )
                    proc.start()
                    active.append((task, proc))
                else:
                    still_pending.append((task, sdir))
            pending = still_pending
            if not active:
                break
            ready = set(mp.connection.wait([proc.sentinel for _, proc in active]))
            next_active: List[Tuple[SeedTask, mp.Process]] = []
            for task, proc in active:
                if proc.sentinel in ready or not proc.is_alive():
                    proc.join()
                    if proc.exitcode != 0:
                        failed.append((task.seed, int(proc.exitcode or -1)))
                else:
                    next_active.append((task, proc))
            active = next_active
            if failed:
                for _, proc in active:
                    if proc.is_alive():
                        proc.terminate()
                for _, proc in active:
                    proc.join(timeout=5.0)
                raise RuntimeError(f"year={year} 并行 seed 训练失败: {failed}")

    for path in factor_paths:
        _publish_seed_artifacts(path.parent, train_cfg)
    return factor_paths


_ROOT = Path(__file__).resolve().parents[1]
DATA = _ROOT / "data"
PANEL, _, _ = cmm_artifact_dirs(_ROOT, "1", "1")
EXPERIMENTS = (
    ("day", "1"),
    ("week", "2"),
    ("ms", "3"),
    ("ms", "4"),
)
PANEL_READY = (
    "daily.npy",
    "daily_vol.npy",
    "pre_close.npy",
    "mcap.npy",
    "industry.npy",
    "bar30m.npy",
    "ms_valid.npy",
    "meta.json",
)


def dirs_for(version: str) -> tuple[Path, Path, Path]:
    return cmm_artifact_dirs(_ROOT, version, version)


def panel_has_minutes(dataset: Path) -> bool:
    bar = dataset / "bar30m.npy"
    valid = dataset / "ms_valid.npy"
    if not bar.is_file() or not valid.is_file():
        return False
    return bool(np.load(valid).any())


def ensure_panel(need_minutes: bool = False) -> None:
    daily = DATA / "LX_STK_BASIC_DAILY"
    pool = DATA / "LX_STK_POOL_BASIC" / "advanceWholeMarketNew.parquet"
    if not daily.is_dir() or not pool.is_file():
        raise SystemExit(f"离线库不在 {DATA}。请把日线库和票池放在项目的 data/ 下。")
    if need_minutes and minute_data_dir(DATA) is None:
        raise SystemExit(f"半小时训练需要 {DATA} 下未压缩的 LX_STK_BASIC_1MIN。")
    have_daily = all((PANEL / name).is_file() for name in ("daily.npy", "daily_vol.npy", "pre_close.npy", "mcap.npy", "industry.npy", "meta.json"))
    if have_daily and (not need_minutes or panel_has_minutes(PANEL)):
        print(f"已有面板 {PANEL}，跳过构建", flush=True)
        return
    print(f"从 {DATA} 构建面板到 {PANEL}", flush=True)
    build_panel(
        offline_root=DATA,
        begin_date="20060104",
        end_date=date.today().strftime("%Y%m%d"),
        dataset_dir=PANEL,
        dataset_version="1",
        skip_minutes=not need_minutes,
    )


def roll(freq: str, version: str) -> None:
    dataset, model, _result = dirs_for(version)
    experiment = f"cmm1_D{version}_T{version}"
    label_cfg = DatasetConfig.from_json(_ROOT / "configs" / "dataset" / f"D{version}.json")
    label_cfg.offline_root = str(DATA)
    label_cfg.dataset_dir = str(dataset)
    write_dataset_labels(dataset, label_cfg)
    labels_now = label_spec(label_cfg)
    panel_sig = _panel_signature(dataset)
    samples = sample_dir(dataset, version)
    model_cfg, train_cfg = load_model_experiment_config(_ROOT / "configs" / "training" / f"{experiment}.json")
    train_cfg = replace(
        train_cfg,
        freq=freq,
        dataset_dir=str(dataset),
        cache_dir=str(samples),
        output_dir=str(model),
        dataset_version=version,
        label_end=int(label_cfg.label_end),
    )
    years = list(range(int(train_cfg.test_start_year), int(train_cfg.test_end_year) + 1))

    _, _, model_cfg = _validate_model_and_data(model_cfg, train_cfg)
    dataset_version = train_cfg.resolved_dataset_version()
    seq_len = train_cfg.resolved_seq_len()
    if not samples.is_dir():
        raise FileNotFoundError(f"缺少每日样本 {samples}，请先执行 python -B run.py build --dataset {version}")
    dates = load_panel_meta(train_cfg.dataset_dir)["dates"]
    eligible_y = sample_day_indices(
        dates,
        samples,
        train_cfg.min_stocks_per_day,
        require_y=True,
    )
    eligible_x = sample_day_indices(
        dates,
        samples,
        train_cfg.min_stocks_per_day,
        require_y=False,
    )
    lookback = feature_lookback_days(
        freq=train_cfg.freq,
        seq_len=seq_len,
        week_bar_days=train_cfg.week_bar_days,
        return_window=train_cfg.T,
    )
    label_cfg_end = int(label_cfg.label_end)
    min_train_open_year = 2016 if freq == "ms" else None

    # Pre-validate all year splits and leakage guards before spending compute
    planned_splits: List[Tuple[int, Tuple[List[int], List[int], List[int]]]] = []
    for year in years:
        day_splits = split_rolling_year(
            dates,
            eligible_y,
            year,
            purge_days=train_cfg.purge_days,
            label_end=label_cfg_end,
            lookback=lookback,
            min_train_open_year=min_train_open_year,
            max_train_years=10,
            predict_eligible=eligible_x,
        )
        year_cfg = replace(
            train_cfg,
            frozen_end=period_frozen_end(dates, year, train_cfg, lookback),
        )
        _check_frozen_leakage(dates, day_splits[1], day_splits[2], year, year_cfg)
        planned_splits.append((year, day_splits))

    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_dir = out_dir
    experiment = out_dir.name
    log_dir = _ROOT / "logs" / "training" / experiment
    logger = setup_logger(log_dir / "main.log", "training", verbose=True)
    period_bounds = []
    for year, day_splits in planned_splits:
        period_bounds.append(
            {
                "period": period_name(year, train_cfg.period_origin),
                "year": int(year),
                "train": {"start": dates[day_splits[0][0]], "end": dates[day_splits[0][-1]], "n_days": len(day_splits[0])},
                "valid": {"start": dates[day_splits[1][0]], "end": dates[day_splits[1][-1]], "n_days": len(day_splits[1])},
                "predict": {"start": dates[day_splits[2][0]], "end": dates[day_splits[2][-1]], "n_days": len(day_splits[2])},
            }
        )
    split_info = {
        "mode": "yearly",
        "period_origin": int(train_cfg.period_origin),
        "years": years,
        "purge": "sell_date",
        "label_end": int(label_cfg_end),
        "lookback": int(lookback),
        "label_spec": labels_now,
        "panel": panel_sig,
        "seeds": list(train_cfg.seeds),
        "periods": period_bounds,
    }
    save_model_experiment_config(
        out_dir / "config.json",
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        dataset_version=dataset_version,
        run_dir=out_dir,
        split_info=split_info,
    )
    save_model_experiment_config(
        out_dir / "training_config.json",
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        dataset_version=dataset_version,
        run_dir=out_dir,
        split_info=split_info,
    )
    logger.info(
        "开始实验 %s，数据集 cmm/D%s，样本外 %s~%s，seed %s，回看 %d 日，标签卖出 T+%d",
        experiment,
        version,
        years[0],
        years[-1],
        list(train_cfg.seeds),
        lookback,
        label_cfg_end,
    )

    pieces = []
    seed_pieces: dict[int, list] = {int(s): [] for s in train_cfg.seeds}
    try:
        for year, day_splits in planned_splits:
            period = period_name(year, train_cfg.period_origin)
            logger.info(
                "%s 开始，train %d 日 %s~%s，valid %d 日 %s~%s，predict %d 日 %s~%s",
                period,
                len(day_splits[0]),
                dates[day_splits[0][0]],
                dates[day_splits[0][-1]],
                len(day_splits[1]),
                dates[day_splits[1][0]],
                dates[day_splits[1][-1]],
                len(day_splits[2]),
                dates[day_splits[2][0]],
                dates[day_splits[2][-1]],
            )
            factor_paths = _run_year_seeds(
                model_cfg=model_cfg,
                train_cfg=replace(
                    train_cfg,
                    frozen_end=period_frozen_end(dates, year, train_cfg, lookback),
                ),
                cache_path=samples,
                out_dir=out_dir,
                year=year,
                day_splits=day_splits,
                label_spec_now=labels_now,
                panel_sig=panel_sig,
                overwrite=False,
            )
            year_avg = factors_to_wide(average_seed_factors(factor_paths))
            period_dir = result_dir / period
            period_dir.mkdir(parents=True, exist_ok=True)
            _write_parquet_atomic(year_avg, period_dir / "ens.parquet", index=True)
            pieces.append(year_avg)
            for seed, path in zip(train_cfg.seeds, factor_paths):
                seed_wide = factors_to_wide(pd.read_parquet(path))
                seed_wide.index.name = "date"
                seed_pieces[int(seed)].append(seed_wide)
                seed_logger = setup_logger(log_dir / f"seed{seed}.log", "training", verbose=False)
                seed_logger.info("%s seed%s 预测完成，预测日 %d，证券 %d", period, seed, seed_wide.shape[0], seed_wide.shape[1])
                close_logger(seed_logger)
            logger.info("%s 集成完成，预测日 %d，证券 %d", period, year_avg.shape[0], year_avg.shape[1])
            print(
                f"{period} year {year} days {year_avg.shape[0]} stocks {year_avg.shape[1]}",
                flush=True,
            )

        frames = []
        for path in sorted(result_dir.glob("P*/ens.parquet")):
            suffix = path.parent.name[1:]
            if not suffix.isdigit():
                continue
            year = int(train_cfg.period_origin) + int(suffix) - 1
            if year not in years:
                continue
            frames.append(pd.read_parquet(path))
        if not frames:
            frames = pieces
        all_factors = pd.concat(frames, axis=0).sort_index()
        predict_dest = all_factors.copy()
        predict_dest.index.name = "date"
        dest = out_dir / "predict_pred.parquet"
        _write_parquet_atomic(predict_dest, dest, index=True)
        for seed in train_cfg.seeds:
            parts = []
            for year in years:
                seed_path = out_dir / period_name(year, train_cfg.period_origin) / f"seed{seed}" / "test_factors.parquet"
                if seed_path.is_file():
                    parts.append(factors_to_wide(pd.read_parquet(seed_path)))
            if not parts:
                continue
            seed_all = pd.concat(parts, axis=0).sort_index()
            seed_all.index.name = "date"
            _write_parquet_atomic(seed_all, out_dir / f"predict_pred_seed{seed}.parquet", index=True)
        logger.info(
            "%d 个 seed 的预测键一致，等权集成完成，输出 predict_pred.parquet，日数 %d，证券 %d",
            len(train_cfg.seeds),
            all_factors.shape[0],
            all_factors.shape[1],
        )
        logger.info("实验 %s 完成", experiment)
        print(
            f"saved {dest} days {all_factors.shape[0]} stocks {all_factors.shape[1]}",
            flush=True,
        )
    except Exception as error:
        logger.error("实验 %s 失败，%s", experiment, error)
        raise
    finally:
        close_logger(logger)


