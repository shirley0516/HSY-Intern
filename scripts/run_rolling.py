"""按年滚动训练 CMM：过去十一年里前十年训练、后一年验证，下一年样本外，多种子等权集成。

支持 CLI 参数覆盖配置、配置一致性校验的断点续跑、防前视泄露检查以及多卡 CUDA 并发调度。
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import multiprocessing.connection
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from cmm.config import (
    DEFAULT_SEQ_LEN,
    ModelConfig,
    TrainConfig,
    load_model_experiment_config,
    save_model_experiment_config,
)
from cmm.dataset import compute_eligible_day_indices, ensure_feature_cache, load_panel_meta
from cmm.train import (
    SeedTask,
    _run_seed_worker,
    _validate_model_and_data,
    average_seed_factors,
    plan_seed_schedule,
    split_rolling_year,
    train_and_evaluate,
)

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


def _parse_years(spec: str) -> List[int]:
    if ":" in spec:
        start_s, end_s = spec.split(":", 1)
        start, end = int(start_s), int(end_s)
        if end < start:
            raise ValueError(f"非法年份范围: {spec}")
        return list(range(start, end + 1))
    return [int(tok) for tok in spec.split(",") if tok.strip()]


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _normalize_val(v: object) -> object:
    if isinstance(v, tuple):
        return list(v)
    return v


def _check_resume_compatibility(
    run_dir: Path,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    seed: int,
) -> None:
    """Verify an already-completed seed directory matches the requested configuration."""
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        raise RuntimeError(
            f"已有目录 {run_dir} 缺少 config.json，无法确认配置一致性；请清理目录或加 --overwrite 重跑"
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
            exp = True if exp is None else bool(exp)
            got = True if got is None else bool(got)
        if _normalize_val(got) != _normalize_val(exp):
            diffs.append(f"train.{k}: saved={got!r} != current={exp!r}")

    if diffs:
        summary = "; ".join(diffs[:6])
        if len(diffs) > 6:
            summary += f" ... (共 {len(diffs)} 项不一致)"
        raise RuntimeError(
            f"断点续跑冲突：目录 {run_dir} 的已有结果与当前配置不一致 ({summary})。"
            "请换一个新的 --output-dir，或显式传入 --overwrite 覆盖重跑"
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
    val_start = str(dates[val_idx[0]])
    if val_start < str(train_cfg.frozen_end):
        raise ValueError(
            f"样本外年份 {year} 对应的验证段起始日 {val_start} 早于 frozen_end={train_cfg.frozen_end!r}，"
            "会导致冻结统计量包含验证集信息；请调整 --years、--frozen-end 或改用 --x-preprocess cross_section"
        )
    test_start = str(dates[test_idx[0]])
    if test_start < str(train_cfg.frozen_end):
        raise ValueError(
            f"样本外年份 {year} 起始日 {test_start} 早于 frozen_end={train_cfg.frozen_end!r}，"
            "会导致冻结统计量包含测试集信息；请调整 --years、--frozen-end 或改用 --x-preprocess cross_section"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="按年滚动训练 CMM（支持多卡并发与安全断点续跑）")
    p.add_argument("--config", default=str(_ROOT / "configs" / "model_t1.json"))
    p.add_argument("--model-version", default=None)
    p.add_argument("--dataset-dir", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--output-dir", default=str(_ROOT / "outputs_rolling"))
    p.add_argument("--freq", choices=["week", "day", "ms"], default=None)
    p.add_argument(
        "--years",
        default="2017:2026",
        help="样本外年份范围（如 2017:2026 或 2018,2019,2020）",
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="多种子列表；缺省沿用 --config 或 TrainConfig 默认（6 个种子）",
    )
    p.add_argument("--device", default=None)
    p.add_argument("--jobs-per-gpu", type=int, default=None)
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="忽略已有断点结果，强制重新训练每个 year/seed",
    )

    # Feature & preprocessing
    p.add_argument("--T", type=int, default=None)
    p.add_argument("--L", type=int, default=None)
    p.add_argument("--week-bar-days", type=int, default=None)
    p.add_argument("--half-life", type=float, default=None)
    p.add_argument("--feature-nan-tolerance", type=int, default=None)
    p.add_argument("--x-preprocess", choices=["cross_section", "frozen_2016"], default=None)
    p.add_argument("--log-turnover", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--frozen-end", default=None)
    p.add_argument("--frozen-mad-n", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=None)

    # Model
    p.add_argument("--hidden-size", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--use-abs-return", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--learnable-lambda", action=argparse.BooleanOptionalAction, default=None)

    # Optimization
    p.add_argument("--loss-type", choices=["neg_ic", "mse"], default=None)
    p.add_argument("--mse-standardize-alpha", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--batch-days", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr-schedule", choices=["cosine", "none"], default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--grad-clip-mode", choices=["norm", "value"], default=None)
    p.add_argument("--purge-days", type=int, default=None)
    return p.parse_args()


def _run_year_seeds(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    cache_path: Path,
    out_dir: Path,
    year: int,
    day_splits: Tuple[List[int], List[int], List[int]],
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
        run_dir = out_dir / f"y{year}_s{task.seed}"
        factors = run_dir / "test_factors.parquet"
        metrics = run_dir / "metrics.json"
        factor_paths.append(factors)
        if not overwrite and factors.is_file() and metrics.is_file():
            _check_resume_compatibility(run_dir, model_cfg, train_cfg, seed=task.seed)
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

    return factor_paths


def main() -> None:
    args = parse_args()
    years = _parse_years(args.years)
    if args.config:
        model_cfg, train_cfg = load_model_experiment_config(args.config)
    else:
        model_cfg, train_cfg = ModelConfig(), TrainConfig()

    # Model overrides
    if args.model_version is not None:
        model_cfg.model_version = str(args.model_version)
    if args.T is not None:
        model_cfg.T = args.T
    if args.hidden_size is not None:
        model_cfg.hidden_size = args.hidden_size
    if args.num_layers is not None:
        model_cfg.num_layers = args.num_layers
    if args.dropout is not None:
        model_cfg.dropout = args.dropout
    if args.use_abs_return is not None:
        model_cfg.use_abs_return = args.use_abs_return
    if args.learnable_lambda is not None:
        model_cfg.learnable_lambda = args.learnable_lambda

    # Train overrides (only override config fields when explicitly passed on CLI)
    train_cfg = replace(
        train_cfg,
        output_dir=str(args.output_dir),
    )
    if args.seeds is not None:
        train_cfg.seeds = tuple(args.seeds)
    if args.dataset_dir is not None:
        train_cfg.dataset_dir = str(args.dataset_dir)
    if args.cache_dir is not None:
        train_cfg.cache_dir = args.cache_dir
    if args.freq is not None:
        train_cfg.freq = args.freq
    if args.device is not None:
        train_cfg.device = args.device
    if args.jobs_per_gpu is not None:
        train_cfg.jobs_per_gpu = args.jobs_per_gpu
    if args.T is not None:
        train_cfg.T = args.T
    if args.L is not None:
        train_cfg.L = args.L
    if args.week_bar_days is not None:
        train_cfg.week_bar_days = args.week_bar_days
    if args.half_life is not None:
        train_cfg.half_life = args.half_life
    if args.feature_nan_tolerance is not None:
        train_cfg.feature_nan_tolerance = args.feature_nan_tolerance
    if args.x_preprocess is not None:
        train_cfg.x_preprocess = args.x_preprocess
    if args.log_turnover is not None:
        train_cfg.log_turnover = args.log_turnover
    if args.frozen_end is not None:
        train_cfg.frozen_end = args.frozen_end
    if args.frozen_mad_n is not None:
        train_cfg.frozen_mad_n = args.frozen_mad_n
    if args.num_workers is not None:
        train_cfg.num_workers = args.num_workers
    if args.loss_type is not None:
        train_cfg.loss_type = args.loss_type
    if args.mse_standardize_alpha is not None:
        train_cfg.mse_standardize_alpha = args.mse_standardize_alpha
    if args.epochs is not None:
        train_cfg.epochs = args.epochs
    if args.patience is not None:
        train_cfg.patience = args.patience
    if args.batch_days is not None:
        train_cfg.batch_days = args.batch_days
    if args.lr is not None:
        train_cfg.lr = args.lr
    if args.lr_schedule is not None:
        train_cfg.lr_schedule = args.lr_schedule
    if args.weight_decay is not None:
        train_cfg.weight_decay = args.weight_decay
    if args.grad_clip is not None:
        train_cfg.grad_clip = args.grad_clip
    if args.grad_clip_mode is not None:
        train_cfg.grad_clip_mode = args.grad_clip_mode
    if args.purge_days is not None:
        train_cfg.purge_days = args.purge_days

    dataset_version, _, model_cfg = _validate_model_and_data(model_cfg, train_cfg)
    seq_len = train_cfg.resolved_seq_len()
    cache = ensure_feature_cache(
        dataset_dir=train_cfg.dataset_dir,
        freq=train_cfg.freq,
        L=seq_len,
        week_bar_days=train_cfg.week_bar_days,
        feature_nan_tolerance=train_cfg.feature_nan_tolerance,
        winsorize_method=train_cfg.winsorize_method,
        mad_n=train_cfg.mad_n,
        quantile_limits=train_cfg.quantile_limits,
        x_preprocess=train_cfg.x_preprocess,
        log_turnover=train_cfg.log_turnover,
        frozen_end=train_cfg.frozen_end,
        frozen_mad_n=train_cfg.frozen_mad_n,
        cache_dir=train_cfg.cache_dir,
    )
    dates = load_panel_meta(train_cfg.dataset_dir)["dates"]
    eligible = compute_eligible_day_indices(
        cache, T=train_cfg.T, min_stocks_per_day=train_cfg.min_stocks_per_day
    )

    # Pre-validate all year splits and leakage guards before spending compute
    planned_splits: List[Tuple[int, Tuple[List[int], List[int], List[int]]]] = []
    for year in years:
        day_splits = split_rolling_year(
            dates, eligible, year, purge_days=train_cfg.purge_days
        )
        _check_frozen_leakage(dates, day_splits[1], day_splits[2], year, train_cfg)
        planned_splits.append((year, day_splits))

    out_dir = Path(train_cfg.output_dir) / train_cfg.freq
    out_dir.mkdir(parents=True, exist_ok=True)
    save_model_experiment_config(
        out_dir / "rolling_config.json",
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        dataset_version=dataset_version,
        run_dir=out_dir,
        split_info={"mode": "rolling_yearly", "years": years, "purge_days": int(train_cfg.purge_days)},
    )

    pieces = []
    for year, day_splits in planned_splits:
        factor_paths = _run_year_seeds(
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            cache_path=cache,
            out_dir=out_dir,
            year=year,
            day_splits=day_splits,
            overwrite=args.overwrite,
        )
        year_avg = average_seed_factors(factor_paths)
        _write_parquet_atomic(year_avg, out_dir / f"y{year}_ens.parquet")
        pieces.append(year_avg)
        print(f"year {year} days {year_avg.tradeDate.nunique()} rows {len(year_avg)}", flush=True)

    all_factors = pd.concat(pieces, ignore_index=True)
    dest = out_dir / "rolling_factors.parquet"
    _write_parquet_atomic(all_factors, dest)
    print(f"saved {dest} days {all_factors.tradeDate.nunique()} rows {len(all_factors)}", flush=True)


if __name__ == "__main__":
    main()
