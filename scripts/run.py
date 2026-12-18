"""日频、周频、半小时按年滚动。不需要命令行参数。

离线库放在项目的 data/ 下。
"""

from __future__ import annotations

import json
import multiprocessing as mp
import multiprocessing.connection
import os
import sys
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from typing import List, Sequence, Tuple

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from cmm.build_dataset import build_panel, label_spec, write_dataset_labels
from cmm.config import (
    DEFAULT_SEQ_LEN,
    DatasetConfig,
    FREQ_DATASET_VERSION,
    ModelConfig,
    TrainConfig,
    cmm_artifact_dirs,
    frequency_cache_dir,
    load_model_experiment_config,
    period_name,
    save_model_experiment_config,
)
from cmm.data_source import minute_year_archives
from cmm.dataset import compute_eligible_day_indices, ensure_feature_cache, load_panel_meta
from cmm.train import (
    SeedTask,
    _run_seed_worker,
    _validate_model_and_data,
    average_seed_factors,
    factors_to_wide,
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


def _write_parquet_atomic(df: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    df.to_parquet(tmp, index=index)
    os.replace(tmp, path)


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
        run_dir = out_dir / period_name(year, train_cfg.period_origin) / f"s{task.seed}"
        factors = run_dir / "test_factors.parquet"
        metrics = run_dir / "metrics.json"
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
                extra_split={"label_spec": label_spec_now, "panel": panel_sig},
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
                            {"label_spec": label_spec_now, "panel": panel_sig},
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


DATA = _ROOT / "data"
PANEL, _, _ = cmm_artifact_dirs(_ROOT, "1", "1")
FREQS = ("day", "week", "ms")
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


def dirs_for(freq: str) -> tuple[Path, Path, Path]:
    return cmm_artifact_dirs(_ROOT, FREQ_DATASET_VERSION[freq], "1")


def panel_has_minutes(dataset: Path) -> bool:
    bar = dataset / "bar30m.npy"
    valid = dataset / "ms_valid.npy"
    if not bar.is_file() or not valid.is_file():
        return False
    return bool(np.load(valid).any())


def ensure_panel() -> None:
    daily = DATA / "LX_STK_BASIC_DAILY"
    pool = DATA / "LX_STK_POOL_BASIC" / "advanceWholeMarketNew.parquet"
    if not daily.is_dir() or not pool.is_file():
        raise SystemExit(f"离线库不在 {DATA}。请把日线库和票池放在项目的 data/ 下。")
    if not minute_year_archives(DATA):
        raise SystemExit(f"半小时训练需要 {DATA} 下的 LX_STK_BASIC_1MIN_年份.tar 或 .tar.gz。")
    have_daily = all((PANEL / name).is_file() for name in PANEL_READY)
    if have_daily and panel_has_minutes(PANEL):
        print(f"已有面板 {PANEL}，跳过构建", flush=True)
        return
    print(f"从 {DATA} 构建面板到 {PANEL}", flush=True)
    build_panel(
        offline_root=DATA,
        begin_date="20060104",
        end_date=date.today().strftime("%Y%m%d"),
        dataset_dir=PANEL,
        config_path=PANEL / "D1.json",
        skip_minutes=False,
    )


def roll(freq: str) -> None:
    dataset, model, result = dirs_for(freq)
    version = FREQ_DATASET_VERSION[freq]
    label_cfg = DatasetConfig.from_json(dataset / f"D{version}.json")
    label_cfg.offline_root = str(DATA)
    label_cfg.dataset_dir = str(dataset)
    write_dataset_labels(dataset, label_cfg)
    labels_now = label_spec(label_cfg)
    panel_sig = _panel_signature(dataset)
    cache = frequency_cache_dir(dataset, version)
    model_cfg, train_cfg = load_model_experiment_config(model.with_suffix(".json"))
    train_cfg = replace(
        train_cfg,
        freq=freq,
        dataset_dir=str(dataset),
        cache_dir=str(cache),
        output_dir=str(model),
    )
    years = list(range(int(train_cfg.test_start_year), int(train_cfg.test_end_year) + 1))

    _, _, model_cfg = _validate_model_and_data(model_cfg, train_cfg)
    dataset_version = FREQ_DATASET_VERSION[train_cfg.freq]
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
        dataset_version=dataset_version,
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

    out_dir = Path(train_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result_dir = result
    result_dir.mkdir(parents=True, exist_ok=True)
    save_model_experiment_config(
        out_dir / "config.json",
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        dataset_version=dataset_version,
        run_dir=out_dir,
        split_info={
            "mode": "yearly",
            "period_origin": int(train_cfg.period_origin),
            "years": years,
            "purge_days": int(train_cfg.purge_days),
            "label_spec": labels_now,
            "panel": panel_sig,
        },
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
            label_spec_now=labels_now,
            panel_sig=panel_sig,
            overwrite=False,
        )
        period = period_name(year, train_cfg.period_origin)
        year_avg = factors_to_wide(average_seed_factors(factor_paths))
        period_dir = result_dir / period
        period_dir.mkdir(parents=True, exist_ok=True)
        _write_parquet_atomic(year_avg, period_dir / "ens.parquet", index=True)
        pieces.append(year_avg)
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
    dest = result_dir / "factors.parquet"
    _write_parquet_atomic(all_factors, dest, index=True)
    print(
        f"saved {dest} days {all_factors.shape[0]} stocks {all_factors.shape[1]}",
        flush=True,
    )


def main() -> None:
    ensure_panel()
    for freq in FREQS:
        print(f"按年滚动 freq={freq}", flush=True)
        roll(freq)


if __name__ == "__main__":
    main()
