from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from cmm.config import (
    DEFAULT_FEATURE_NAN_TOLERANCE,
    DEFAULT_SEQ_LEN,
    FreqType,
    XPreprocess,
    version_dir_name,
)
from cmm.preprocess import (
    apply_frozen_mad,
    fill_and_filter_kline_window,
    frozen_mad_stats,
    make_time_decay,
    normalize_kline_window,
    preprocess_cross_section_matrix,
)

_X_DTYPE = "<f4"


@dataclass
class CrossSectionSample:
    date: str
    stock: np.ndarray        # (N,) str
    x: torch.Tensor          # (N, L, 6) float32
    r: torch.Tensor          # (N, T) float32
    lam: torch.Tensor        # (T,) float32
    y: torch.Tensor          # (N,) float32 (neutralized & standardized label)


def load_panel_meta(dataset_dir: str | Path) -> Dict[str, Any]:
    with open(Path(dataset_dir) / "meta.json", "r", encoding="utf-8") as f:
        return json.load(f)


def read_dataset_version(dataset_dir: str | Path) -> str:
    return str(load_panel_meta(dataset_dir)["dataset_version"])


def feature_cache_spec(
    dataset_dir: str | Path,
    freq: FreqType,
    L: Optional[int] = None,
    week_bar_days: int = 5,
    feature_nan_tolerance: int = DEFAULT_FEATURE_NAN_TOLERANCE,
    winsorize_method: Literal["mad", "quantile"] = "mad",
    mad_n: float = 3.0,
    quantile_limits: Tuple[float, float] = (0.01, 0.99),
    x_preprocess: XPreprocess = "cross_section",
    log_turnover: Optional[bool] = None,
    frozen_end: str = "20160101",
    frozen_mad_n: float = 7.0,
) -> Dict[str, Any]:
    """Build canonical cache spec distinguishing all feature-defining parameters."""
    if feature_nan_tolerance < 0:
        raise ValueError(f"feature_nan_tolerance 必须 >= 0，得到 {feature_nan_tolerance}")
    if x_preprocess not in ("cross_section", "frozen_2016"):
        raise ValueError(f"Unsupported x_preprocess: {x_preprocess}")
    if frozen_mad_n <= 0:
        raise ValueError(f"frozen_mad_n 必须 > 0，得到 {frozen_mad_n}")
    meta = load_panel_meta(dataset_dir)
    dates = list(meta["dates"])
    seq_len = DEFAULT_SEQ_LEN[freq] if L is None else int(L)
    if seq_len <= 0:
        raise ValueError(f"窗口长度 L 必须 > 0，得到 {seq_len}")
    if log_turnover:
        raise ValueError("换手率保持原值，log_turnover 不能为 True")
    spec: Dict[str, Any] = {
        "dataset_version": read_dataset_version(dataset_dir),
        "freq": str(freq),
        "L": seq_len,
        "week_bar_days": int(week_bar_days),
        "feature_nan_tolerance": int(feature_nan_tolerance),
        "n_dates": int(meta["n_dates"]),
        "n_stocks": int(meta["n_stocks"]),
        "first_date": str(dates[0]),
        "last_date": str(dates[-1]),
    }
    if x_preprocess == "frozen_2016":
        spec["x_preprocess"] = "frozen_2016"
        spec["frozen_end"] = str(frozen_end)
        spec["frozen_mad_n"] = float(frozen_mad_n)
    else:
        spec["winsorize_method"] = str(winsorize_method)
        spec["mad_n"] = float(mad_n)
        spec["quantile_limits"] = [float(quantile_limits[0]), float(quantile_limits[1])]
    return spec


def feature_cache_key(spec: Dict[str, Any]) -> str:
    """Return deterministic, human-readable + SHA-256 cache directory name."""
    encoded = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    method_tag = (
        "frozen"
        if spec.get("x_preprocess") == "frozen_2016"
        else str(spec["winsorize_method"])
    )
    return (
        f"{spec['freq']}_d{spec['dataset_version']}_L{spec['L']}"
        f"_w{spec['week_bar_days']}_tol{spec['feature_nan_tolerance']}"
        f"_{method_tag}_{digest}"
    )


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        np.save(f, arr)
        f.flush()
    os.replace(tmp, path)


def _slice_rolling_week_x(
    daily: np.ndarray,
    daily_vol: np.ndarray,
    day_idx: int,
    stock_idx: np.ndarray,
    n_bars: int,
    bar_days: int,
) -> np.ndarray:
    """Vectorized rolling `bar_days`-trading-day OHLCV+turnover aggregation.

    Returns shape (N, n_bars, 6) in order [high, open, low, close, vwap, turnover].
    """
    total_days = n_bars * bar_days
    start = day_idx - total_days + 1
    sub = np.asarray(daily[start : day_idx + 1, stock_idx, :], dtype=np.float64)
    sub = sub.reshape(n_bars, bar_days, len(stock_idx), 6)
    vol = np.asarray(daily_vol[start : day_idx + 1, stock_idx], dtype=np.float64)
    vol = vol.reshape(n_bars, bar_days, len(stock_idx))

    # high / low across bar_days (axis 1)
    hi_slice = sub[:, :, :, 0]
    lo_slice = sub[:, :, :, 2]
    all_nan_hi = np.all(~np.isfinite(hi_slice), axis=1)
    all_nan_lo = np.all(~np.isfinite(lo_slice), axis=1)
    w_hi = np.where(
        all_nan_hi,
        np.nan,
        np.nanmax(np.where(all_nan_hi[:, None, :], 0.0, hi_slice), axis=1),
    )
    w_lo = np.where(
        all_nan_lo,
        np.nan,
        np.nanmin(np.where(all_nan_lo[:, None, :], 0.0, lo_slice), axis=1),
    )

    # First finite open & last finite close within each bar chunk
    op_slice = sub[:, :, :, 1]
    op_valid = np.isfinite(op_slice)
    first_op_i = np.argmax(op_valid, axis=1)
    has_op = np.any(op_valid, axis=1)
    grid_k = np.arange(n_bars)[:, None]
    grid_n = np.arange(len(stock_idx))[None, :]
    w_op = np.where(has_op, op_slice[grid_k, first_op_i, grid_n], np.nan)

    cl_slice = sub[:, :, :, 3]
    cl_valid = np.isfinite(cl_slice)
    last_cl_i = bar_days - 1 - np.argmax(cl_valid[:, ::-1, :], axis=1)
    has_cl = np.any(cl_valid, axis=1)
    w_cl = np.where(has_cl, cl_slice[grid_k, last_cl_i, grid_n], np.nan)

    # Volume-weighted adjusted VWAP (daily_vol is volumeA)
    vw_slice = sub[:, :, :, 4]
    valid_vw = np.isfinite(vw_slice) & np.isfinite(vol) & (vol > 0)
    sum_vol = np.sum(np.where(valid_vw, vol, 0.0), axis=1)
    num_vw = np.sum(np.where(valid_vw, vw_slice * vol, 0.0), axis=1)
    w_vwap = np.where(sum_vol > 0, num_vw / np.where(sum_vol > 0, sum_vol, 1.0), np.nan)

    # Turnover sum across bar_days
    to_slice = sub[:, :, :, 5]
    any_to = np.any(np.isfinite(to_slice), axis=1)
    w_to = np.where(any_to, np.nansum(to_slice, axis=1), np.nan)

    # Stack (n_bars, N, 6) -> transpose to (N, n_bars, 6)
    return np.stack([w_hi, w_op, w_lo, w_cl, w_vwap, w_to], axis=-1).transpose(1, 0, 2)


def _cache_is_ready(target_dir: Path, expected_spec: Dict[str, Any]) -> bool:
    meta_path = target_dir / "meta.json"
    required = ["x.bin", "stock_idx.npy", "day_offsets.npy"]
    if expected_spec.get("x_preprocess") == "frozen_2016":
        required.append("frozen_stats.npz")
    if not meta_path.is_file() or not all((target_dir / name).is_file() for name in required):
        return False
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return meta.get("spec") == expected_spec


def _build_feature_cache(
    base: Path,
    target_dir: Path,
    spec: Dict[str, Any],
    freq: FreqType,
    week_bar_days: int,
    feature_nan_tolerance: int,
    winsorize_method: Literal["mad", "quantile"],
    mad_n: float,
    quantile_limits: Tuple[float, float],
    x_preprocess: XPreprocess = "cross_section",
    log_turnover: Optional[bool] = None,
    frozen_end: str = "20160101",
    frozen_mad_n: float = 7.0,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    meta = load_panel_meta(base)
    dates: List[str] = list(meta["dates"])
    D = int(meta["n_dates"])
    n_features = len(meta["features"])
    bars_per_day = int(meta["ms_bars_per_day"])
    seq_len = int(spec["L"])

    valid_mask_path = target_dir / "valid_mask.npy"
    if not valid_mask_path.is_file():
        raise FileNotFoundError(f"缺少 {valid_mask_path}，请先按该数据集配置生成 r 和标签")
    valid_mask = np.load(valid_mask_path, mmap_mode="r")
    daily: Optional[np.ndarray] = None
    daily_vol: Optional[np.ndarray] = None
    bar30m: Optional[np.ndarray] = None
    ms_valid: Optional[np.ndarray] = None
    days_needed = 0

    if freq == "day":
        daily = np.load(base / "daily.npy", mmap_mode="r")
        x_start = seq_len - 1
    elif freq == "week":
        daily = np.load(base / "daily.npy", mmap_mode="r")
        daily_vol = np.load(base / "daily_vol.npy", mmap_mode="r")
        x_start = seq_len * week_bar_days - 1
    elif freq == "ms":
        bar30m_path = base / "bar30m.npy"
        ms_valid_path = base / "ms_valid.npy"
        if not bar30m_path.is_file() or not ms_valid_path.is_file():
            raise FileNotFoundError(
                f"缺少 freq='ms' 所需的半小时线面板 ({bar30m_path.name} / {ms_valid_path.name})，"
                "请重新构建包含分钟线的行情面板后再训练半小时"
            )
        daily = np.load(base / "daily.npy", mmap_mode="r")
        bar30m = np.load(bar30m_path, mmap_mode="r")
        ms_valid = np.load(ms_valid_path)
        days_needed = (seq_len + bars_per_day - 1) // bars_per_day
        x_start = days_needed - 1
    else:
        raise ValueError(f"Unsupported freq: {freq}")

    if log_turnover:
        raise ValueError("换手率保持原值，log_turnover 不能为 True")

    def _prepare(t: int) -> Optional[Dict[str, Any]]:
        if t < x_start:
            return None
        if ms_valid is not None and not bool(ms_valid[t - days_needed + 1 : t + 1].all()):
            return None
        stock_idx = np.flatnonzero(valid_mask[t])
        n_cand = len(stock_idx)
        if n_cand < 2:
            return None
        if freq == "day":
            assert daily is not None
            x_raw = np.asarray(
                daily[t - seq_len + 1 : t + 1, stock_idx, :], dtype=np.float64
            ).transpose(1, 0, 2)
        elif freq == "week":
            assert daily is not None and daily_vol is not None
            x_raw = _slice_rolling_week_x(
                daily=daily,
                daily_vol=daily_vol,
                day_idx=t,
                stock_idx=stock_idx,
                n_bars=seq_len,
                bar_days=week_bar_days,
            )
        else:
            assert bar30m is not None
            sub = np.asarray(
                bar30m[t - days_needed + 1 : t + 1, :, stock_idx, :],
                dtype=np.float64,
            )
            x_raw = sub.transpose(2, 0, 1, 3).reshape(n_cand, -1, n_features)[:, -seq_len:, :]
        x_filled, keep = fill_and_filter_kline_window(
            x_raw, feature_nan_tolerance=feature_nan_tolerance
        )
        kept_idx = stock_idx[keep]
        dropped = n_cand - len(kept_idx)
        if len(kept_idx) < 2:
            return {"n_cand": n_cand, "dropped": dropped, "kept_idx": None, "x_norm": None}
        assert daily is not None
        ref_close = np.asarray(daily[t, kept_idx, 3], dtype=np.float64)
        x_norm = normalize_kline_window(x_filled, ref_close)
        norm_ok = np.isfinite(x_norm).all(axis=(1, 2))
        if not bool(norm_ok.all()):
            dropped += int((~norm_ok).sum())
            kept_idx = kept_idx[norm_ok]
            x_norm = x_norm[norm_ok]
            if len(kept_idx) < 2:
                return {"n_cand": n_cand, "dropped": dropped, "kept_idx": None, "x_norm": None}
        return {"n_cand": n_cand, "dropped": dropped, "kept_idx": kept_idx, "x_norm": x_norm}

    frozen_stats: Optional[dict] = None
    if x_preprocess == "frozen_2016":
        chunks: List[np.ndarray] = []
        print(
            f"估计 {frozen_end} 前冻结统计量: freq={freq}, n_mad={frozen_mad_n}",
            flush=True,
        )
        for t, date in enumerate(dates):
            if str(date) >= str(frozen_end):
                break
            if t and t % 400 == 0:
                print(f"  冻结统计量扫描到 {date}", flush=True)
            prepared = _prepare(t)
            if prepared is None or prepared["x_norm"] is None:
                continue
            chunks.append(
                np.ascontiguousarray(prepared["x_norm"].reshape(-1, n_features), dtype=np.float32)
            )
        if not chunks:
            raise ValueError(
                f"在 frozen_end={frozen_end!r} 之前没有足够的 freq={freq!r} K 线窗口来估计冻结统计量"
                f"（例如 ms 仅覆盖 2016 年起的数据，请调整 frozen_end 或改用 x_preprocess='cross_section'）"
            )
        frozen_stats = frozen_mad_stats(chunks, n_mad=frozen_mad_n)
        del chunks
        stats_path = target_dir / "frozen_stats.npz"
        stats_tmp = target_dir / f"frozen_stats.npz.tmp.{os.getpid()}"
        with open(stats_tmp, "wb") as fs:
            np.savez(
                fs,
                median=frozen_stats["median"],
                mad=frozen_stats["mad"],
                mean=frozen_stats["mean"],
                std=frozen_stats["std"],
                n_mad=np.float64(frozen_stats["n_mad"]),
                frozen_end=np.asarray(str(frozen_end)),
            )
            fs.flush()
        os.replace(stats_tmp, stats_path)

    x_path = target_dir / "x.bin"
    x_tmp = target_dir / f"x.bin.tmp.{os.getpid()}"
    stock_idx_chunks: List[np.ndarray] = []
    day_offsets = np.zeros(D + 1, dtype=np.int64)

    total_rows = 0
    cached_days = 0
    total_candidates = 0
    dropped_samples = 0

    try:
        with open(x_tmp, "wb") as fx:
            for t in range(D):
                day_offsets[t] = total_rows
                prepared = _prepare(t)
                if prepared is None:
                    continue
                total_candidates += int(prepared["n_cand"])
                dropped_samples += int(prepared["dropped"])
                if prepared["x_norm"] is None:
                    continue
                if x_preprocess == "frozen_2016":
                    assert frozen_stats is not None
                    x_cs = apply_frozen_mad(prepared["x_norm"], frozen_stats, fill_value=None)
                else:
                    x_cs = preprocess_cross_section_matrix(
                        prepared["x_norm"],
                        method=winsorize_method,
                        mad_n=mad_n,
                        quantile_limits=quantile_limits,
                        fill_value=None,
                    )
                if not np.isfinite(x_cs).all():
                    raise ValueError(
                        f"标准化后 x 仍存在非有限值: freq={freq}, day={dates[t]}"
                    )

                kept_idx = prepared["kept_idx"]
                fx.write(np.ascontiguousarray(x_cs, dtype=_X_DTYPE).tobytes(order="C"))
                stock_idx_chunks.append(kept_idx.astype(np.int32))
                total_rows += len(kept_idx)
                cached_days += 1

            day_offsets[D] = total_rows
            if total_rows == 0:
                raise ValueError(
                    f"特征缓存无任何有效样本: freq={freq}, L={seq_len}, "
                    f"feature_nan_tolerance={feature_nan_tolerance}"
                )
            fx.flush()
    except Exception:
        if x_tmp.exists():
            x_tmp.unlink()
        raise

    os.replace(x_tmp, x_path)
    _save_npy_atomic(target_dir / "stock_idx.npy", np.concatenate(stock_idx_chunks))
    _save_npy_atomic(target_dir / "day_offsets.npy", day_offsets)

    meta_path = target_dir / "meta.json"
    cache_meta: Dict[str, Any] = {}
    if meta_path.is_file():
        with open(meta_path, "r", encoding="utf-8") as fm:
            cache_meta = json.load(fm)
    cache_meta.update(
        {
            "spec": spec,
            "x_shape": [int(total_rows), int(seq_len), int(n_features)],
            "x_dtype": _X_DTYPE,
            "total_rows": int(total_rows),
            "cached_days": int(cached_days),
            "total_candidates": int(total_candidates),
            "dropped_samples": int(dropped_samples),
        }
    )
    if spec.get("x_preprocess") != "frozen_2016":
        stale_stats = target_dir / "frozen_stats.npz"
        if stale_stats.is_file():
            stale_stats.unlink()
    meta_tmp = target_dir / f"meta.json.tmp.{os.getpid()}"
    with open(meta_tmp, "w", encoding="utf-8") as fm:
        json.dump(cache_meta, fm, ensure_ascii=False, indent=2)
        fm.flush()
    os.replace(meta_tmp, target_dir / "meta.json")


def ensure_feature_cache(
    dataset_dir: str | Path,
    freq: FreqType,
    L: Optional[int] = None,
    week_bar_days: int = 5,
    feature_nan_tolerance: int = DEFAULT_FEATURE_NAN_TOLERANCE,
    winsorize_method: Literal["mad", "quantile"] = "mad",
    mad_n: float = 3.0,
    quantile_limits: Tuple[float, float] = (0.01, 0.99),
    x_preprocess: XPreprocess = "cross_section",
    log_turnover: Optional[bool] = None,
    frozen_end: str = "20160101",
    frozen_mad_n: float = 7.0,
    cache_dir: Optional[str | Path] = None,
    dataset_version: Optional[str] = None,
) -> Path:
    """构建或复用一个数据集目录里的预处理特征 `x`。

    行情 K 线从 `dataset_dir` 读取。`r_cs.npy`、`y_label.npy`、`valid_mask.npy`
    和 `x.bin` 都放在该数据集目录（默认 `dataset_dir/D{n}`，或显式 `cache_dir`）。
    `meta.json` 里的 spec 与当前参数不一致时，在原地重算 `x`。

    依次执行：
      1) 按频率切片 / 聚合 K 线
      2) 按股缺失过滤与六列前向填充（`feature_nan_tolerance`）
      3) 五个价格列除以决策日复权收盘价，换手率保持原值
      4) 截面去极值 + z-score，或冻结面板统计量，均不静默填 0
    """
    base = Path(dataset_dir)
    spec = feature_cache_spec(
        dataset_dir=base,
        freq=freq,
        L=L,
        week_bar_days=week_bar_days,
        feature_nan_tolerance=feature_nan_tolerance,
        winsorize_method=winsorize_method,
        mad_n=mad_n,
        quantile_limits=quantile_limits,
        x_preprocess=x_preprocess,
        log_turnover=log_turnover,
        frozen_end=frozen_end,
        frozen_mad_n=frozen_mad_n,
    )
    version = dataset_version if dataset_version is not None else spec["dataset_version"]
    spec["dataset_version"] = str(version)
    target_dir = Path(cache_dir) if cache_dir is not None else base / version_dir_name("D", str(version))

    if _cache_is_ready(target_dir, spec):
        return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = target_dir / ".build.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        if not _cache_is_ready(target_dir, spec):
            _build_feature_cache(
                base=base,
                target_dir=target_dir,
                spec=spec,
                freq=freq,
                week_bar_days=week_bar_days,
                feature_nan_tolerance=feature_nan_tolerance,
                winsorize_method=winsorize_method,
                mad_n=mad_n,
                quantile_limits=quantile_limits,
                x_preprocess=x_preprocess,
                log_turnover=log_turnover,
                frozen_end=frozen_end,
                frozen_mad_n=frozen_mad_n,
            )
    return target_dir


def compute_eligible_day_indices(
    cache_path: str | Path,
    T: int = 20,
    min_stocks_per_day: int = 30,
) -> List[int]:
    """从已建好的特征缓存目录返回满足历史长度 `T` 与最小股票数的可用交易日下标。"""
    cpath = Path(cache_path)
    day_offsets = np.load(cpath / "day_offsets.npy")
    counts = np.diff(day_offsets)
    D = len(counts)
    start_idx = T - 1  # need T past daily returns r_cs[t - T + 1 .. t]
    eligible = [t for t in range(start_idx, D) if int(counts[t]) >= min_stocks_per_day]
    if not eligible:
        raise ValueError(
            f"无可用样本日: cache={cpath.name}, D={D}, start_idx={start_idx}, "
            f"min_stocks={min_stocks_per_day}"
        )
    return eligible


def split_indices_by_time(
    day_indices: Sequence[int],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    purge_days: int = 11,
) -> Tuple[List[int], List[int], List[int]]:
    """Chronologically split trading-day indices into train / val / test with purge gaps.

    Purge gaps enforce at least `purge_days + 1` trading-day offset between adjacent splits
    so multi-day overlapping labels (e.g. T+1..T+11) never leak across boundaries.
    """
    ordered = sorted(int(i) for i in day_indices)
    n = len(ordered)
    usable = n - 2 * purge_days
    if usable < 3:
        raise ValueError(f"样本日数 {n} 不足，无法保留两段 purge_days={purge_days}")

    n_train = int(usable * train_ratio)
    n_val = int(usable * val_ratio)
    train_end = n_train
    val_start = train_end + purge_days
    val_end = val_start + n_val
    test_start = val_end + purge_days

    train_idx = ordered[:train_end]
    val_idx = ordered[val_start:val_end]
    test_idx = ordered[test_start:]

    if not train_idx or not val_idx or not test_idx:
        raise ValueError(
            f"切分后存在空集合: total={n}, train={len(train_idx)}, "
            f"val={len(val_idx)}, test={len(test_idx)}, purge={purge_days}"
        )
    return train_idx, val_idx, test_idx


class CMMPanelDataset(Dataset):
    """按交易日读取按天拼接的特征缓存，并按缓存股票行号从 `r_cs.npy`/`y_label.npy` 切片。

    仅接收由 `ensure_feature_cache` 建好的数据集目录，不重复构建特征。
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        cache_path: str | Path,
        day_indices: Sequence[int],
        T: int = 20,
        half_life: float = 10.0,
        mmap: bool = True,
    ) -> None:
        self.base_dir = Path(dataset_dir)
        self.cache_path = Path(cache_path)
        self.day_indices = [int(i) for i in day_indices]
        if not self.day_indices:
            raise ValueError("day_indices 不能为空")

        self.T = T
        self.half_life = half_life
        self.mmap = mmap

        with open(self.cache_path / "meta.json", "r", encoding="utf-8") as f:
            cache_meta = json.load(f)
        self._x_shape: Tuple[int, ...] = tuple(int(v) for v in cache_meta["x_shape"])
        self._x_dtype: str = str(cache_meta["x_dtype"])

        meta = load_panel_meta(self.base_dir)
        self.all_dates: List[str] = list(meta["dates"])
        self.all_stocks: np.ndarray = np.asarray(meta["stocks"], dtype=str)
        self.lam_tensor = torch.from_numpy(make_time_decay(self.T, self.half_life))

        # Lazy-open arrays (safe across multiprocessing DataLoader workers)
        self._x_cache: Optional[np.ndarray] = None
        self._stock_idx: Optional[np.ndarray] = None
        self._day_offsets: Optional[np.ndarray] = None
        self._r_cs: Optional[np.ndarray] = None
        self._y_label: Optional[np.ndarray] = None

    @property
    def dates(self) -> List[str]:
        return [self.all_dates[i] for i in self.day_indices]

    def _ensure_open(self) -> None:
        if self._x_cache is not None:
            return
        mode = "r" if self.mmap else None
        if self.mmap:
            self._x_cache = np.memmap(
                self.cache_path / "x.bin",
                dtype=self._x_dtype,
                mode="r",
                shape=self._x_shape,
            )
        else:
            self._x_cache = np.fromfile(
                self.cache_path / "x.bin", dtype=self._x_dtype
            ).reshape(self._x_shape)
        self._stock_idx = np.load(self.cache_path / "stock_idx.npy", mmap_mode=mode)
        self._day_offsets = np.load(self.cache_path / "day_offsets.npy")
        self._r_cs = np.load(self.cache_path / "r_cs.npy", mmap_mode=mode)
        self._y_label = np.load(self.cache_path / "y_label.npy", mmap_mode=mode)

    def __len__(self) -> int:
        return len(self.day_indices)

    def __getitem__(self, idx: int) -> CrossSectionSample:
        self._ensure_open()
        assert self._x_cache is not None
        assert self._stock_idx is not None
        assert self._day_offsets is not None
        assert self._r_cs is not None
        assert self._y_label is not None

        t = self.day_indices[idx]
        start = int(self._day_offsets[t])
        end = int(self._day_offsets[t + 1])
        if end <= start:
            raise ValueError(
                f"缓存中交易日 {self.all_dates[t]} (idx={t}) 无有效样本"
            )

        stock_idx = np.asarray(self._stock_idx[start:end], dtype=np.int64)
        stocks = self.all_stocks[stock_idx]
        x_np = np.array(self._x_cache[start:end], dtype=np.float32, copy=True)
        r_np = np.array(
            self._r_cs[t - self.T + 1 : t + 1, stock_idx].T,
            dtype=np.float32,
            copy=True,
        )
        y_np = np.array(self._y_label[t, stock_idx], dtype=np.float32, copy=True)

        return CrossSectionSample(
            date=self.all_dates[t],
            stock=stocks,
            x=torch.from_numpy(x_np),
            r=torch.from_numpy(r_np),
            lam=self.lam_tensor,
            y=torch.from_numpy(y_np),
        )
