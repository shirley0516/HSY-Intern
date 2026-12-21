from __future__ import annotations

from typing import Literal, Optional, Sequence, Tuple, Union

import numpy as np


def make_time_decay(T: int, half_life: float = 10.0) -> np.ndarray:
    """Generate time half-life decay lambda(t) of shape (T,), float32.

    t = 1..T where t = T is the most recent day (lag0).
    lambda(t) = ln(2) * (t - 1) / half_life so larger t has larger lambda(t),
    and every `half_life` days the softmax weight doubles when s = 0.
    """
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    if half_life <= 0:
        raise ValueError(f"half_life must be positive, got {half_life}")
    t = np.arange(T, dtype=np.float64)
    lam = np.log(2.0) * t / float(half_life)
    return lam.astype(np.float32)


def winsorize_1d(
    arr: np.ndarray,
    method: Literal["mad", "quantile"] = "mad",
    mad_n: float = 3.0,
    quantile_limits: Tuple[float, float] = (0.01, 0.99),
) -> np.ndarray:
    """Cross-sectional winsorization on a 1D array, ignoring non-finite values."""
    out = np.asarray(arr, dtype=np.float64).copy()
    valid = np.isfinite(out)
    if valid.sum() < 3:
        return out

    vals = out[valid]
    if method == "mad":
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        if mad > 1e-12:
            scale = 1.4826 * mad * mad_n
            out[valid] = np.clip(vals, med - scale, med + scale)
    elif method == "quantile":
        lo, hi = np.quantile(vals, quantile_limits)
        out[valid] = np.clip(vals, lo, hi)
    else:
        raise ValueError(f"Unknown winsorize method: {method}")
    return out


def cs_standardize_1d(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Cross-sectional z-score standardization on a 1D array."""
    out = np.asarray(arr, dtype=np.float64).copy()
    valid = np.isfinite(out)
    if valid.sum() < 2:
        out[valid] = 0.0
        return out

    vals = out[valid]
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=0))
    if std < eps:
        out[valid] = 0.0
    else:
        out[valid] = (vals - mean) / std
    return out


def preprocess_1d(
    arr: np.ndarray,
    method: Literal["mad", "quantile"] = "mad",
    mad_n: float = 3.0,
    quantile_limits: Tuple[float, float] = (0.01, 0.99),
    fill_value: float = 0.0,
) -> np.ndarray:
    """Standard 3-step preprocessing: winsorize -> standardize -> fill missing."""
    out = winsorize_1d(arr, method=method, mad_n=mad_n, quantile_limits=quantile_limits)
    out = cs_standardize_1d(out)
    out = np.where(np.isfinite(out), out, fill_value)
    return out.astype(np.float32)


def preprocess_cross_section_matrix(
    mat: np.ndarray,
    method: Literal["mad", "quantile"] = "mad",
    mad_n: float = 3.0,
    quantile_limits: Tuple[float, float] = (0.01, 0.99),
    fill_value: Optional[float] = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Vectorized cross-sectional winsorization and z-score standardization along axis 0 (stocks).

    Supports shapes (N, D) or (N, L, F).
    When `fill_value` is None, non-finite values remain NaN instead of being filled with 0.
    """
    orig_shape = mat.shape
    N = orig_shape[0]
    arr = np.asarray(mat, dtype=np.float64).reshape(N, -1)
    arr = np.where(np.isfinite(arr), arr, np.nan)

    valid_counts = np.sum(np.isfinite(arr), axis=0)  # (C,)
    has_enough = valid_counts >= 3

    # 1) Winsorize along axis 0
    if np.any(has_enough):
        sub = arr[:, has_enough]
        if method == "mad":
            med = np.nanmedian(sub, axis=0, keepdims=True)
            mad = np.nanmedian(np.abs(sub - med), axis=0, keepdims=True)
            scale = 1.4826 * mad * mad_n
            lo = np.where(mad > 1e-12, med - scale, -np.inf)
            hi = np.where(mad > 1e-12, med + scale, np.inf)
            arr[:, has_enough] = np.clip(sub, lo, hi)
        elif method == "quantile":
            lo = np.nanquantile(sub, quantile_limits[0], axis=0, keepdims=True)
            hi = np.nanquantile(sub, quantile_limits[1], axis=0, keepdims=True)
            arr[:, has_enough] = np.clip(sub, lo, hi)
        else:
            raise ValueError(f"Unknown winsorize method: {method}")

    # 2) Cross-sectional z-score along axis 0
    fill_scalar = np.nan if fill_value is None else float(fill_value)
    has_two = valid_counts >= 2
    out = np.full_like(arr, fill_scalar, dtype=np.float64)
    if np.any(has_two):
        sub = arr[:, has_two]
        fin = np.isfinite(sub)
        mean = np.nanmean(sub, axis=0, keepdims=True)
        std = np.nanstd(sub, axis=0, ddof=0, keepdims=True)
        # A column that is constant up to float32 rounding (for example the last
        # half-hour close divided by the daily close) must stay 0, not O(1) noise.
        informative = std >= max(float(eps), 1e-4)
        safe_std = np.where(informative, std, 1.0)
        z = np.where(informative, (sub - mean) / safe_std, 0.0)
        z = np.where(fin, z, fill_scalar)
        out[:, has_two] = z

    return out.astype(np.float32).reshape(orig_shape)


def fill_and_filter_kline_window(
    kline: np.ndarray,
    feature_nan_tolerance: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-stock missing-bar filtering and forward-fill on aggregated K-line windows.

    Applied BEFORE price normalization and cross-sectional standardization:
      - A bar is considered missing if ANY of its features is non-finite.
      - If the oldest bar (index 0) is missing: drop the stock (never backfill).
      - For subsequent bars (index 1..L-1):
          * Any consecutive missing run with length <= feature_nan_tolerance:
            forward-fill all 6 columns together from the latest complete bar.
          * Any consecutive missing run with length > feature_nan_tolerance:
            drop the stock's sample for that day.

    Args:
        kline: shape (N, L, F) raw aggregated K-line window.
        feature_nan_tolerance: max allowed consecutive missing bars after bar 0 (>= 0).

    Returns:
        (filled, keep_mask):
            filled: shape (N_kept, L, F) float64 with no non-finite values.
            keep_mask: shape (N,) bool indicating retained stock rows.
    """
    if feature_nan_tolerance < 0:
        raise ValueError(
            f"feature_nan_tolerance 必须 >= 0，得到 {feature_nan_tolerance}"
        )
    arr = np.asarray(kline, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"kline 需为三维数组 (N, L, F)，得到 shape={arr.shape}")
    N, L, F = arr.shape
    if L <= 0:
        raise ValueError(f"窗口长度 L 必须 > 0，得到 {L}")
    if N == 0:
        return np.empty((0, L, F), dtype=np.float64), np.zeros((0,), dtype=bool)

    bar_missing = np.any(~np.isfinite(arr), axis=-1)  # (N, L)
    keep = ~bar_missing[:, 0]

    run_len = np.zeros(N, dtype=np.int32)
    max_run = np.zeros(N, dtype=np.int32)
    src_idx = np.empty((N, L), dtype=np.int32)
    src_idx[:, 0] = 0
    last_valid = np.zeros(N, dtype=np.int32)

    for k in range(1, L):
        m = bar_missing[:, k]
        run_len = np.where(m, run_len + 1, 0)
        max_run = np.maximum(max_run, run_len)
        last_valid = np.where(m, last_valid, k)
        src_idx[:, k] = last_valid

    keep &= max_run <= feature_nan_tolerance
    kept_rows = np.flatnonzero(keep)
    if len(kept_rows) == 0:
        return np.empty((0, L, F), dtype=np.float64), keep

    filled = arr[kept_rows[:, None], src_idx[kept_rows], :]
    return filled, keep


def frozen_mad_stats(
    values: Union[np.ndarray, Sequence[np.ndarray]],
    n_mad: float = 7.0,
) -> dict:
    """Panel-level median, MAD, mean and std computed column-by-column.

    MAD is the raw median absolute deviation from the median (without the 1.4826
    normal-consistency factor), matching `研究方法与核心公式.md`. Mean and std are
    computed after clipping to `median ± n_mad * MAD`.

    Accepts either a single ndarray `(..., F)` or a sequence of chunk ndarrays
    `(..., F)` to avoid allocating a monolithic float64 copy of the full panel.
    """
    if isinstance(values, np.ndarray):
        chunks = [values]
    else:
        chunks = [np.asarray(c) for c in values]
    if not chunks:
        raise ValueError("冻结统计量输入为空")

    n_features = int(chunks[0].shape[-1])
    flat_chunks: list[np.ndarray] = []
    finite_masks: list[np.ndarray] = []
    total_finite = 0
    for c in chunks:
        if c.shape[-1] != n_features:
            raise ValueError(f"chunk 特征维数不一致: 期望 {n_features}, 得到 {c.shape[-1]}")
        flat = c.reshape(-1, n_features)
        mask = np.isfinite(flat).all(axis=1)
        n_ok = int(mask.sum())
        if n_ok > 0:
            flat_chunks.append(flat)
            finite_masks.append(mask)
            total_finite += n_ok

    if total_finite < 3:
        raise ValueError(f"冻结统计量至少需要 3 行有限样本，得到 {total_finite}")

    # Use float32 working buffers for large panels (>1M rows) to cap peak RAM,
    # while keeping exact float64 precision on small inputs and in mean/std accumulation.
    work_dtype = np.float32 if total_finite > 1_000_000 else np.float64

    median = np.empty(n_features, dtype=np.float64)
    mad = np.empty(n_features, dtype=np.float64)
    mean = np.empty(n_features, dtype=np.float64)
    std = np.empty(n_features, dtype=np.float64)

    for j in range(n_features):
        col = np.empty(total_finite, dtype=work_dtype)
        offset = 0
        for flat, mask in zip(flat_chunks, finite_masks):
            vals = flat[mask, j]
            end = offset + len(vals)
            col[offset:end] = vals
            offset = end

        med_j = float(np.median(col))
        dev = np.abs(col - work_dtype(med_j))
        mad_j = float(np.median(dev))
        del dev

        if mad_j > 1e-12:
            lo_j = work_dtype(med_j - n_mad * mad_j)
            hi_j = work_dtype(med_j + n_mad * mad_j)
            np.clip(col, lo_j, hi_j, out=col)

        mean_j = float(np.mean(col, dtype=np.float64))
        std_j = float(np.std(col, dtype=np.float64))
        del col

        median[j] = med_j
        mad[j] = mad_j
        mean[j] = mean_j
        std[j] = std_j if std_j >= 1e-8 else 1.0

    return {
        "median": median,
        "mad": mad,
        "mean": mean,
        "std": std,
        "n_mad": float(n_mad),
    }


def apply_frozen_mad(
    values: np.ndarray,
    stats: dict,
    fill_value: Optional[float] = None,
) -> np.ndarray:
    """Clip and z-score with frozen panel stats.

    When `fill_value` is None (default), non-finite entries remain NaN so downstream
    finite checks catch corrupt inputs instead of silently zero-filling them.
    """
    arr = np.asarray(values, dtype=np.float64)
    fin = np.isfinite(arr)
    median = np.asarray(stats["median"], dtype=np.float64)
    mad = np.asarray(stats["mad"], dtype=np.float64)
    n_mad = float(stats["n_mad"])
    lo = np.where(mad > 1e-12, median - n_mad * mad, -np.inf)
    hi = np.where(mad > 1e-12, median + n_mad * mad, np.inf)
    clipped = np.clip(arr, lo, hi)
    out = (clipped - np.asarray(stats["mean"], dtype=np.float64)) / np.asarray(
        stats["std"], dtype=np.float64
    )
    fill_scalar = np.nan if fill_value is None else float(fill_value)
    out = np.where(fin & np.isfinite(out), out, fill_scalar)
    return out.astype(np.float32)


def normalize_kline_window(
    kline: np.ndarray,
    ref_close: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Divide the five price columns by the decision-day adjusted close.

    Turnover stays on its original scale. A missing or non-positive reference
    close marks that stock's prices as non-finite so the caller drops the row.

    Args:
        kline: shape (N, L, 6), order [high, open, low, close, vwap, turnover].
        ref_close: shape (N,) adjusted close on the decision day.
    """
    out = np.asarray(kline, dtype=np.float64).copy()
    if out.ndim != 3 or out.shape[-1] < 6:
        raise ValueError(f"kline 需为 (N, L, 6)，得到 shape={out.shape}")
    ref = np.asarray(ref_close, dtype=np.float64).reshape(-1)
    if ref.shape[0] != out.shape[0]:
        raise ValueError(f"ref_close 长度需为 {out.shape[0]}，得到 {ref.shape[0]}")
    ok = np.isfinite(ref) & (ref > eps)
    safe = np.where(ok, ref, 1.0)
    out[:, :, :5] = np.where(ok[:, None, None], out[:, :, :5] / safe[:, None, None], np.nan)
    turnover = out[:, :, 5]
    valid_to = np.isfinite(turnover) & (turnover >= 0.0)
    out[:, :, 5] = np.where(valid_to, turnover, np.nan)
    return out


def neutralize_label(
    y: np.ndarray,
    industry: Optional[np.ndarray] = None,
    log_mcap: Optional[np.ndarray] = None,
    winsorize_method: Literal["mad", "quantile"] = "mad",
    mad_n: float = 3.0,
    quantile_limits: Tuple[float, float] = (0.01, 0.99),
) -> np.ndarray:
    """Neutralize future return y against industry dummies and log market cap via OLS.

    Then apply cross-sectional standardization. Missing values remain NaN.
    """
    y_arr = winsorize_1d(
        y, method=winsorize_method, mad_n=mad_n, quantile_limits=quantile_limits
    )
    n = len(y_arr)
    valid = np.isfinite(y_arr)

    if log_mcap is not None:
        mcap = np.asarray(log_mcap, dtype=np.float64)
        valid = valid & np.isfinite(mcap)
    else:
        mcap = None

    ind = None
    if industry is not None:
        ind = np.asarray(industry)
        if np.issubdtype(ind.dtype, np.integer):
            valid = valid & (ind > 0)
        else:
            ind_str = ind.astype(object)
            missing = np.array(
                [v is None or v == "" or (isinstance(v, float) and np.isnan(v)) for v in ind_str],
                dtype=bool,
            )
            valid = valid & ~missing
            ind = ind_str.astype(str)

    design_cols = [np.ones((n, 1), dtype=np.float64)]

    if mcap is not None:
        mcap_valid = np.where(valid, mcap, np.nan)
        mcap_std = cs_standardize_1d(mcap_valid)
        design_cols.append(np.where(valid, mcap_std, 0.0)[:, None])

    if ind is not None:
        uniq = np.unique(ind[valid])
        if len(uniq) > 1:
            dummies = np.column_stack([(ind == cat).astype(np.float64) for cat in uniq[1:]])
            design_cols.append(dummies)

    X = np.hstack(design_cols)
    if int(valid.sum()) <= X.shape[1]:
        raise ValueError(
            f"有效样本数 {int(valid.sum())} 不足以对 {X.shape[1]} 个中性化变量做 OLS 回归"
        )

    resid = np.full(n, np.nan, dtype=np.float64)
    X_v = X[valid]
    y_v = y_arr[valid]
    beta, _, _, _ = np.linalg.lstsq(X_v, y_v, rcond=None)
    resid[valid] = y_v - X_v @ beta

    resid = cs_standardize_1d(resid)
    return resid.astype(np.float32)
