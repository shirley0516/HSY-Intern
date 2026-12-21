"""读取项目内已有离线库。周频特征由日线聚合，不额外下载。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from dataset.data_source import (
    minute_year_archives,
    offline_stock_codes,
    offline_trade_dates,
    pool_membership,
    read_offline_stock,
    read_pool,
    resolve_pool_path,
    shenwan_industry_codes,
)

FEATURE_NAMES = ("high", "open", "low", "close", "vwap", "turnover")
DEFAULT_OFFLINE_ROOT = Path(__file__).resolve().parent
DEFAULT_POOL = "LX_STK_POOL_BASIC/advanceWholeMarketNew.parquet"


def resolve_offline_root(root: Optional[str | Path] = None) -> Path:
    """离线库默认在项目 data/。只读本地文件。"""

    path = Path(root) if root is not None else DEFAULT_OFFLINE_ROOT
    daily = path / "LX_STK_BASIC_DAILY"
    pool = path / "LX_STK_POOL_BASIC"
    if not daily.is_dir() or not pool.is_dir():
        raise FileNotFoundError(f"离线库不完整: {path}")
    return path


def load_trade_dates(
    root: Optional[str | Path] = None,
    begin_date: str = "20060104",
    end_date: str = "20991231",
) -> list[str]:
    return offline_trade_dates(resolve_offline_root(root), begin_date, end_date)


def load_stock_codes(root: Optional[str | Path] = None) -> list[str]:
    return offline_stock_codes(resolve_offline_root(root))


def load_pool_membership(
    trade_dates: Sequence[str],
    sec_ids: Sequence[str],
    root: Optional[str | Path] = None,
    pool_path: str = DEFAULT_POOL,
) -> np.ndarray:
    offline = resolve_offline_root(root)
    pool = read_pool(resolve_pool_path(offline, pool_path))
    return pool_membership(pool, trade_dates, sec_ids)


def load_industry_codes(
    trade_dates: Sequence[str],
    sec_ids: Sequence[str],
    root: Optional[str | Path] = None,
) -> np.ndarray:
    return shenwan_industry_codes(resolve_offline_root(root), trade_dates, sec_ids)


def read_stock_daily(code: str, root: Optional[str | Path] = None) -> dict[str, np.ndarray]:
    folder = resolve_offline_root(root) / "LX_STK_BASIC_DAILY" / code
    return read_offline_stock(folder)


def has_minute_archives(root: Optional[str | Path] = None) -> bool:
    return bool(minute_year_archives(resolve_offline_root(root)))


def aggregate_week_bars(
    daily: np.ndarray,
    daily_vol: np.ndarray,
    day_idx: int,
    stock_idx: np.ndarray,
    n_bars: int,
    bar_days: int = 5,
) -> np.ndarray:
    """把决策日往前的日线收成 n_bars 根周 K。

    每根覆盖 bar_days 个交易日。最高、最低取窗口内有效值；开盘取第一根有效开盘；
    收盘取最后一根有效收盘；vwap 用后复权成交量加权；换手率求和。
    返回形状 (N, n_bars, 6)，字段顺序与日 K 相同。
    """

    if n_bars <= 0 or bar_days <= 0:
        raise ValueError(f"周 K 参数非法: n_bars={n_bars}, bar_days={bar_days}")
    total_days = n_bars * bar_days
    start = day_idx - total_days + 1
    if start < 0:
        raise ValueError(f"决策日 {day_idx} 的周频窗口需要 {total_days} 个交易日")

    sub = np.asarray(daily[start : day_idx + 1, stock_idx, :], dtype=np.float64)
    sub = sub.reshape(n_bars, bar_days, len(stock_idx), 6)
    vol = np.asarray(daily_vol[start : day_idx + 1, stock_idx], dtype=np.float64)
    vol = vol.reshape(n_bars, bar_days, len(stock_idx))

    hi_slice = sub[:, :, :, 0]
    lo_slice = sub[:, :, :, 2]
    all_nan_hi = np.all(~np.isfinite(hi_slice), axis=1)
    all_nan_lo = np.all(~np.isfinite(lo_slice), axis=1)
    week_high = np.where(
        all_nan_hi,
        np.nan,
        np.nanmax(np.where(all_nan_hi[:, None, :], 0.0, hi_slice), axis=1),
    )
    week_low = np.where(
        all_nan_lo,
        np.nan,
        np.nanmin(np.where(all_nan_lo[:, None, :], 0.0, lo_slice), axis=1),
    )

    open_slice = sub[:, :, :, 1]
    open_valid = np.isfinite(open_slice)
    first_open = np.argmax(open_valid, axis=1)
    has_open = np.any(open_valid, axis=1)
    grid_k = np.arange(n_bars)[:, None]
    grid_n = np.arange(len(stock_idx))[None, :]
    week_open = np.where(has_open, open_slice[grid_k, first_open, grid_n], np.nan)

    close_slice = sub[:, :, :, 3]
    close_valid = np.isfinite(close_slice)
    last_close = bar_days - 1 - np.argmax(close_valid[:, ::-1, :], axis=1)
    has_close = np.any(close_valid, axis=1)
    week_close = np.where(has_close, close_slice[grid_k, last_close, grid_n], np.nan)

    vwap_slice = sub[:, :, :, 4]
    valid_vw = np.isfinite(vwap_slice) & np.isfinite(vol) & (vol > 0)
    sum_vol = np.sum(np.where(valid_vw, vol, 0.0), axis=1)
    num_vw = np.sum(np.where(valid_vw, vwap_slice * vol, 0.0), axis=1)
    week_vwap = np.where(sum_vol > 0, num_vw / np.where(sum_vol > 0, sum_vol, 1.0), np.nan)

    turn_slice = sub[:, :, :, 5]
    any_turn = np.any(np.isfinite(turn_slice), axis=1)
    week_turn = np.where(any_turn, np.nansum(turn_slice, axis=1), np.nan)

    return np.stack(
        [week_high, week_open, week_low, week_close, week_vwap, week_turn],
        axis=-1,
    ).transpose(1, 0, 2)
