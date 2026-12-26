"""读取项目内已有离线库。周频先读日线，再构建周 K。不额外下载。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd


FEATURE_NAMES = ("high", "open", "low", "close", "vwap", "turnover")
DEFAULT_OFFLINE_ROOT = Path(__file__).resolve().parent
DEFAULT_POOL = "LX_STK_POOL_BASIC/advanceWholeMarketNew.parquet"


def resolve_offline_root(root: Optional[str | Path] = None) -> Path:
    """离线库默认在项目 data/。只读已有文件。"""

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


def has_minute_data(root: Optional[str | Path] = None) -> bool:
    return minute_data_dir(resolve_offline_root(root)) is not None


def read_daily_window(
    trade_dates: Sequence[str],
    sec_ids: Sequence[str],
    root: Optional[str | Path] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """从离线库读取一段日线。

    返回 daily，形状 (日期, 股票, 6)，字段为高、开、低、收、vwap、换手；
    以及 daily_vol，形状 (日期, 股票)，后复权成交量。非开市日为 NaN。
    """

    offline = resolve_offline_root(root)
    panel = np.array([int(day) for day in trade_dates], dtype=np.int32)
    daily = np.full((len(trade_dates), len(sec_ids), 6), np.nan, dtype=np.float32)
    daily_vol = np.full((len(trade_dates), len(sec_ids)), np.nan, dtype=np.float32)
    daily_root = offline / "LX_STK_BASIC_DAILY"
    for j, code in enumerate(sec_ids):
        stock = read_offline_stock(daily_root / code)
        rows, src = align_stock_dates(stock["di"], panel)
        if not len(rows):
            continue
        open_mask = stock["is_open"][src]
        open_rows = rows[open_mask]
        open_src = src[open_mask]
        if not len(open_rows):
            continue
        daily[open_rows, j, 0] = stock["high"][open_src]
        daily[open_rows, j, 1] = stock["open"][open_src]
        daily[open_rows, j, 2] = stock["low"][open_src]
        daily[open_rows, j, 3] = stock["close"][open_src]
        daily[open_rows, j, 4] = stock["vwap"][open_src]
        daily[open_rows, j, 5] = stock["turnover"][open_src]
        daily_vol[open_rows, j] = stock["volume_adj"][open_src]
    return daily, daily_vol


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


def build_week_bars(
    daily: np.ndarray,
    daily_vol: np.ndarray,
    day_idx: int,
    stock_idx: np.ndarray,
    n_bars: int,
    bar_days: int = 5,
) -> np.ndarray:
    """由已读入的日线构建决策日的周 K。"""

    return aggregate_week_bars(
        daily=daily,
        daily_vol=daily_vol,
        day_idx=day_idx,
        stock_idx=stock_idx,
        n_bars=n_bars,
        bar_days=bar_days,
    )


def load_week_bars(
    trade_dates: Sequence[str],
    sec_ids: Sequence[str],
    day: str | int,
    n_bars: int = 20,
    bar_days: int = 5,
    root: Optional[str | Path] = None,
) -> np.ndarray:
    """读取决策日往前的日线，并构建 n_bars 根周 K。返回形状 (N, n_bars, 6)。"""

    dates = [str(item) for item in trade_dates]
    day_key = str(day)
    if day_key not in dates:
        raise ValueError(f"决策日不在交易日历中: {day_key}")
    day_idx = dates.index(day_key)
    total_days = int(n_bars) * int(bar_days)
    start = day_idx - total_days + 1
    if start < 0:
        raise ValueError(f"决策日 {day_key} 的周频窗口需要 {total_days} 个交易日")
    daily, daily_vol = read_daily_window(dates[start : day_idx + 1], sec_ids, root=root)
    return build_week_bars(
        daily=daily,
        daily_vol=daily_vol,
        day_idx=total_days - 1,
        stock_idx=np.arange(len(sec_ids)),
        n_bars=n_bars,
        bar_days=bar_days,
    )


# 半小时线时间边界（闭区间 [lo, hi]）。A 股 1 分钟线按结束分钟标记：
# 930 为开盘集合竞价，931..1000 为第 1 根，...，1101..1130 为第 4 根；
# 下午 1301..1330 为第 5 根（兼容 1300），...，1431..1500 为第 8 根（含收盘集合竞价）。
_HALF_HOUR_BINS = (
    (930, 1000),
    (1001, 1030),
    (1031, 1100),
    (1101, 1130),
    (1300, 1330),
    (1331, 1400),
    (1401, 1430),
    (1431, 1500),
)


def resolve_pool_path(offline_root: str | Path, pool_path: str | Path) -> Path:
    """相对路径挂在 offline_root 下，绝对路径直接使用。"""
    p = Path(pool_path)
    return p if p.is_absolute() else Path(offline_root) / p


def offline_trade_dates(root: str | Path, begin_date: str, end_date: str) -> List[str]:
    """离线交易日历与日线日期轴的交集。YYYYMMDD，升序。"""
    base = Path(root)
    days = np.fromfile(base / "LX_GEN_TIME_TRADEDAY" / "tradeDay.dat", dtype="<i4")
    daily = base / "LX_STK_BASIC_DAILY"
    stock_dirs = [p for p in daily.iterdir() if p.is_dir() and (p / "di.dat").is_file()]
    if not stock_dirs:
        raise FileNotFoundError(f"日线目录为空或缺少 di.dat: {daily}")
    # 选历史最长的一只股票作为日线日期轴，避免选中刚上市的新股
    ref_folder = max(stock_dirs, key=lambda p: (p / "di.dat").stat().st_size)
    axis = set(np.fromfile(ref_folder / "di.dat", dtype="<i4").tolist())
    begin, end = int(begin_date), int(end_date)
    result = [f"{int(day):08d}" for day in days if begin <= int(day) <= end and int(day) in axis]
    if not result:
        raise ValueError(f"日期区间 {begin_date}~{end_date} 内无可用交易日")
    return result


def offline_stock_codes(root: str | Path) -> List[str]:
    """日线目录名，即带交易所后缀的股票代码。"""
    daily = Path(root) / "LX_STK_BASIC_DAILY"
    codes = sorted(p.name for p in daily.iterdir() if p.is_dir() and (p / "di.dat").is_file())
    if not codes:
        raise FileNotFoundError(f"日线目录为空: {daily}")
    return codes


def read_offline_stock(folder: str | Path) -> dict[str, np.ndarray]:
    """一只股票的离线日线。

    高开低收、昨收基准和 vwap 用后复权。
    换手率把 turn 的基点除以 10000，得到成交量/无限售流通股数。
    volume_adj 为后复权成交量（周 K 线加权 vwap 用），volume_raw 为实际成交股数（半小时换手分配用）。
    流通市值 negMarketValue 单位是元。
    """
    path = Path(folder)
    di = np.fromfile(path / "di.dat", dtype="<i4")

    def f32(name: str) -> np.ndarray:
        return np.fromfile(path / f"{name}.dat", dtype="<f4")

    trade_status = f32("tradeStatus")
    return {
        "di": di,
        "high": f32("highA"),
        "open": f32("openA"),
        "low": f32("lowA"),
        "close": f32("closeA"),
        "pre_close": f32("preCloseA"),
        "vwap": f32("vwapA"),
        "turnover": f32("turn") / np.float32(10000),
        "volume_adj": f32("volumeA"),
        "volume_raw": f32("volumeN"),
        "adj_factor": f32("accumAdjFactorA"),
        "mcap": np.fromfile(path / "negMarketValue.dat", dtype="<f8").astype(np.float32),
        "is_open": trade_status == np.float32(1.0),
    }


def read_pool(path: str | Path) -> pd.DataFrame:
    """读取现成票池。行是交易日 YYYYMMDD，列是股票代码，1 表示当天在池内。"""
    pool = pd.read_parquet(path)
    pool.index = pd.Index([int(str(v).replace("-", "")[:8]) for v in pool.index], name="date")
    pool.columns = pool.columns.astype(str)
    return pool


def pool_membership(
    pool: pd.DataFrame,
    trade_dates: Sequence[str],
    sec_ids: Sequence[str],
) -> np.ndarray:
    """对齐到面板的日期和股票。值等于 1 表示当天在池。"""
    aligned = pool.reindex(index=[int(day) for day in trade_dates], columns=list(sec_ids))
    return aligned.eq(1).to_numpy(dtype=bool)


def shenwan_name_map(root: str | Path) -> dict[int, str]:
    """申万一级行业编号到名称（2021 版 31 个一级行业）。"""
    path = Path(root) / "LX_STK_INFO_INDUSTRY" / "申万行业分类(2021)_行业代码名称映射.parquet"
    names = pd.read_parquet(path)
    return {int(code): str(name) for code, name in zip(names["industryID"], names["industryName"])}


def shenwan_industry_codes(
    root: str | Path,
    trade_dates: Sequence[str],
    sec_ids: Sequence[str],
) -> np.ndarray:
    """申万一级行业编号，形状 (日期, 股票)。0 表示当天无分类。"""
    path = Path(root) / "LX_STK_INFO_INDUSTRY" / "申万行业分类(2021)_股票行业分类.parquet"
    wide = pd.read_parquet(path)
    aligned = wide.reindex(index=[int(day) for day in trade_dates], columns=list(sec_ids))
    raw = aligned.to_numpy(dtype=np.float64)
    out = np.zeros(raw.shape, dtype=np.int32)
    finite = np.isfinite(raw)
    out[finite] = raw[finite].astype(np.int32)
    return out


def align_stock_dates(di: np.ndarray, panel_dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """di 与面板日期的交集。返回面板行号，以及这些日期在该股票文件里的位置。"""
    pos = np.searchsorted(panel_dates, di)
    in_range = pos < len(panel_dates)
    clipped = np.minimum(pos, len(panel_dates) - 1)
    hit = in_range & (panel_dates[clipped] == di)
    return pos[hit], np.flatnonzero(hit)


_MINUTE_DIR = "LX_STK_BASIC_1MIN"


def minute_data_dir(root: str | Path) -> Optional[Path]:
    """未压缩的 1 分钟目录：`LX_STK_BASIC_1MIN/YYYYMMDD/ticker.fth`。"""
    path = Path(root) / _MINUTE_DIR
    return path if path.is_dir() else None


def minute_years(root: str | Path) -> List[str]:
    """未压缩 1 分钟目录里出现过的四位年份，升序。"""
    folder = minute_data_dir(root)
    if folder is None:
        return []
    years = {
        path.name[:4]
        for path in folder.iterdir()
        if path.is_dir() and len(path.name) == 8 and path.name.isdigit()
    }
    return sorted(years)


def read_minute_frame(root: str | Path, day: str, ticker: str) -> pd.DataFrame:
    """读出一只股票一天的未压缩 1 分钟线。"""
    folder = minute_data_dir(root)
    if folder is None:
        raise FileNotFoundError(f"未找到未压缩 1 分钟目录: {Path(root) / _MINUTE_DIR}")
    path = folder / day / f"{ticker}.fth"
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_feather(path)


def iter_minute_frames(
    root: str | Path,
    year: str,
    keep: Optional[Callable[[str, str], bool]] = None,
) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """按日期交出某一年的 (交易日, 6位代码, 1分钟表)。提供 keep 时跳过不需要的文件。"""
    folder = minute_data_dir(root)
    if folder is None:
        raise FileNotFoundError(f"未找到未压缩 1 分钟目录: {Path(root) / _MINUTE_DIR}")
    for day_dir in sorted(path for path in folder.iterdir() if path.is_dir() and path.name.startswith(year)):
        day = day_dir.name
        if len(day) != 8 or not day.isdigit():
            continue
        for path in sorted(day_dir.glob("*.fth")):
            ticker = path.stem
            if keep is not None and not keep(day, ticker):
                continue
            yield day, ticker, pd.read_feather(path)


def aggregate_half_hour(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """把一天的 1 分钟线收成 8 根半小时线。

    返回未复权价格 (8, 5)，顺序是高、开、低、收、vwap，以及每根的成交量 (8,)。
    vwap 用这一根里的成交额 / 成交量；有行情但零成交的半小时沿用该根收盘价。
    没有 bar 的价格是 NaN，成交量是 0。
    """
    price = np.full((8, 5), np.nan, dtype=np.float64)
    volume = np.zeros(8, dtype=np.float64)

    clock = frame["time"].to_numpy(dtype=np.int32)
    high = frame["high"].to_numpy(dtype=np.float64)
    open_ = frame["open"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)
    amount = frame["amount"].to_numpy(dtype=np.float64)
    vol = frame["volume"].to_numpy(dtype=np.float64)

    if len(clock) > 1 and np.any(clock[:-1] > clock[1:]):
        order = np.argsort(clock, kind="mergesort")
        clock = clock[order]
        high = high[order]
        open_ = open_[order]
        low = low[order]
        close = close[order]
        amount = amount[order]
        vol = vol[order]

    for b, (lo, hi) in enumerate(_HALF_HOUR_BINS):
        mask = (clock >= lo) & (clock <= hi)
        if not np.any(mask):
            continue
        price[b, 0] = np.max(high[mask])
        price[b, 1] = open_[mask][0]
        price[b, 2] = np.min(low[mask])
        price[b, 3] = close[mask][-1]
        volume[b] = np.sum(vol[mask])
        price[b, 4] = np.sum(amount[mask]) / volume[b] if volume[b] > 0 else price[b, 3]
    return price, volume


def apply_half_hour_adjust(
    price: np.ndarray,
    volume: np.ndarray,
    factor: float,
    day_turnover: float,
    day_volume: float,
) -> np.ndarray:
    """乘上当天后复权因子。换手按这一根成交量占当天成交量的比例，分日线换手率。"""
    out = np.full((8, 6), np.nan, dtype=np.float32)
    present = np.isfinite(price[:, 3])
    out[present, :5] = (price[present, :5] * factor).astype(np.float32)
    if np.isfinite(day_volume) and day_volume > 0.0 and np.isfinite(day_turnover):
        out[present, 5] = (day_turnover * (volume[present] / day_volume)).astype(np.float32)
    else:
        out[present, 5] = np.float32(0.0)
    return out
