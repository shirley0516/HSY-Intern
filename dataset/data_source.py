from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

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


_MINUTE_PREFIX = "LX_STK_BASIC_1MIN_"


def minute_archive_year(path: str | Path) -> Optional[str]:
    """从 `LX_STK_BASIC_1MIN_2016.tar` 或 `.tar.gz` 取出四位年份。"""
    name = Path(path).name
    if not name.startswith(_MINUTE_PREFIX):
        return None
    if name.endswith(".tar.gz"):
        year = name[len(_MINUTE_PREFIX) : -len(".tar.gz")]
    elif name.endswith(".tar"):
        year = name[len(_MINUTE_PREFIX) : -len(".tar")]
    else:
        return None
    if len(year) == 4 and year.isdigit():
        return year
    return None


def minute_year_archives(root: str | Path) -> List[Path]:
    """离线库根目录下的 1 分钟年包，按年份升序。`.tar` 和 `.tar.gz` 都认，同一年两份都在时用 `.tar.gz`。"""
    found: dict[str, Path] = {}
    base = Path(root)
    for path in list(base.glob(f"{_MINUTE_PREFIX}*.tar.gz")) + list(base.glob(f"{_MINUTE_PREFIX}*.tar")):
        year = minute_archive_year(path)
        if year is None:
            continue
        previous = found.get(year)
        if previous is None or path.name.endswith(".tar.gz"):
            found[year] = path
    return [found[year] for year in sorted(found)]


def read_minute_frame(archive: str | Path, day: str, ticker: str) -> pd.DataFrame:
    """从年包里读出一只股票一天的 1 分钟线。"""
    target = f"{day}/{ticker}.fth"
    with tarfile.open(archive, "r:*") as tf:
        for member in tf:
            if member.isfile() and member.name.endswith(target):
                return pd.read_feather(io.BytesIO(tf.extractfile(member).read()))
    raise FileNotFoundError(target)


def iter_minute_frames(
    archive: str | Path,
    keep: Optional[Callable[[str, str], bool]] = None,
) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """按包内顺序交出 (交易日, 6位代码, 1分钟表)。提供 keep 时跳过不需要的文件。"""
    with tarfile.open(archive, "r:*") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".fth"):
                continue
            parts = member.name.split("/")
            day, ticker = parts[-2], parts[-1][:-4]
            if keep is not None and not keep(day, ticker):
                continue
            frame = pd.read_feather(io.BytesIO(tf.extractfile(member).read()))
            yield day, ticker, frame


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
