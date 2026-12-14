from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from cmm.config import DatasetConfig
from cmm.data_source import (
    aggregate_half_hour,
    align_stock_dates,
    apply_half_hour_adjust,
    iter_minute_frames,
    minute_year_archives,
    offline_stock_codes,
    offline_trade_dates,
    pool_membership,
    read_offline_stock,
    read_pool,
    resolve_pool_path,
    shenwan_industry_codes,
)
from cmm.preprocess import neutralize_label, preprocess_1d

FEATURE_NAMES = ("high", "open", "low", "close", "vwap", "turnover")


def compute_r_and_labels(
    close_adj: np.ndarray,
    pre_close_adj: np.ndarray,
    is_open: np.ndarray,
    mcap: np.ndarray,
    industry: Optional[np.ndarray],
    cfg: DatasetConfig,
    in_pool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算全市场标准化日收益 r_cs、标签 y_label 与有效样本掩码 valid_mask。

    - r_cs[t]: 当天开市股票 (is_open[t]) 的收盘收益率 closeA / preCloseA - 1，
      去极值、截面标准化后，非开市或缺失位置填 0。
    - y_label[t]: T+label_start 到 T+label_end 的复权收盘收益率，对当天在池且开市股票
      做行业 + 对数流通市值中性化（可选）与截面标准化。
    """
    d_len, s_len = close_adj.shape
    daily_ret = np.full((d_len, s_len), np.nan, dtype=np.float64)
    ok_ret = (
        is_open
        & np.isfinite(close_adj)
        & np.isfinite(pre_close_adj)
        & (pre_close_adj > 0)
    )
    daily_ret[ok_ret] = close_adj[ok_ret] / pre_close_adj[ok_ret] - 1.0

    r_cs = np.empty((d_len, s_len), dtype=np.float32)
    for t in range(d_len):
        r_cs[t] = preprocess_1d(
            daily_ret[t],
            method=cfg.winsorize_method,
            mad_n=cfg.mad_n,
            quantile_limits=cfg.quantile_limits,
            fill_value=0.0,
        )

    y_label = np.full((d_len, s_len), np.nan, dtype=np.float32)
    valid_mask = np.zeros((d_len, s_len), dtype=bool)

    last_label_day = d_len - 1 - cfg.label_end
    for t in range(0, last_label_day + 1):
        c_start = close_adj[t + cfg.label_start]
        c_end = close_adj[t + cfg.label_end]
        ok_y = np.isfinite(c_start) & (c_start > 0) & np.isfinite(c_end) & (c_end > 0)
        eligible = ok_y & in_pool[t] & is_open[t]

        if cfg.neutralize_label:
            assert industry is not None
            eligible = eligible & (industry[t] > 0) & np.isfinite(mcap[t]) & (mcap[t] > 0)

        if int(eligible.sum()) < cfg.min_stocks_per_day:
            continue

        idx = np.flatnonzero(eligible)
        y_t = c_end[idx] / c_start[idx] - 1.0

        if cfg.neutralize_label:
            assert industry is not None
            y_sub = neutralize_label(
                y_t,
                industry=industry[t, idx],
                log_mcap=np.log(mcap[t, idx]),
                winsorize_method=cfg.winsorize_method,
                mad_n=cfg.mad_n,
                quantile_limits=cfg.quantile_limits,
            )
        else:
            y_sub = preprocess_1d(
                y_t,
                method=cfg.winsorize_method,
                mad_n=cfg.mad_n,
                quantile_limits=cfg.quantile_limits,
                fill_value=np.nan,
            )

        fin = np.isfinite(y_sub)
        if int(fin.sum()) < cfg.min_stocks_per_day:
            continue

        valid_idx = idx[fin]
        y_label[t, valid_idx] = y_sub[fin]
        valid_mask[t, valid_idx] = True

    return r_cs, y_label, valid_mask


_LOCKED_SPEC_KEYS = (
    "begin_date",
    "label_start",
    "label_end",
    "neutralize_label",
    "winsorize_method",
    "mad_n",
    "quantile_limits",
    "min_stocks_per_day",
    "pool_path",
)


def _spec(cfg: DatasetConfig, begin_date: str, end_date: str) -> Dict[str, Any]:
    return {
        "begin_date": str(begin_date),
        "end_date": str(end_date),
        "label_start": int(cfg.label_start),
        "label_end": int(cfg.label_end),
        "neutralize_label": bool(cfg.neutralize_label),
        "winsorize_method": str(cfg.winsorize_method),
        "mad_n": float(cfg.mad_n),
        "quantile_limits": [float(cfg.quantile_limits[0]), float(cfg.quantile_limits[1])],
        "min_stocks_per_day": int(cfg.min_stocks_per_day),
        "pool_path": str(cfg.pool_path),
        "offline_root": str(cfg.offline_root),
    }


def _load_state(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_state(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def open_npy(path: Path, shape: tuple[int, ...], dtype: Any, fill_value: Any) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(dtype)
    if path.exists():
        return np.load(path, mmap_mode="r+")
    arr = np.lib.format.open_memmap(str(path), mode="w+", dtype=dtype, shape=shape)
    if fill_value is not None:
        arr[:] = fill_value
    arr.flush()
    return arr


def write_meta(
    out_dir: Path,
    cfg: DatasetConfig,
    trade_dates: Sequence[str],
    sec_ids: Sequence[str],
    valid_mask: np.ndarray,
    ms_valid: np.ndarray,
) -> Dict[str, object]:
    cfg.save_json(out_dir / "config.json")
    meta: Dict[str, object] = {
        "format": "cmm_panel_v2",
        "dataset_version": str(cfg.dataset_version),
        "dates": list(trade_dates),
        "stocks": list(sec_ids),
        "features": list(FEATURE_NAMES),
        "n_dates": len(trade_dates),
        "n_stocks": len(sec_ids),
        "ms_bars_per_day": int(cfg.ms_bars_per_day),
        "label_start": int(cfg.label_start),
        "label_end": int(cfg.label_end),
        "valid_days": int((np.asarray(valid_mask).sum(axis=1) >= cfg.min_stocks_per_day).sum()),
        "ms_valid_days": int(np.asarray(ms_valid, dtype=bool).sum()),
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def _empty_state(spec: Dict[str, Any]) -> Dict[str, Any]:
    state: Dict[str, Any] = dict(spec)
    state.update(
        {
            "trade_dates": None,
            "stocks": None,
            "daily_filled": [],
            "industry_done": False,
            "labels_done": False,
            "minute_years_done": [],
            "minutes_done": False,
        }
    )
    return state


@dataclass
class _PanelJob:
    """一次离线构建的目录和进度。每个步骤改 state 后立刻写回 state.json。"""

    cfg: DatasetConfig
    out_dir: Path
    chunk_dir: Path
    state_path: Path
    state: Dict[str, Any]
    trade_dates: List[str] = field(default_factory=list)


def _open_panel_job(cfg: DatasetConfig, begin_date: str, end_date: str) -> _PanelJob:
    if not cfg.offline_root:
        raise ValueError("必须指定 offline_root")
    if cfg.label_start < 0 or cfg.label_end <= cfg.label_start:
        raise ValueError(
            f"标签窗口非法: label_start={cfg.label_start}, label_end={cfg.label_end}"
        )

    out_dir = Path(cfg.dataset_dir)
    chunk_dir = out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    state_path = chunk_dir / "state.json"

    spec = _spec(cfg, begin_date, end_date)
    state = _load_state(state_path)
    if not state:
        state = _empty_state(spec)
        _save_state(state_path, state)
    else:
        for key in _LOCKED_SPEC_KEYS:
            if state.get(key) != spec[key]:
                raise ValueError(
                    f"断点目录 {out_dir} 的 {key}={state.get(key)!r} 与当前配置 {spec[key]!r} 不一致"
                )
        prev_root = state.get("offline_root")
        if prev_root and Path(str(prev_root)).resolve() != Path(str(spec["offline_root"])).resolve():
            raise ValueError(
                f"断点目录 {out_dir} 的 offline_root={prev_root!r} 与当前配置 {spec['offline_root']!r} 不一致"
            )
        if state.get("end_date") != spec["end_date"]:
            print(
                f"[panel] resume keeps locked end_date={state.get('end_date')} "
                f"(ignoring requested end_date={spec['end_date']})",
                flush=True,
            )

    print(
        f"[panel] dir={out_dir} range={state['begin_date']}~{state['end_date']}",
        flush=True,
    )
    return _PanelJob(
        cfg=cfg,
        out_dir=out_dir,
        chunk_dir=chunk_dir,
        state_path=state_path,
        state=state,
    )


def _step_calendar(job: _PanelJob) -> None:
    state = job.state
    if not state.get("trade_dates"):
        trade_dates = offline_trade_dates(
            job.cfg.offline_root, str(state["begin_date"]), str(state["end_date"])
        )
        state["trade_dates"] = trade_dates
        _save_state(job.state_path, state)
        print(
            f"[panel] trade dates {trade_dates[0]}~{trade_dates[-1]} n={len(trade_dates)}",
            flush=True,
        )
    job.trade_dates = list(state["trade_dates"])


def _step_universe(job: _PanelJob) -> List[str]:
    state = job.state
    if state.get("stocks"):
        return list(state["stocks"])
    daily_codes = set(offline_stock_codes(job.cfg.offline_root))
    pool_file = resolve_pool_path(job.cfg.offline_root, job.cfg.pool_path)
    pool_codes = set(read_pool(pool_file).columns)
    sec_ids = sorted(daily_codes & pool_codes)
    if not sec_ids:
        raise ValueError(f"日线目录与票池 {pool_file} 无共同股票")
    state["stocks"] = sec_ids
    _save_state(job.state_path, state)
    print(f"[panel] universe n={len(sec_ids)}", flush=True)
    return sec_ids


def _step_write_daily(job: _PanelJob, sec_ids: Sequence[str]) -> tuple:
    """按股票把离线日线写入面板数组。非开市日 (tradeStatus != 1) 在 K 线特征里记为 NaN。"""
    state = job.state
    shape_ds = (len(job.trade_dates), len(sec_ids))

    paths = {
        "daily": job.out_dir / "daily.npy",
        "daily_vol": job.out_dir / "daily_vol.npy",
        "close_adj": job.chunk_dir / "close_adj.npy",
        "pre_close_adj": job.chunk_dir / "pre_close_adj.npy",
        "vol_n": job.chunk_dir / "vol_n.npy",
        "adj_factor": job.chunk_dir / "adj_factor.npy",
        "mcap": job.chunk_dir / "mcap.npy",
        "is_open": job.chunk_dir / "is_open.npy",
    }
    if not all(p.is_file() for p in paths.values()):
        for p in paths.values():
            if p.exists():
                p.unlink()
        state["daily_filled"] = []
        _save_state(job.state_path, state)

    daily = open_npy(paths["daily"], shape_ds + (6,), np.float32, np.nan)
    daily_vol = open_npy(paths["daily_vol"], shape_ds, np.float32, np.nan)
    close_adj = open_npy(paths["close_adj"], shape_ds, np.float32, np.nan)
    pre_close_adj = open_npy(paths["pre_close_adj"], shape_ds, np.float32, np.nan)
    vol_n = open_npy(paths["vol_n"], shape_ds, np.float32, np.nan)
    adj_factor = open_npy(paths["adj_factor"], shape_ds, np.float32, np.nan)
    mcap = open_npy(paths["mcap"], shape_ds, np.float32, np.nan)
    is_open = open_npy(paths["is_open"], shape_ds, np.bool_, False)

    panel = np.array([int(day) for day in job.trade_dates], dtype=np.int32)
    filled = set(state["daily_filled"])
    pending: List[str] = []
    daily_root = Path(job.cfg.offline_root) / "LX_STK_BASIC_DAILY"
    n_stocks = len(sec_ids)

    arrays = (daily, daily_vol, close_adj, pre_close_adj, vol_n, adj_factor, mcap, is_open)

    for j, code in enumerate(sec_ids):
        if code in filled:
            continue
        stock = read_offline_stock(daily_root / code)
        rows, src = align_stock_dates(stock["di"], panel)
        if len(rows):
            open_mask = stock["is_open"][src]
            close_adj[rows, j] = stock["close"][src]
            is_open[rows, j] = open_mask

            open_rows = rows[open_mask]
            open_src = src[open_mask]
            if len(open_rows):
                daily[open_rows, j, 0] = stock["high"][open_src]
                daily[open_rows, j, 1] = stock["open"][open_src]
                daily[open_rows, j, 2] = stock["low"][open_src]
                daily[open_rows, j, 3] = stock["close"][open_src]
                daily[open_rows, j, 4] = stock["vwap"][open_src]
                daily[open_rows, j, 5] = stock["turnover"][open_src]
                daily_vol[open_rows, j] = stock["volume_adj"][open_src]
                pre_close_adj[open_rows, j] = stock["pre_close"][open_src]
                vol_n[open_rows, j] = stock["volume_raw"][open_src]
                adj_factor[open_rows, j] = stock["adj_factor"][open_src]
                mcap[open_rows, j] = stock["mcap"][open_src]

        pending.append(code)
        if len(pending) == 100 or j + 1 == n_stocks:
            for arr in arrays:
                arr.flush()
            state["daily_filled"].extend(pending)
            filled.update(pending)
            _save_state(job.state_path, state)
            print(f"[daily] {len(filled)}/{n_stocks}", flush=True)
            pending = []

    return daily, close_adj, pre_close_adj, vol_n, adj_factor, mcap, is_open


def _step_industry(job: _PanelJob, sec_ids: Sequence[str]) -> Optional[np.ndarray]:
    if not job.cfg.neutralize_label:
        return None
    state = job.state
    path = job.chunk_dir / "industry.npy"
    if state.get("industry_done") and path.is_file():
        return np.load(path)
    industry = shenwan_industry_codes(job.cfg.offline_root, job.trade_dates, sec_ids)
    np.save(path, industry)
    state["industry_done"] = True
    _save_state(job.state_path, state)
    return industry


def _step_labels(
    job: _PanelJob,
    close_adj: np.ndarray,
    pre_close_adj: np.ndarray,
    is_open: np.ndarray,
    mcap: np.ndarray,
    industry: Optional[np.ndarray],
    sec_ids: Sequence[str],
) -> np.ndarray:
    state = job.state
    label_files = ("r_cs.npy", "y_label.npy", "valid_mask.npy")
    if state.get("labels_done") and all((job.out_dir / name).is_file() for name in label_files):
        return np.load(job.out_dir / "valid_mask.npy", mmap_mode="r")

    print("[panel] building r_cs and y_label", flush=True)
    pool_file = resolve_pool_path(job.cfg.offline_root, job.cfg.pool_path)
    in_pool = pool_membership(read_pool(pool_file), job.trade_dates, sec_ids)
    r_cs, y_label, valid_mask = compute_r_and_labels(
        close_adj=np.asarray(close_adj, dtype=np.float64),
        pre_close_adj=np.asarray(pre_close_adj, dtype=np.float64),
        is_open=np.asarray(is_open, dtype=bool),
        mcap=np.asarray(mcap, dtype=np.float64),
        industry=industry,
        cfg=job.cfg,
        in_pool=in_pool,
    )
    np.save(job.out_dir / "r_cs.npy", r_cs)
    np.save(job.out_dir / "y_label.npy", y_label)
    np.save(job.out_dir / "valid_mask.npy", valid_mask)
    state["labels_done"] = True
    _save_state(job.state_path, state)
    return valid_mask


def _step_minutes(
    job: _PanelJob,
    sec_ids: Sequence[str],
    daily: np.ndarray,
    vol_n: np.ndarray,
    adj_factor: np.ndarray,
    is_open: np.ndarray,
) -> np.ndarray:
    """把 1 分钟年包收成后复权半小时线，写入 bar30m.npy 和 ms_valid.npy。"""
    state = job.state
    bar_path = job.out_dir / "bar30m.npy"
    ms_valid_path = job.out_dir / "ms_valid.npy"

    if not bar_path.is_file():
        state["minute_years_done"] = []
        state["minutes_done"] = False
    if state.get("minutes_done") and bar_path.is_file() and ms_valid_path.is_file():
        return np.load(ms_valid_path)

    years_needed = {day[:4] for day in job.trade_dates}
    archives = [
        p
        for p in minute_year_archives(job.cfg.offline_root)
        if p.name[len("LX_STK_BASIC_1MIN_") : -len(".tar.gz")] in years_needed
    ]
    if not archives:
        raise FileNotFoundError(
            f"未找到覆盖 {job.trade_dates[0]}~{job.trade_dates[-1]} 的 1 分钟年包: {job.cfg.offline_root}"
        )

    date_to_i = {day: i for i, day in enumerate(job.trade_dates)}
    ticker_to_j = {code.split(".")[0]: j for j, code in enumerate(sec_ids)}
    is_open_arr = np.asarray(is_open, dtype=bool)

    bars = open_npy(bar_path, (len(job.trade_dates), 8, len(sec_ids), 6), np.float32, np.nan)
    done = set(state.get("minute_years_done") or [])

    def _keep(day: str, ticker: str) -> bool:
        i = date_to_i.get(day)
        j = ticker_to_j.get(ticker)
        return i is not None and j is not None and bool(is_open_arr[i, j])

    for archive in archives:
        year = archive.name[len("LX_STK_BASIC_1MIN_") : -len(".tar.gz")]
        if year in done:
            continue
        print(f"[ms] {archive.name}", flush=True)
        current_day = None
        n_day = 0
        for day, ticker, frame in iter_minute_frames(archive, keep=_keep):
            if day != current_day:
                if current_day is not None:
                    bars.flush()
                    print(f"[ms] {current_day} rows={n_day}", flush=True)
                current_day = day
                n_day = 0
            i = date_to_i[day]
            j = ticker_to_j[ticker]
            price, volume = aggregate_half_hour(frame)
            bars[i, :, j, :] = apply_half_hour_adjust(
                price,
                volume,
                float(adj_factor[i, j]),
                float(daily[i, j, 5]),
                float(vol_n[i, j]),
            )
            n_day += 1
        if current_day is not None:
            bars.flush()
            print(f"[ms] {current_day} rows={n_day}", flush=True)
        done.add(year)
        state["minute_years_done"] = sorted(done)
        _save_state(job.state_path, state)

    bars.flush()
    ms_valid = np.array(
        [
            int(np.isfinite(bars[i, :, :, 3]).any(axis=0).sum()) >= job.cfg.min_stocks_per_day
            for i in range(len(job.trade_dates))
        ],
        dtype=bool,
    )
    if not ms_valid.any():
        raise ValueError("1 分钟年包未产生任何满足最小股票数的有效交易日")
    np.save(ms_valid_path, ms_valid)
    state["minutes_done"] = True
    _save_state(job.state_path, state)
    return ms_valid


def build_panel(
    *,
    offline_root: str | Path,
    begin_date: str,
    end_date: str,
    dataset_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    dataset_version: str | None = None,
    label_start: int | None = None,
    label_end: int | None = None,
    neutralize_label: bool | None = None,
    pool_path: str | None = None,
    min_stocks_per_day: int | None = None,
    skip_minutes: bool = False,
) -> Dict[str, object]:
    """从离线库构建 CMM 面板，供 week / day / ms 三个频率共用。

    步骤（已完成步骤会跳过，断线后可用同一命令续跑）：
    1. 读取交易日历与日线日期轴的交集
    2. 取日线与票池共同股票作为股票轴
    3. 逐股写入后复权日线（停牌/未开市日置 NaN）及复权因子、成交量、流通市值
    4. 按交易日读取申万一级行业（neutralize_label=True 时）
    5. 计算全市场标准化收益率 r_cs 与中性化未来收益标签 y_label
    6. 将 1 分钟年包聚合成 8 根后复权半小时 K 线，写入 bar30m.npy 与 ms_valid.npy
       （skip_minutes=True 时跳过，ms_valid 全为 False，只供 day / week）
    """
    cfg = DatasetConfig.from_json(config_path) if config_path else DatasetConfig()
    cfg.offline_root = str(offline_root)
    if dataset_dir is not None:
        cfg.dataset_dir = str(dataset_dir)
    if dataset_version is not None:
        cfg.dataset_version = str(dataset_version)
    if label_start is not None:
        cfg.label_start = label_start
    if label_end is not None:
        cfg.label_end = label_end
    if neutralize_label is not None:
        cfg.neutralize_label = neutralize_label
    if pool_path is not None:
        cfg.pool_path = pool_path
    if min_stocks_per_day is not None:
        cfg.min_stocks_per_day = min_stocks_per_day

    job = _open_panel_job(cfg, begin_date, end_date)
    _step_calendar(job)
    sec_ids = _step_universe(job)
    daily, close_adj, pre_close_adj, vol_n, adj_factor, mcap, is_open = _step_write_daily(
        job, sec_ids
    )
    industry = _step_industry(job, sec_ids)
    valid_mask = _step_labels(job, close_adj, pre_close_adj, is_open, mcap, industry, sec_ids)
    if skip_minutes:
        bar_path = job.out_dir / "bar30m.npy"
        ms_valid_path = job.out_dir / "ms_valid.npy"
        if job.state.get("minutes_done") and bar_path.is_file() and ms_valid_path.is_file():
            print("[panel] skip minute bars (keeping existing bar30m.npy / ms_valid.npy)", flush=True)
            ms_valid = np.load(ms_valid_path)
        else:
            print("[panel] skip minute bars (day/week only)", flush=True)
            ms_valid = np.zeros(len(job.trade_dates), dtype=bool)
            np.save(ms_valid_path, ms_valid)
            if job.state.get("minutes_done"):
                job.state["minutes_done"] = False
                _save_state(job.state_path, job.state)
    else:
        ms_valid = _step_minutes(job, sec_ids, daily, vol_n, adj_factor, is_open)
    meta = write_meta(
        job.out_dir,
        cfg,
        job.trade_dates,
        sec_ids,
        np.asarray(valid_mask),
        np.asarray(ms_valid),
    )
    print(
        f"[panel] done dates={meta['n_dates']} stocks={meta['n_stocks']} "
        f"valid_days={meta['valid_days']} ms_valid_days={meta['ms_valid_days']}",
        flush=True,
    )
    return meta
