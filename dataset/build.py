"""从 data 构建每日样本。特征和标签共用同一套计算，预测样本允许 y 为空。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import DEFAULT_SEQ_LEN, DatasetConfig, FreqType, XPreprocess, version_dir_name
from data.data import aggregate_week_bars, resolve_offline_root
from dataset.build_dataset import build_panel, write_dataset_labels
from dataset.panel import load_panel_meta
from dataset.preprocess import (
    apply_frozen_mad,
    fill_and_filter_kline_window,
    frozen_mad_stats,
    make_time_decay,
    normalize_kline_window,
    preprocess_cross_section_matrix,
)

FAMILY = "cmm"
PERIOD = "P1"


def sample_dir(dataset_root: str | Path, dataset_version: str, period: str = PERIOD) -> Path:
    return Path(dataset_root) / FAMILY / version_dir_name("D", dataset_version) / period / "samples"


def sample_manifest_path(dataset_root: str | Path, dataset_version: str, period: str = PERIOD) -> Path:
    return sample_dir(dataset_root, dataset_version, period).parent / "dataset.json"


class DayFeatureEngine:
    """按决策日计算 CMM 特征。只使用截至 asof 的行情，不读取未来收益。"""

    def __init__(
        self,
        panel_dir: str | Path,
        dataset_version: str,
        freq: FreqType,
        seq_len: Optional[int] = None,
        week_bar_days: int = 5,
        feature_nan_tolerance: int = 2,
        winsorize_method: str = "mad",
        mad_n: float = 3.0,
        quantile_limits: tuple[float, float] = (0.01, 0.99),
        x_preprocess: XPreprocess = "cross_section",
        frozen_end: str = "20160101",
        frozen_mad_n: float = 7.0,
        T: int = 20,
        load_y: bool = True,
    ) -> None:
        self.panel_dir = Path(panel_dir)
        self.dataset_version = str(dataset_version)
        self.version_dir = self.panel_dir / version_dir_name("D", self.dataset_version)
        self.freq = freq
        self.seq_len = int(DEFAULT_SEQ_LEN[freq] if seq_len is None else seq_len)
        self.week_bar_days = int(week_bar_days)
        self.feature_nan_tolerance = int(feature_nan_tolerance)
        self.winsorize_method = winsorize_method
        self.mad_n = float(mad_n)
        self.quantile_limits = (float(quantile_limits[0]), float(quantile_limits[1]))
        self.x_preprocess = x_preprocess
        self.frozen_end = str(frozen_end)
        self.frozen_mad_n = float(frozen_mad_n)
        self.T = int(T)
        self.load_y = bool(load_y)

        meta = load_panel_meta(self.panel_dir)
        self.dates = [str(d) for d in meta["dates"]]
        self.stocks = np.asarray(meta["stocks"], dtype=str)
        self.n_features = len(meta["features"])
        self.bars_per_day = int(meta.get("ms_bars_per_day", 8))
        self.x_mask = np.load(self.version_dir / "x_mask.npy", mmap_mode="r")
        self.r_cs = np.load(self.version_dir / "r_cs.npy", mmap_mode="r")
        y_path = self.version_dir / "y_label.npy"
        self.y_label = np.load(y_path, mmap_mode="r") if self.load_y and y_path.is_file() else None

        self.daily = np.load(self.panel_dir / "daily.npy", mmap_mode="r")
        self.daily_vol = None
        self.bar30m = None
        self.ms_valid = None
        self.days_needed = 0
        if freq == "day":
            self.x_start = self.seq_len - 1
        elif freq == "week":
            self.daily_vol = np.load(self.panel_dir / "daily_vol.npy", mmap_mode="r")
            self.x_start = self.seq_len * self.week_bar_days - 1
        elif freq == "ms":
            bar_path = self.panel_dir / "bar30m.npy"
            valid_path = self.panel_dir / "ms_valid.npy"
            if not bar_path.is_file() or not valid_path.is_file():
                raise FileNotFoundError("半小时样本需要 bar30m.npy 与 ms_valid.npy")
            if not bool(np.load(valid_path).any()):
                raise FileNotFoundError("当前面板没有半小时线，不能构建 ms 样本")
            self.bar30m = np.load(bar_path, mmap_mode="r")
            self.ms_valid = np.load(valid_path)
            self.days_needed = (self.seq_len + self.bars_per_day - 1) // self.bars_per_day
            self.x_start = self.days_needed - 1
        else:
            raise ValueError(f"Unsupported freq: {freq}")

        self.frozen_stats: Optional[dict] = None
        if self.x_preprocess == "frozen_2016":
            self.frozen_stats = self._fit_or_load_frozen_stats()

    def restore_preprocess(self, payload: Optional[Dict[str, Any]]) -> None:
        """独立预测使用训练时保存的预处理参数，不再重新估计。"""

        if not payload:
            return
        stats = payload.get("frozen_stats")
        if self.x_preprocess == "frozen_2016":
            if not stats:
                raise ValueError("checkpoint 缺少冻结统计量")
            self.frozen_stats = {
                "median": np.asarray(stats["median"], dtype=np.float64),
                "mad": np.asarray(stats["mad"], dtype=np.float64),
                "mean": np.asarray(stats["mean"], dtype=np.float64),
                "std": np.asarray(stats["std"], dtype=np.float64),
                "n_mad": float(stats.get("n_mad", self.frozen_mad_n)),
            }

    def _visible_end(self, asof: Optional[int], t: int) -> int:
        visible = int(t if asof is None else asof)
        if visible < 0 or visible >= len(self.dates):
            raise ValueError(f"行情截止日下标非法: {visible}")
        if t > visible:
            raise ValueError(f"决策日 {self.dates[t]} 晚于行情截止日 {self.dates[visible]}")
        return visible

    def _raw_window(
        self,
        t: int,
        stock_idx: np.ndarray,
        daily: np.ndarray,
        daily_vol: Optional[np.ndarray],
        bar30m: Optional[np.ndarray],
    ) -> np.ndarray:
        n_cand = len(stock_idx)
        if t >= len(daily):
            raise ValueError(f"决策日 {self.dates[t]} 超出可见行情")
        if self.freq == "day":
            return np.asarray(
                daily[t - self.seq_len + 1 : t + 1, stock_idx, :], dtype=np.float64
            ).transpose(1, 0, 2)
        if self.freq == "week":
            assert daily_vol is not None
            return aggregate_week_bars(
                daily=daily,
                daily_vol=daily_vol,
                day_idx=t,
                stock_idx=stock_idx,
                n_bars=self.seq_len,
                bar_days=self.week_bar_days,
            )
        assert bar30m is not None
        sub = np.asarray(
            bar30m[t - self.days_needed + 1 : t + 1, :, stock_idx, :],
            dtype=np.float64,
        )
        return sub.transpose(2, 0, 1, 3).reshape(n_cand, -1, self.n_features)[:, -self.seq_len :, :]

    def _prepare_raw(self, t: int, visible: Optional[int] = None) -> Optional[Dict[str, Any]]:
        visible_end = int(len(self.dates) - 1 if visible is None else visible)
        if t > visible_end:
            raise ValueError(f"决策日 {self.dates[t]} 晚于行情截止日 {self.dates[visible_end]}")
        if t < self.x_start or t < self.T - 1:
            return None
        end = visible_end + 1
        daily = self.daily[:end]
        daily_vol = None if self.daily_vol is None else self.daily_vol[:end]
        bar30m = None if self.bar30m is None else self.bar30m[:end]
        ms_valid = None if self.ms_valid is None else self.ms_valid[:end]
        x_mask = self.x_mask[:end]
        if ms_valid is not None and not bool(ms_valid[t - self.days_needed + 1 : t + 1].all()):
            return None
        stock_idx = np.flatnonzero(np.asarray(x_mask[t], dtype=bool))
        n_cand = int(len(stock_idx))
        if n_cand < 2:
            return None
        x_raw = self._raw_window(t, stock_idx, daily, daily_vol, bar30m)
        x_filled, keep = fill_and_filter_kline_window(
            x_raw, feature_nan_tolerance=self.feature_nan_tolerance
        )
        kept_idx = stock_idx[keep]
        dropped = n_cand - int(len(kept_idx))
        if len(kept_idx) < 2:
            return {"n_cand": n_cand, "dropped": dropped, "kept_idx": None, "x_norm": None}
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

    def _fit_or_load_frozen_stats(self) -> dict:
        stats_path = sample_manifest_path(self.panel_dir, self.dataset_version).parent / "frozen_stats.npz"
        if stats_path.is_file():
            loaded = np.load(stats_path)
            if str(loaded["frozen_end"]) == self.frozen_end and float(loaded["n_mad"]) == self.frozen_mad_n:
                return {
                    "median": loaded["median"],
                    "mad": loaded["mad"],
                    "mean": loaded["mean"],
                    "std": loaded["std"],
                    "n_mad": float(loaded["n_mad"]),
                }
        chunks: list[np.ndarray] = []
        for t, day in enumerate(self.dates):
            if str(day) >= self.frozen_end:
                break
            prepared = self._prepare_raw(t)
            if prepared is None or prepared["x_norm"] is None:
                continue
            chunks.append(np.ascontiguousarray(prepared["x_norm"].reshape(-1, self.n_features), dtype=np.float32))
        if not chunks:
            raise ValueError(f"在 frozen_end={self.frozen_end!r} 之前没有足够窗口估计冻结统计量")
        stats = frozen_mad_stats(chunks, n_mad=self.frozen_mad_n)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            stats_path,
            median=stats["median"],
            mad=stats["mad"],
            mean=stats["mean"],
            std=stats["std"],
            n_mad=np.float64(stats["n_mad"]),
            frozen_end=np.asarray(self.frozen_end),
        )
        return stats

    def compute_day(self, t: int, asof: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """计算决策日 t 的特征。asof 限制可见行情末日，默认等于 t。"""

        visible = self._visible_end(asof, t)
        window_start = t - (self.seq_len - 1 if self.freq == "day" else 0)
        if self.freq == "week":
            window_start = t - self.seq_len * self.week_bar_days + 1
        elif self.freq == "ms":
            window_start = t - self.days_needed + 1
        if window_start < 0:
            return None
        prepared = self._prepare_raw(t, visible=visible)
        if prepared is None or prepared["x_norm"] is None:
            return None
        x_norm = prepared["x_norm"]
        if self.x_preprocess == "frozen_2016":
            assert self.frozen_stats is not None
            x_cs = apply_frozen_mad(x_norm, self.frozen_stats, fill_value=None)
        else:
            x_cs = preprocess_cross_section_matrix(
                x_norm,
                method=self.winsorize_method,  # type: ignore[arg-type]
                mad_n=self.mad_n,
                quantile_limits=self.quantile_limits,
                fill_value=None,
            )
        if not np.isfinite(x_cs).all():
            raise ValueError(f"标准化后 x 仍存在非有限值: day={self.dates[t]}")
        kept_idx = np.asarray(prepared["kept_idx"], dtype=np.int64)
        r_cs = self.r_cs[: visible + 1]
        r = np.asarray(r_cs[t - self.T + 1 : t + 1, kept_idx].T, dtype=np.float32)
        y = (
            np.asarray(self.y_label[t, kept_idx], dtype=np.float32)
            if self.y_label is not None
            else np.full(len(kept_idx), np.nan, dtype=np.float32)
        )
        return {
            "stock_idx": kept_idx,
            "stock_id": self.stocks[kept_idx],
            "x": np.asarray(x_cs, dtype=np.float32),
            "r": r,
            "y": y,
            "n_cand": int(prepared["n_cand"]),
            "dropped": int(prepared["dropped"]),
        }

    def preprocess_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "freq": self.freq,
            "L": self.seq_len,
            "T": self.T,
            "week_bar_days": self.week_bar_days,
            "feature_nan_tolerance": self.feature_nan_tolerance,
            "x_preprocess": self.x_preprocess,
            "frozen_end": self.frozen_end,
            "frozen_mad_n": self.frozen_mad_n,
            "winsorize_method": self.winsorize_method,
            "mad_n": self.mad_n,
            "quantile_limits": list(self.quantile_limits),
        }
        if self.frozen_stats is not None:
            payload["frozen_stats"] = {
                key: np.asarray(self.frozen_stats[key]).tolist()
                for key in ("median", "mad", "mean", "std")
            }
            payload["frozen_stats"]["n_mad"] = float(self.frozen_stats["n_mad"])
        return payload


def _fixed_list(values: np.ndarray) -> pa.FixedSizeListArray:
    arr = np.ascontiguousarray(values, dtype=np.float32)
    flat = pa.array(arr.reshape(-1), type=pa.float32())
    return pa.FixedSizeListArray.from_arrays(flat, arr.shape[1])


def save_day_samples(
    path: Path,
    stock_ids: Sequence[str],
    x: np.ndarray,
    r: np.ndarray,
    y: np.ndarray,
    label_end: Optional[int],
    trade_date: int,
) -> None:
    x_arr = np.asarray(x, dtype=np.float32)
    r_arr = np.asarray(r, dtype=np.float32)
    n = len(stock_ids)
    table = pa.table(
        {
            "tradeDate": pa.array([int(trade_date)] * n, type=pa.int32()),
            "stock_id": pa.array(list(stock_ids), type=pa.string()),
            "x": _fixed_list(x_arr.reshape(n, -1)),
            "r": _fixed_list(r_arr.reshape(n, -1)),
            "y": pa.array(np.asarray(y, dtype=np.float32), type=pa.float32()),
            "labelEnd": pa.array([label_end] * n, type=pa.int32()),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def load_day_samples(path: str | Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if frame.empty:
        return frame
    if not frame["stock_id"].is_unique:
        raise ValueError(f"{path} 的 stock_id 有重复")
    return frame


def write_daily_samples(
    engine: DayFeatureEngine,
    label_end: int = 11,
    begin_date: Optional[str] = None,
    end_date: Optional[str] = None,
    period: str = PERIOD,
) -> Path:
    """把每日样本写到 dataset/cmm/D{m}/P1/samples/{date}.parquet。"""

    out = sample_dir(engine.panel_dir, engine.dataset_version, period)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.parquet"):
        stale.unlink()
    n_saved = 0
    n_predictable = 0
    for t, day in enumerate(engine.dates):
        if begin_date is not None and str(day) < str(begin_date):
            continue
        if end_date is not None and str(day) > str(end_date):
            continue
        computed = engine.compute_day(t, asof=t)
        if computed is None:
            continue
        sell_day = t + int(label_end)
        label_end_date = int(engine.dates[sell_day]) if sell_day < len(engine.dates) else None
        y = np.asarray(computed["y"], dtype=np.float32)
        if label_end_date is None:
            y = np.full_like(y, np.nan)
        save_day_samples(
            out / f"{day}.parquet",
            computed["stock_id"],
            computed["x"],
            computed["r"],
            y,
            label_end_date,
            int(day),
        )
        n_saved += 1
        n_predictable += int(len(computed["stock_id"]))

    manifest = {
        "family": FAMILY,
        "dataset_version": engine.dataset_version,
        "period": period,
        "n_sample_days": n_saved,
        "n_predictable_rows": n_predictable,
        "dates": engine.dates,
        "stocks": engine.stocks.tolist(),
        "preprocess": engine.preprocess_payload(),
        "lambda": make_time_decay(engine.T, 10.0).tolist(),
        "label_end": int(label_end),
    }
    sample_manifest_path(engine.panel_dir, engine.dataset_version, period).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def build_features_for_day(
    panel_dir: str | Path,
    dataset_version: str,
    day: str | int,
    train_like: Dict[str, Any],
    freq: FreqType,
    asof: Optional[str | int] = None,
) -> Dict[str, Any]:
    """独立预测入口：只根据截至 asof 的行情重算当天特征。"""

    engine = DayFeatureEngine(
        panel_dir=panel_dir,
        dataset_version=dataset_version,
        freq=freq,
        seq_len=train_like.get("L"),
        week_bar_days=int(train_like.get("week_bar_days", 5)),
        feature_nan_tolerance=int(train_like.get("feature_nan_tolerance", 2)),
        winsorize_method=str(train_like.get("winsorize_method", "mad")),
        mad_n=float(train_like.get("mad_n", 3.0)),
        quantile_limits=tuple(train_like.get("quantile_limits", (0.01, 0.99))),
        x_preprocess=train_like.get("x_preprocess", "cross_section"),
        frozen_end=str(train_like.get("frozen_end", "20160101")),
        frozen_mad_n=float(train_like.get("frozen_mad_n", 7.0)),
        T=int(train_like.get("T", 20)),
    )
    dates = engine.dates
    day_key = str(day)
    asof_key = str(asof) if asof is not None else day_key
    if day_key not in dates or asof_key not in dates:
        raise ValueError(f"日期不在面板中: day={day_key}, asof={asof_key}")
    computed = engine.compute_day(dates.index(day_key), asof=dates.index(asof_key))
    if computed is None:
        raise ValueError(f"{day_key} 没有可预测样本")
    computed["date"] = day_key
    computed["engine"] = engine
    return computed


def build_dataset(
    *,
    offline_root: str | Path,
    dataset_dir: str | Path,
    dataset_cfg: DatasetConfig,
    train_like: Dict[str, Any],
    begin_date: str = "20060104",
    end_date: str = "20991231",
    skip_minutes: bool = False,
    sample_begin: Optional[str] = None,
    sample_end: Optional[str] = None,
) -> Dict[str, Any]:
    """读取已有离线库，建行情面板、标签和每日样本。"""

    root = resolve_offline_root(offline_root)
    panel_meta = build_panel(
        offline_root=root,
        begin_date=begin_date,
        end_date=end_date,
        dataset_dir=dataset_dir,
        dataset_version=dataset_cfg.dataset_version,
        label_start=dataset_cfg.label_start,
        label_end=dataset_cfg.label_end,
        neutralize_label=dataset_cfg.neutralize_label,
        pool_path=dataset_cfg.pool_path,
        min_stocks_per_day=dataset_cfg.min_stocks_per_day,
        skip_minutes=skip_minutes,
    )
    dataset_cfg.offline_root = str(root)
    dataset_cfg.dataset_dir = str(dataset_dir)
    write_dataset_labels(dataset_dir, dataset_cfg)
    engine = DayFeatureEngine(
        panel_dir=dataset_dir,
        dataset_version=dataset_cfg.dataset_version,
        freq=dataset_cfg.freq,
        seq_len=train_like.get("L"),
        week_bar_days=int(train_like.get("week_bar_days", 5)),
        feature_nan_tolerance=int(train_like.get("feature_nan_tolerance", 2)),
        winsorize_method=str(train_like.get("winsorize_method", "mad")),
        mad_n=float(train_like.get("mad_n", 3.0)),
        quantile_limits=tuple(train_like.get("quantile_limits", (0.01, 0.99))),
        x_preprocess=train_like.get("x_preprocess", "cross_section"),
        frozen_end=str(train_like.get("frozen_end", "20160101")),
        frozen_mad_n=float(train_like.get("frozen_mad_n", 7.0)),
        T=int(train_like.get("T", 20)),
    )
    samples = write_daily_samples(
        engine,
        label_end=int(dataset_cfg.label_end),
        begin_date=sample_begin,
        end_date=sample_end,
    )
    return {
        "panel": panel_meta,
        "samples": str(samples),
        "engine": engine,
    }
