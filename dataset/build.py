"""从 data 构建每日样本。特征和标签共用同一套计算，预测样本允许 y 为空。"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Type, TypeVar, Union

import numpy as np
import pandas as pd
import torch
import pyarrow as pa
import pyarrow.parquet as pq

from data.data import (
    aggregate_half_hour,
    aggregate_week_bars,
    align_stock_dates,
    apply_half_hour_adjust,
    iter_minute_frames,
    minute_years,
    offline_stock_codes,
    offline_trade_dates,
    pool_membership,
    read_offline_stock,
    read_pool,
    resolve_offline_root,
    resolve_pool_path,
    shenwan_industry_codes,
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
        fit_frozen: bool = True,
        apply_frozen: bool = True,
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
        self.fit_frozen = bool(fit_frozen)
        self.apply_frozen = bool(apply_frozen)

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
        if self.x_preprocess == "frozen_2016" and self.fit_frozen:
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

    def frozen_stats_path(self) -> Path:
        return sample_manifest_path(self.panel_dir, self.dataset_version).parent / f"frozen_stats_{self.frozen_end}.npz"

    def _fit_or_load_frozen_stats(self) -> dict:
        stats_path = self.frozen_stats_path()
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
        if self.x_preprocess == "frozen_2016" and not self.apply_frozen:
            x_cs = np.asarray(x_norm, dtype=np.float32)
        elif self.x_preprocess == "frozen_2016":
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
            "sample_x": "normalized" if self.x_preprocess == "frozen_2016" and not self.apply_frozen else "standardized",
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
        fit_frozen=False,
        apply_frozen=False,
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


# ---- shared config ----

FreqType = Literal["week", "day", "ms"]
LossType = Literal["neg_ic", "mse"]
XPreprocess = Literal["cross_section", "frozen_2016"]
GradClipMode = Literal["norm", "value"]
LRSchedule = Literal["cosine", "none"]

DEFAULT_SEQ_LEN = {
    "day": 20,
    "week": 20,  # 20 rolling 5-trading-day bars
    "ms": 40,    # 40 half-hour bars (5 trading days * 8 bars/day)
}

# 日频 D1、周频 D2、半小时 D3。行情面板只有一份，特征缓存按这个版本分开。
FREQ_DATASET_VERSION: Dict[FreqType, str] = {
    "day": "1",
    "week": "2",
    "ms": "3",
}


def experiment_model_tag(
    freq: FreqType,
    model_version: str,
    dataset_version: Optional[str] = None,
) -> str:
    """实验全名。日频 cmm1_D1_T1，周频 cmm1_D2_T2，半小时 cmm1_D3_T3，短窗口 cmm1_D4_T4。"""
    version = FREQ_DATASET_VERSION[freq] if dataset_version is None else str(dataset_version)
    return f"cmm1_D{version}_T{model_version}"

DEFAULT_SEEDS: Tuple[int, ...] = (3407, 0, 42, 1, 2, 1234, 7, 8, 9, 10)
DEFAULT_FEATURE_NAN_TOLERANCE: int = 2

TConfig = TypeVar("TConfig")


def _from_dict(cls: Type[TConfig], data: Dict[str, Any]) -> TConfig:
    valid_names = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - valid_names
    if unknown:
        raise ValueError(f"{cls.__name__} 存在未知配置项: {sorted(unknown)}")
    parsed: Dict[str, Any] = {}
    for k, v in data.items():
        if k == "quantile_limits" and isinstance(v, list):
            v = tuple(float(x) for x in v)
        elif k == "seeds" and isinstance(v, (list, tuple)):
            v = tuple(int(x) for x in v)
        elif k in ("dataset_version", "model_version"):
            v = str(v)
        parsed[k] = v
    return cls(**parsed)


@dataclass
class DatasetConfig:
    """Configuration for building the compact panel dataset under `dataset/`."""

    dataset_version: str = "1"
    freq: FreqType = "day"
    dataset_dir: str = "dataset"
    offline_root: str = ""
    pool_path: str = "LX_STK_POOL_BASIC/advanceWholeMarketNew.parquet"
    ms_bars_per_day: int = 8

    # Label horizon: close-to-close return from T+label_start to T+label_end
    label_start: int = 1
    label_end: int = 11

    # Cross-sectional preprocessing for r_cs and y_label
    winsorize_method: Literal["mad", "quantile"] = "mad"
    mad_n: float = 3.0
    quantile_limits: Tuple[float, float] = (0.01, 0.99)
    neutralize_label: bool = True
    min_stocks_per_day: int = 30

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> "DatasetConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if "dataset" in raw and isinstance(raw["dataset"], dict):
            raw = raw["dataset"]
        raw = {k: v for k, v in raw.items() if k in {f.name for f in fields(cls)}}
        return _from_dict(cls, raw)


@dataclass
class ModelConfig:
    """Configuration for CMMModel."""

    model_version: str = "1"
    input_dim: int = 6
    T: int = 20
    hidden_size: int = 64
    num_layers: int = 1
    dropout: float = 0.0
    use_abs_return: bool = False
    learnable_lambda: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        return _from_dict(cls, data)


@dataclass
class TrainConfig:
    """Configuration for cached feature slicing, multi-seed training, and evaluation."""

    dataset_dir: str = "dataset"
    cache_dir: Optional[str] = None  # None -> `<dataset_dir>/cache`
    freq: FreqType = "day"
    dataset_version: Optional[str] = None  # None -> FREQ_DATASET_VERSION[freq]
    output_dir: str = "runs"
    run_name: Optional[str] = None  # None -> auto `cmm1_D{x}_T{y}_s{seed}_{YYYYMMDD_HHMMSS}`

    # Dynamic window & time-decay hyperparameters (changeable without rebuilding dataset)
    T: int = 20
    L: Optional[int] = None      # None -> DEFAULT_SEQ_LEN[freq]
    week_bar_days: int = 5
    half_life: float = 10.0

    # Feature missing-value handling & cross-sectional preprocessing (cached per freq)
    feature_nan_tolerance: int = DEFAULT_FEATURE_NAN_TOLERANCE
    winsorize_method: Literal["mad", "quantile"] = "mad"
    mad_n: float = 3.0
    quantile_limits: Tuple[float, float] = (0.01, 0.99)
    # cross_section: 当日截面 MAD/分位数去极值 + 标准化（与日期无关的通用库默认值）。
    # frozen_2016: 每个滚动期用该期验证段开始前的样本估计中位数和离差，之后固定。
    x_preprocess: XPreprocess = "cross_section"
    # 换手率保持原值。True 会在建缓存时拒绝，避免沿用旧的对数换手。
    log_turnover: bool = False
    frozen_end: str = "20160101"
    frozen_mad_n: float = 7.0
    min_stocks_per_day: int = 30
    mmap: bool = True
    num_workers: int = 0

    # Time split ratios kept for compatibility; official training uses yearly rolling.
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    purge_days: int = 11
    label_end: int = 11
    # 样本外年份。2017 是 P1，2018 是 P2，之后顺延。已完成的期再跑会跳过。
    test_start_year: int = 2017
    test_end_year: int = 2026
    period_origin: int = 2017

    # Optimization (confirmed optimal defaults from controlled ablation)
    loss_type: LossType = "neg_ic"
    mse_standardize_alpha: bool = False
    epochs: int = 50
    lr: float = 1e-3
    lr_schedule: LRSchedule = "none"
    weight_decay: float = 0.0
    grad_clip: float = 3.0
    grad_clip_mode: GradClipMode = "value"
    batch_days: int = 1          # gradient accumulation across trading days
    patience: int = 10
    seed: int = DEFAULT_SEEDS[0]
    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    jobs_per_gpu: int = 1
    device: str = "auto"

    def resolved_seq_len(self) -> int:
        if self.L is not None:
            return self.L
        return DEFAULT_SEQ_LEN[self.freq]

    def resolved_dataset_version(self) -> str:
        if self.dataset_version:
            return str(self.dataset_version)
        return FREQ_DATASET_VERSION[self.freq]

    def resolved_log_turnover(self) -> bool:
        return False if self.log_turnover is None else bool(self.log_turnover)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainConfig":
        return _from_dict(cls, data)


def version_dir_name(prefix: str, version: str) -> str:
    """把版本号写成目录名。`1` 和 `D1` 都变成 `D1`。"""
    text = str(version).strip()
    head = prefix.upper()
    if len(text) >= 2 and text[0].upper() == head and text[1:].isdigit():
        return head + text[1:]
    return f"{head}{text}"


def cmm_artifact_dirs(
    project_root: str | Path,
    dataset_version: str,
    model_version: str,
    family: str = "cmm",
    family_version: str = "1",
) -> Tuple[Path, Path, Path]:
    """行情在 dataset/。训练代码在 training/，训练结果在 runs/。

    D 与 T 用同一个数字：日频 cmm1_D1_T1，周频 cmm1_D2_T2，半小时 cmm1_D3_T3。
    """
    root = Path(project_root)
    tag = (
        f"{family}{family_version}"
        f"_{version_dir_name('D', dataset_version)}"
        f"_{version_dir_name('T', model_version)}"
    )
    return (
        root / "dataset",
        root / "runs" / tag,
        root / "results" / tag,
    )


def period_name(year: int, origin: int = 2017) -> str:
    """样本外年份对应的期次。2017 是 P1，不随本次只训哪几年而改号。"""
    year = int(year)
    origin = int(origin)
    if year < origin:
        raise ValueError(f"样本外年份 {year} 早于 P1 的起点 {origin}")
    return f"P{year - origin + 1}"


def frequency_cache_dir(
    panel_dir: str | Path,
    dataset_version: str,
) -> Path:
    """日频、周频、半小时的标签目录：面板下的 D1、D2、D3。"""
    return Path(panel_dir) / version_dir_name("D", dataset_version)


def load_model_experiment_config(path: str | Path) -> Tuple[ModelConfig, TrainConfig]:
    """Load `model` and `train` configs from a unified JSON config file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    model_raw = dict(raw["model"])
    train_raw = dict(raw["train"])
    if "model_version" in raw and "model_version" not in model_raw:
        model_raw["model_version"] = raw["model_version"]
    return ModelConfig.from_dict(model_raw), TrainConfig.from_dict(train_raw)


def save_model_experiment_config(
    path: str | Path,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    dataset_version: Optional[str] = None,
    run_dir: Optional[str | Path] = None,
    split_info: Optional[Dict[str, Any]] = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {}
    if run_dir is not None:
        payload["run_dir"] = str(run_dir)
    if dataset_version is not None:
        payload["dataset_version"] = str(dataset_version)
    payload["model_version"] = str(model_cfg.model_version)
    payload["model_arch"] = "cmm1"
    payload["dataset_prefix"] = f"cmm/D{train_cfg.resolved_dataset_version()}"
    if split_info is not None:
        payload["split"] = split_info
    payload["model"] = model_cfg.to_dict()
    payload["train"] = train_cfg.to_dict()
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return p


# ---- panel helpers ----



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


# ---- preprocess ----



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


# ---- panel build ----



FEATURE_NAMES = ("high", "open", "low", "close", "vwap", "turnover")


def compute_r_and_labels(
    close_adj: np.ndarray,
    pre_close_adj: np.ndarray,
    is_open: np.ndarray,
    mcap: np.ndarray,
    industry: Optional[np.ndarray],
    cfg: DatasetConfig,
    in_pool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """计算全市场标准化日收益 r_cs、标签 y_label、监督掩码 valid_mask 与特征掩码 x_mask。

    - r_cs[t]: 当天开市股票 (is_open[t]) 的收盘收益率 closeA / preCloseA - 1，
      去极值、截面标准化后，非开市或缺失位置填 0。
    - y_label[t]: T+label_start 到 T+label_end 的复权收盘收益率，对当天在池且开市股票
      做行业 + 对数流通市值中性化（可选）与截面标准化。未来价格未知时保持 NaN。
    - valid_mask[t]: 当天最终 y 有效，只用于训练和验证。
    - x_mask[t]: 当天在池、开市且决策日收盘价有效。预测只看这一层和特征窗口。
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
    x_mask = (
        np.asarray(in_pool, dtype=bool)
        & np.asarray(is_open, dtype=bool)
        & np.isfinite(close_adj)
        & (close_adj > 0)
    )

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

    return r_cs, y_label, valid_mask, x_mask


_LOCKED_SPEC_KEYS = (
    "begin_date",
    "min_stocks_per_day",
    "pool_path",
)

_LABEL_FILES = ("r_cs.npy", "y_label.npy", "valid_mask.npy", "x_mask.npy")


def _spec(cfg: DatasetConfig, begin_date: str, end_date: str) -> Dict[str, Any]:
    return {
        "begin_date": str(begin_date),
        "end_date": str(end_date),
        "min_stocks_per_day": int(cfg.min_stocks_per_day),
        "pool_path": str(cfg.pool_path),
        "offline_root": str(cfg.offline_root),
    }


def label_spec(cfg: DatasetConfig) -> Dict[str, Any]:
    """Parameters that change r_cs, y_label and valid_mask."""
    return {
        "dataset_version": str(cfg.dataset_version),
        "label_start": int(cfg.label_start),
        "label_end": int(cfg.label_end),
        "neutralize_label": bool(cfg.neutralize_label),
        "winsorize_method": str(cfg.winsorize_method),
        "mad_n": float(cfg.mad_n),
        "quantile_limits": [float(cfg.quantile_limits[0]), float(cfg.quantile_limits[1])],
        "min_stocks_per_day": int(cfg.min_stocks_per_day),
        "pool_path": str(cfg.pool_path),
    }


def dataset_version_dir(panel_dir: str | Path, dataset_version: str) -> Path:
    return Path(panel_dir) / version_dir_name("D", dataset_version)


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
    ms_valid: np.ndarray,
) -> Dict[str, object]:
    meta: Dict[str, object] = {
        "format": "cmm_panel_v2",
        "dataset_version": str(cfg.dataset_version),
        "dates": list(trade_dates),
        "stocks": list(sec_ids),
        "features": list(FEATURE_NAMES),
        "n_dates": len(trade_dates),
        "n_stocks": len(sec_ids),
        "ms_bars_per_day": int(cfg.ms_bars_per_day),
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
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"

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
        "pre_close": job.out_dir / "pre_close.npy",
        "mcap": job.out_dir / "mcap.npy",
    }
    if not all(p.is_file() for p in paths.values()):
        for p in paths.values():
            if p.exists():
                p.unlink()
        state["daily_filled"] = []
        _save_state(job.state_path, state)

    daily = open_npy(paths["daily"], shape_ds + (6,), np.float32, np.nan)
    daily_vol = open_npy(paths["daily_vol"], shape_ds, np.float32, np.nan)
    pre_close = open_npy(paths["pre_close"], shape_ds, np.float32, np.nan)
    mcap = open_npy(paths["mcap"], shape_ds, np.float32, np.nan)

    panel = np.array([int(day) for day in job.trade_dates], dtype=np.int32)
    filled = set(state["daily_filled"])
    pending: List[str] = []
    daily_root = Path(job.cfg.offline_root) / "LX_STK_BASIC_DAILY"
    n_stocks = len(sec_ids)

    arrays = (daily, daily_vol, pre_close, mcap)

    for j, code in enumerate(sec_ids):
        if code in filled:
            continue
        stock = read_offline_stock(daily_root / code)
        rows, src = align_stock_dates(stock["di"], panel)
        if len(rows):
            open_mask = stock["is_open"][src]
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
                pre_close[open_rows, j] = stock["pre_close"][open_src]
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

    return daily, pre_close, mcap


def _step_industry(job: _PanelJob, sec_ids: Sequence[str]) -> Optional[np.ndarray]:
    if not job.cfg.neutralize_label:
        return None
    state = job.state
    path = job.out_dir / "industry.npy"
    expected = (len(job.trade_dates), len(sec_ids))
    if state.get("industry_done") and path.is_file():
        loaded = np.load(path, mmap_mode="r")
        if tuple(loaded.shape) == expected:
            return loaded
    industry = shenwan_industry_codes(job.cfg.offline_root, job.trade_dates, sec_ids)
    np.save(path, industry)
    state["industry_done"] = True
    _save_state(job.state_path, state)
    return industry


def write_dataset_labels(panel_dir: str | Path, cfg: DatasetConfig) -> Path:
    """Write r_cs, y_label and valid_mask for one dataset version under D{n}/.

    The market panel must already exist. A matching label_spec in that
    directory's meta.json keeps the existing files.
    """
    panel = Path(panel_dir)
    if not cfg.offline_root:
        raise ValueError("必须指定 offline_root")
    out = dataset_version_dir(panel, cfg.dataset_version)
    out.mkdir(parents=True, exist_ok=True)
    spec = label_spec(cfg)
    meta_path = out / "meta.json"

    state = _load_state(panel / "state.json")
    trade_dates = list(state.get("trade_dates") or [])
    sec_ids = list(state.get("stocks") or [])
    if (not trade_dates or not sec_ids) and (panel / "meta.json").is_file():
        with (panel / "meta.json").open("r", encoding="utf-8") as f:
            panel_meta = json.load(f)
        trade_dates = list(panel_meta.get("dates") or [])
        sec_ids = list(panel_meta.get("stocks") or [])
    if not trade_dates or not sec_ids:
        raise FileNotFoundError(f"行情面板尚未建好: {panel}")

    panel_sig = {
        "n_dates": len(trade_dates),
        "n_stocks": len(sec_ids),
        "first_date": str(trade_dates[0]),
        "last_date": str(trade_dates[-1]),
    }
    expected_shape = (len(trade_dates), len(sec_ids))
    if meta_path.is_file() and all((out / name).is_file() for name in _LABEL_FILES):
        with meta_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        y_shape = tuple(np.load(out / "y_label.npy", mmap_mode="r").shape)
        x_shape = tuple(np.load(out / "x_mask.npy", mmap_mode="r").shape)
        if (
            existing.get("label_spec") == spec
            and existing.get("panel") == panel_sig
            and y_shape == expected_shape
            and x_shape == expected_shape
        ):
            return out

    daily = np.load(panel / "daily.npy", mmap_mode="r")
    close = np.asarray(daily[:, :, 3], dtype=np.float64)
    pre_close = np.load(panel / "pre_close.npy", mmap_mode="r")
    is_open = np.isfinite(close)
    mcap = np.load(panel / "mcap.npy", mmap_mode="r")
    industry = None
    if cfg.neutralize_label:
        ind_path = panel / "industry.npy"
        industry_arr = None
        if ind_path.is_file():
            loaded = np.load(ind_path, mmap_mode="r")
            if tuple(loaded.shape) == expected_shape:
                industry_arr = loaded
        if industry_arr is None:
            industry_arr = shenwan_industry_codes(cfg.offline_root, trade_dates, sec_ids)
            np.save(ind_path, industry_arr)
        industry = industry_arr

    print(
        f"[labels] D{cfg.dataset_version} {trade_dates[0]}~{trade_dates[-1]} -> {out}",
        flush=True,
    )
    pool_file = resolve_pool_path(cfg.offline_root, cfg.pool_path)
    in_pool = pool_membership(read_pool(pool_file), trade_dates, sec_ids)
    r_cs, y_label, valid_mask, x_mask = compute_r_and_labels(
        close_adj=close,
        pre_close_adj=np.asarray(pre_close, dtype=np.float64),
        is_open=np.asarray(is_open, dtype=bool),
        mcap=np.asarray(mcap, dtype=np.float64),
        industry=None if industry is None else np.asarray(industry),
        cfg=cfg,
        in_pool=in_pool,
    )
    np.save(out / "r_cs.npy", r_cs)
    np.save(out / "y_label.npy", y_label)
    np.save(out / "valid_mask.npy", valid_mask)
    np.save(out / "x_mask.npy", x_mask)
    for stale in ("x.bin", "stock_idx.npy", "day_offsets.npy", "frozen_stats.npz"):
        stale_path = out / stale
        if stale_path.is_file():
            stale_path.unlink()

    meta: Dict[str, Any] = {}
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    meta["label_spec"] = spec
    meta["panel"] = panel_sig
    tmp = meta_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, meta_path)
    return out


def _minute_scale(job: _PanelJob, code: str, panel_dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """一只股票在面板日期上的后复权因子和未复权成交量。不落盘。"""
    stock = read_offline_stock(Path(job.cfg.offline_root) / "LX_STK_BASIC_DAILY" / code)
    rows, src = align_stock_dates(stock["di"], panel_dates)
    adj = np.full(len(panel_dates), np.nan, dtype=np.float64)
    vol = np.full(len(panel_dates), np.nan, dtype=np.float64)
    if len(rows):
        adj[rows] = stock["adj_factor"][src]
        vol[rows] = stock["volume_raw"][src]
    return adj, vol


def _step_minutes(
    job: _PanelJob,
    sec_ids: Sequence[str],
    daily: np.ndarray,
) -> np.ndarray:
    """把未压缩 1 分钟线收成后复权半小时线，写入 bar30m.npy 和 ms_valid.npy。"""
    state = job.state
    bar_path = job.out_dir / "bar30m.npy"
    ms_valid_path = job.out_dir / "ms_valid.npy"

    if not bar_path.is_file():
        state["minute_years_done"] = []
        state["minutes_done"] = False
    if state.get("minutes_done") and bar_path.is_file() and ms_valid_path.is_file():
        return np.load(ms_valid_path)

    years_needed = {day[:4] for day in job.trade_dates}
    years = [year for year in minute_years(job.cfg.offline_root) if year in years_needed]
    if not years:
        raise FileNotFoundError(
            f"未找到覆盖 {job.trade_dates[0]}~{job.trade_dates[-1]} 的未压缩 1 分钟目录: {job.cfg.offline_root}/LX_STK_BASIC_1MIN"
        )

    date_to_i = {day: i for i, day in enumerate(job.trade_dates)}
    ticker_to_j = {code.split(".")[0]: j for j, code in enumerate(sec_ids)}
    is_open_arr = np.isfinite(np.asarray(daily[:, :, 3], dtype=np.float64))
    panel_dates = np.array([int(day) for day in job.trade_dates], dtype=np.int32)
    scale_cache: Dict[str, tuple[np.ndarray, np.ndarray]] = {}

    bars = open_npy(bar_path, (len(job.trade_dates), 8, len(sec_ids), 6), np.float32, np.nan)
    done = set(state.get("minute_years_done") or [])

    def _keep(day: str, ticker: str) -> bool:
        i = date_to_i.get(day)
        j = ticker_to_j.get(ticker)
        return i is not None and j is not None and bool(is_open_arr[i, j])

    for year in years:
        if year in done:
            continue
        print(f"[ms] {year}", flush=True)
        current_day = None
        n_day = 0
        for day, ticker, frame in iter_minute_frames(job.cfg.offline_root, year, keep=_keep):
            if day != current_day:
                if current_day is not None:
                    bars.flush()
                    print(f"[ms] {current_day} rows={n_day}", flush=True)
                current_day = day
                n_day = 0
            i = date_to_i[day]
            j = ticker_to_j[ticker]
            code = sec_ids[j]
            scales = scale_cache.get(code)
            if scales is None:
                scales = _minute_scale(job, code, panel_dates)
                scale_cache[code] = scales
            price, volume = aggregate_half_hour(frame)
            bars[i, :, j, :] = apply_half_hour_adjust(
                price,
                volume,
                float(scales[0][i]),
                float(daily[i, j, 5]),
                float(scales[1][i]),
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
        raise ValueError("未压缩 1 分钟数据未产生任何满足最小股票数的有效交易日")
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
    5. 按该配置的数据集编号，把 r_cs、y_label、valid_mask、x_mask 写入 D{n}/
    6. 将未压缩 1 分钟线聚合成 8 根后复权半小时 K 线，写入 bar30m.npy 与 ms_valid.npy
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
    daily, _, _ = _step_write_daily(job, sec_ids)
    _step_industry(job, sec_ids)
    write_dataset_labels(job.out_dir, cfg)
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
        ms_valid = _step_minutes(job, sec_ids, daily)
    meta = write_meta(
        job.out_dir,
        cfg,
        job.trade_dates,
        sec_ids,
        np.asarray(ms_valid),
    )
    print(
        f"[panel] done dates={meta['n_dates']} stocks={meta['n_stocks']} "
        f"ms_valid_days={meta['ms_valid_days']}",
        flush=True,
    )
    return meta
