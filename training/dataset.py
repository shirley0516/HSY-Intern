"""读取每日样本，按开仓年和标签结束日构造训练、验证、预测输入。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dataset.build import (
    CrossSectionSample,
    apply_frozen_mad,
    load_day_samples,
    load_panel_meta,
    make_time_decay,
    sample_dir,
)


def feature_lookback_days(
    freq: str,
    seq_len: int,
    week_bar_days: int = 5,
    return_window: int = 20,
    ms_bars_per_day: int = 8,
) -> int:
    """特征窗口和收益窗口实际需要的交易日数，取两者较大值。"""

    if seq_len <= 0 or return_window <= 0:
        raise ValueError(f"窗口长度非法: L={seq_len}, T={return_window}")
    if freq == "day":
        feature_days = int(seq_len)
    elif freq == "week":
        feature_days = int(seq_len) * int(week_bar_days)
    elif freq == "ms":
        feature_days = (int(seq_len) + int(ms_bars_per_day) - 1) // int(ms_bars_per_day)
    else:
        raise ValueError(f"Unsupported freq: {freq}")
    return max(feature_days, int(return_window))


def opening_year(dates: Sequence[str], day_idx: int) -> Optional[int]:
    """决策日的下一交易日所在年份。没有下一交易日时返回 None。"""

    nxt = int(day_idx) + 1
    if nxt >= len(dates):
        return None
    return int(str(dates[nxt])[:4])


def sell_index(day_idx: int, label_end: int) -> int:
    return int(day_idx) + int(label_end)


def first_ready_index(lookback: int) -> int:
    """含决策日在内凑齐 lookback 个交易日后的首个下标。"""

    if lookback <= 0:
        raise ValueError(f"lookback 必须 > 0，得到 {lookback}")
    return int(lookback) - 1


def _stage_days(
    dates: Sequence[str],
    open_years: Sequence[Optional[int]],
    year_start: int,
    year_end: int,
    ready_from: int,
) -> List[int]:
    days: List[int] = []
    for t, year in enumerate(open_years):
        if year is None or t < ready_from:
            continue
        if year_start <= int(year) <= year_end:
            days.append(t)
    if not days:
        raise ValueError(f"开仓年 {year_start}~{year_end} 没有候选决策日")
    return days


def split_rolling_period(
    dates: Sequence[str],
    predict_year: int,
    *,
    label_end: int = 11,
    lookback: int = 20,
    train_years: int = 10,
    min_train_open_year: Optional[int] = None,
    max_train_years: Optional[int] = None,
) -> Dict[str, List[int]]:
    """按开仓年滚动切分一期。

    训练和验证必须能在本段监督截止日前算出 y；跨界标签只从监督集合剔除，
    日期和特征仍保留。预测段不检查 y，也不做 purge。
    """

    if label_end <= 1:
        raise ValueError(f"label_end 必须 > 1，得到 {label_end}")
    dates = [str(d) for d in dates]
    open_years = [opening_year(dates, t) for t in range(len(dates))]
    ready_from = first_ready_index(lookback)

    valid_year = int(predict_year) - 1
    train_year_end = int(predict_year) - 2
    span = int(max_train_years) if max_train_years is not None else int(train_years)
    train_year_start = train_year_end - span + 1
    if min_train_open_year is not None:
        train_year_start = max(train_year_start, int(min_train_open_year))
    if train_year_start > train_year_end:
        raise ValueError(
            f"{predict_year} 年训练开仓年不足: {train_year_start}~{train_year_end}"
        )

    train_cand = _stage_days(dates, open_years, train_year_start, train_year_end, ready_from)
    valid_cand = _stage_days(dates, open_years, valid_year, valid_year, ready_from)
    predict_cand = _stage_days(dates, open_years, int(predict_year), int(predict_year), ready_from)

    train_cutoff = valid_cand[0]
    valid_cutoff = predict_cand[0]

    def _supervised(days: Sequence[int], cutoff: int) -> Tuple[List[int], List[int]]:
        keep: List[int] = []
        purge: List[int] = []
        for t in days:
            sold = sell_index(t, label_end)
            if sold < len(dates) and sold <= cutoff:
                keep.append(t)
            else:
                purge.append(t)
        return keep, purge

    train, train_purge = _supervised(train_cand, train_cutoff)
    valid, valid_purge = _supervised(valid_cand, valid_cutoff)
    if not train or not valid or not predict_cand:
        raise ValueError(
            f"{predict_year} 年切分后为空: train={len(train)}, valid={len(valid)}, "
            f"predict={len(predict_cand)}"
        )
    return {
        "train": train,
        "valid": valid,
        "predict": list(predict_cand),
        "train_purge": train_purge,
        "valid_purge": valid_purge,
        "train_candidates": train_cand,
        "valid_candidates": valid_cand,
        "train_cutoff": train_cutoff,
        "valid_cutoff": valid_cutoff,
    }


def supervised_stock_mask(y: np.ndarray) -> np.ndarray:
    """训练和验证只保留最终 y 为有限值的股票。"""

    return np.isfinite(np.asarray(y, dtype=np.float64))


def prediction_stock_mask(x: np.ndarray) -> np.ndarray:
    """预测只要求特征有效，不读取未来收益。"""

    arr = np.asarray(x)
    if arr.ndim != 3:
        raise ValueError(f"x 需为 (N, L, F)，得到 shape={arr.shape}")
    return np.isfinite(arr).all(axis=(1, 2))


def _as_2d(values: pd.Series, width: int) -> np.ndarray:
    rows = []
    for item in values:
        arr = np.asarray(item, dtype=np.float32).reshape(-1)
        if arr.size != width:
            raise ValueError(f"样本宽度 {arr.size} 与预期 {width} 不一致")
        rows.append(arr)
    return np.stack(rows, axis=0) if rows else np.empty((0, width), dtype=np.float32)


def list_sample_dates(folder: str | Path) -> List[str]:
    path = Path(folder)
    if not path.is_dir():
        raise FileNotFoundError(f"缺少样本目录 {path}")
    return sorted(p.stem for p in path.glob("*.parquet"))


def load_training_rows(
    folder: str | Path,
    dates: Sequence[str],
    train_before: int,
    require_y: bool = True,
) -> pd.DataFrame:
    """读取截止日前的样本。训练和验证再按 labelEnd 与有限 y 筛选。"""

    frames = []
    root = Path(folder)
    for day in dates:
        day_int = int(str(day))
        if day_int >= int(train_before):
            break
        path = root / f"{day}.parquet"
        if not path.is_file():
            continue
        rows = load_day_samples(path)
        if rows.empty:
            continue
        if not rows["tradeDate"].eq(day_int).all():
            raise ValueError(f"{day} 样本日期异常")
        frames.append(rows)
    if not frames:
        raise ValueError(f"{folder} 在 {train_before} 前没有样本")
    samples = pd.concat(frames, ignore_index=True)
    samples = samples.loc[samples["labelEnd"].notna() & (samples["labelEnd"] <= int(train_before))]
    if require_y:
        samples = samples.loc[np.isfinite(samples["y"].to_numpy(dtype=np.float64))]
    return samples.reset_index(drop=True)


def sample_day_indices(
    dates: Sequence[str],
    folder: str | Path,
    min_stocks: int,
    require_y: bool,
) -> List[int]:
    """返回样本文件存在且股票数达标的决策日下标。"""

    root = Path(folder)
    eligible: List[int] = []
    for t, day in enumerate(dates):
        path = root / f"{day}.parquet"
        if not path.is_file():
            continue
        rows = load_day_samples(path)
        if require_y:
            n = int(np.isfinite(rows["y"].to_numpy(dtype=np.float64)).sum())
        else:
            n = int(len(rows))
        if n >= int(min_stocks):
            eligible.append(t)
    if not eligible:
        raise ValueError(f"无可用样本日: {folder}, require_y={require_y}")
    return eligible


class CMMSampleDataset(Dataset):
    """按交易日读取每日样本。训练和验证过滤有限 y，预测保留全部有效 X。"""

    def __init__(
        self,
        dataset_dir: str | Path,
        sample_folder: str | Path,
        day_indices: Sequence[int],
        T: int = 20,
        L: int = 20,
        half_life: float = 10.0,
        require_y: bool = True,
        min_stocks: int = 2,
        frozen_stats: Optional[dict] = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.sample_folder = Path(sample_folder)
        self.day_indices = [int(i) for i in day_indices]
        if not self.day_indices:
            raise ValueError("day_indices 不能为空")
        self.T = int(T)
        self.L = int(L)
        self.half_life = float(half_life)
        self.require_y = bool(require_y)
        self.min_stocks = int(min_stocks)
        self.frozen_stats = frozen_stats
        meta = load_panel_meta(self.dataset_dir)
        self.all_dates = [str(d) for d in meta["dates"]]
        self.lam_tensor = torch.from_numpy(make_time_decay(self.T, self.half_life))
        self._cache: Dict[int, CrossSectionSample] = {}

    @property
    def dates(self) -> List[str]:
        return [self.all_dates[i] for i in self.day_indices]

    def __len__(self) -> int:
        return len(self.day_indices)

    def __getitem__(self, idx: int) -> CrossSectionSample:
        t = self.day_indices[idx]
        cached = self._cache.get(t)
        if cached is not None:
            return cached
        day = self.all_dates[t]
        path = self.sample_folder / f"{day}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"缺少样本 {path}")
        rows = load_day_samples(path)
        x = _as_2d(rows["x"], self.L * 6).reshape(len(rows), self.L, 6)
        if self.frozen_stats is not None:
            x = apply_frozen_mad(x, self.frozen_stats, fill_value=None)
        r = _as_2d(rows["r"], self.T)
        y = rows["y"].to_numpy(dtype=np.float32)
        stocks = rows["stock_id"].astype(str).to_numpy()
        keep = prediction_stock_mask(x) & np.isfinite(r).all(axis=1)
        if self.require_y:
            keep &= supervised_stock_mask(y)
        if int(keep.sum()) < self.min_stocks:
            raise ValueError(f"交易日 {day} 可用股票不足")
        sample = CrossSectionSample(
            date=day,
            stock=stocks[keep],
            x=torch.from_numpy(np.ascontiguousarray(x[keep], dtype=np.float32)),
            r=torch.from_numpy(np.ascontiguousarray(r[keep], dtype=np.float32)),
            lam=self.lam_tensor,
            y=torch.from_numpy(np.ascontiguousarray(y[keep], dtype=np.float32)),
        )
        self._cache[t] = sample
        return sample


def default_sample_folder(dataset_dir: str | Path, dataset_version: str) -> Path:
    return sample_dir(dataset_dir, dataset_version)
