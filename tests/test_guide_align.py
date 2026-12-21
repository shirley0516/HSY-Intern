"""对照研究指南核对滚动切分、预测不依赖 y，以及周频由日线构造。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pathlib import Path

from data.data import aggregate_week_bars
from config import TrainConfig, load_model_experiment_config
from dataset.panel import load_panel_meta
from training.dataset import feature_lookback_days, split_rolling_period
from training.train import yearly_day_splits
from utils.logger import setup_logger, close_logger


def _calendar() -> list[str]:
    days = []
    for year in range(2014, 2026):
        days.extend(
            [
                f"{year}0102",
                f"{year}0115",
                f"{year}0615",
                f"{year}1214",
                f"{year}1215",
                f"{year}1216",
                f"{year}1217",
                f"{year}1228",
                f"{year}1229",
                f"{year}1230",
                f"{year}1231",
            ]
        )
    return days


def test_lookback_uses_actual_cmm_windows() -> None:
    assert feature_lookback_days("day", 20, return_window=20) == 20
    assert feature_lookback_days("week", 20, week_bar_days=5, return_window=20) == 100
    assert feature_lookback_days("ms", 40, return_window=20) == 20
    assert feature_lookback_days("ms", 24, return_window=20) == 20


def test_rolling_split_uses_open_year_and_keeps_predict_without_y() -> None:
    dates = _calendar()
    split = split_rolling_period(dates, 2025, label_end=11, lookback=3)
    # 预测段按开仓年归属，不因标签尚未到期而缩短
    assert split["predict"]
    assert all(dates[i + 1].startswith("2025") for i in split["predict"])
    # 训练和验证经过 purge 后短于候选日
    assert len(split["train"]) < len(split["train_candidates"])
    assert len(split["valid"]) < len(split["valid_candidates"])
    # 预测日可以没有对应的监督样本
    assert split["predict"][-1] not in split["valid"]


def test_purge_follows_sell_date_against_next_stage_cutoff() -> None:
    dates = []
    for year in range(2014, 2026):
        dates.extend([f"{year}{month:02d}{day:02d}" for month in range(1, 13) for day in (5, 15, 25)])
        dates.append(f"{year}1231")
    dates = sorted(set(dates))
    split = split_rolling_period(dates, 2025, label_end=11, lookback=3)
    cutoff = split["valid_candidates"][0]
    for t in split["train"]:
        assert t + 11 <= cutoff
    for t in split["train_purge"]:
        assert t + 11 > cutoff
    pred_cutoff = split["predict"][0]
    for t in split["valid"]:
        assert t + 11 <= pred_cutoff
    for t in split["valid_purge"]:
        assert t + 11 > pred_cutoff
    assert split["predict"] == split_rolling_period(dates, 2025, label_end=11, lookback=3)["predict"]


def test_week_bars_are_built_from_daily_panel() -> None:
    daily = np.zeros((10, 1, 6), dtype=np.float32)
    daily[:, 0, 0] = np.arange(10) + 10  # high
    daily[:, 0, 1] = np.arange(10) + 9   # open
    daily[:, 0, 2] = np.arange(10) + 8   # low
    daily[:, 0, 3] = np.arange(10) + 9.5
    daily[:, 0, 4] = np.arange(10) + 9.4
    daily[:, 0, 5] = 1.0
    vol = np.ones((10, 1), dtype=np.float32)
    week = aggregate_week_bars(daily, vol, day_idx=9, stock_idx=np.array([0]), n_bars=2, bar_days=5)
    assert week.shape == (1, 2, 6)
    assert week[0, 0, 0] == pytest_approx_max(daily[0:5, 0, 0])
    assert week[0, 1, 3] == daily[9, 0, 3]
    assert week[0, 0, 5] == 5.0


def pytest_approx_max(values: np.ndarray) -> float:
    return float(np.max(values))


def test_logger_appends_utf8(tmp_path) -> None:
    path = tmp_path / "main.log"
    logger = setup_logger(path, "training", verbose=False)
    logger.info("第一次")
    close_logger(logger)
    logger = setup_logger(path, "training", verbose=False)
    logger.info("第二次")
    close_logger(logger)
    text = path.read_text(encoding="utf-8")
    assert "第一次" in text and "第二次" in text
    assert " - INFO - " in text


def test_predict_dataset_runs_without_y_file(tmp_path) -> None:
    from dataset.build import save_day_samples
    from training.dataset import CMMSampleDataset

    samples = tmp_path / "cmm" / "D1" / "P1" / "samples"
    samples.mkdir(parents=True)
    (tmp_path / "meta.json").write_text(
        '{"dates":["20240102","20240103"],"stocks":["000001.XSHE","600000.XSHG"],"n_dates":2,"n_stocks":2,"features":["high","open","low","close","vwap","turnover"]}',
        encoding="utf-8",
    )
    save_day_samples(
        samples / "20240103.parquet",
        ["000001.XSHE", "600000.XSHG"],
        np.ones((2, 1, 6), dtype=np.float32),
        np.ones((2, 1), dtype=np.float32),
        np.array([np.nan, np.nan], dtype=np.float32),
        None,
        20240103,
    )
    ds = CMMSampleDataset(
        dataset_dir=tmp_path,
        sample_folder=samples,
        day_indices=[1],
        T=1,
        L=1,
        require_y=False,
        min_stocks=2,
    )
    sample = ds[0]
    assert list(sample.stock) == ["000001.XSHE", "600000.XSHG"]
    assert np.isnan(sample.y.numpy()).all()


def test_sample_file_keeps_missing_y(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "stock_id": ["000001.XSHE", "600000.XSHG"],
            "x": [[0.1, 0.2], [0.3, 0.4]],
            "r": [[0.01] * 2, [0.02] * 2],
            "y": [0.03, np.nan],
            "labelEnd": [20250116, 20250116],
        }
    )
    path = tmp_path / "20241231.parquet"
    frame.to_parquet(path, index=False)
    loaded = pd.read_parquet(path)
    assert loaded["stock_id"].is_unique
    assert np.isnan(loaded.loc[1, "y"])


def test_default_training_split_uses_open_year_rolling() -> None:
    root = Path(__file__).resolve().parents[1]
    samples = root / "dataset" / "cmm" / "D1" / "P1" / "samples"
    if not samples.is_dir():
        return
    _, train_cfg = load_model_experiment_config(root / "configs" / "training" / "CMM1_D1_T1.json")
    train_cfg = TrainConfig(**{**train_cfg.to_dict(), "dataset_dir": str(root / "dataset"), "freq": "day", "dataset_version": "1"})
    train, valid, predict = yearly_day_splits(train_cfg, year=2017)
    dates = load_panel_meta(root / "dataset")["dates"]
    assert dates[train[0]] >= "20070104"
    assert dates[train[-1]] <= "20151216"
    assert dates[valid[0]] >= "20151231"
    assert dates[predict[0]] == "20161230"
    assert all(str(dates[i + 1]).startswith("2017") for i in predict)
