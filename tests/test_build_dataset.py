"""离线库读取、面板构建与 week/day/ms 训练端到端测试。本地读 cmm/data，不上传。"""

from __future__ import annotations

import json
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dataset.build import DayFeatureEngine, sample_dir, write_daily_samples
from dataset.build_dataset import build_panel, write_dataset_labels
from config import DEFAULT_SEEDS, DatasetConfig, ModelConfig, TrainConfig
from training.dataset import CMMSampleDataset, sample_day_indices
from training.trainer import loadModel, predictModel
from dataset.data_source import (
    aggregate_half_hour,
    apply_half_hour_adjust,
    offline_trade_dates,
    read_minute_frame,
    read_offline_stock,
    read_pool,
    shenwan_industry_codes,
    shenwan_name_map,
)
from training.train import train_and_evaluate, train_ensemble

SAMPLE_ROOT = Path(__file__).resolve().parents[1] / "data"


def _short_day_splits(panel_dir: Path, samples: Path, min_stocks: int) -> tuple[list[int], list[int], list[int]]:
    dates = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))["dates"]
    eligible_y = sample_day_indices(dates, samples, min_stocks=min_stocks, require_y=True)
    eligible_x = sample_day_indices(dates, samples, min_stocks=min_stocks, require_y=False)
    n = len(eligible_y)
    train = eligible_y[: max(4, n // 2)]
    valid = eligible_y[len(train) : len(train) + max(2, n // 5)]
    predict = [idx for idx in eligible_x if idx > valid[-1]]
    if not train or not valid or not predict:
        raise AssertionError(f"合成样本不足以切分: train={len(train)}, valid={len(valid)}, predict={len(predict)}")
    return train, valid, predict


def _write_samples(
    panel_dir: Path,
    freq: str,
    L: int,
    *,
    week_bar_days: int = 2,
    T: int = 5,
    dataset_version: str = "1",
    label_end: int = 3,
) -> Path:
    engine = DayFeatureEngine(
        panel_dir=panel_dir,
        dataset_version=dataset_version,
        freq=freq,  # type: ignore[arg-type]
        seq_len=L,
        week_bar_days=week_bar_days,
        feature_nan_tolerance=2,
        x_preprocess="cross_section",
        T=T,
    )
    return write_daily_samples(engine, label_end=label_end)


def _write_vec(path: Path, values, dtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(values, dtype=dtype).tofile(path)


def _write_offline_stock(
    folder: Path,
    dates: list[int],
    close: list[float],
    turn: list[float],
    trade_status: list[float] | None = None,
    pre_close: list[float] | None = None,
    adj_factor: float = 2.0,
) -> None:
    n = len(dates)
    ts = [1.0] * n if trade_status is None else trade_status
    pre = [close[0] * 0.99] + close[:-1] if pre_close is None else pre_close
    # 模拟真实离线库：停牌日 openA/highA/lowA 为 0，closeA/vwapA 沿用昨收，volume=0，turn=NaN
    open_a = [0.0 if t == 0.0 else c - 0.5 for c, t in zip(close, ts)]
    high_a = [0.0 if t == 0.0 else c + 0.5 for c, t in zip(close, ts)]
    low_a = [0.0 if t == 0.0 else c - 1.0 for c, t in zip(close, ts)]
    turn_v = [np.nan if t == 0.0 else v for v, t in zip(turn, ts)]
    vol_n = [0.0 if t == 0.0 else 1000.0 for t in ts]
    vol_a = [0.0 if t == 0.0 else 500.0 for t in ts]

    _write_vec(folder / "di.dat", dates, "<i4")
    _write_vec(folder / "highA.dat", high_a, "<f4")
    _write_vec(folder / "openA.dat", open_a, "<f4")
    _write_vec(folder / "lowA.dat", low_a, "<f4")
    _write_vec(folder / "closeA.dat", close, "<f4")
    _write_vec(folder / "preCloseA.dat", pre, "<f4")
    _write_vec(folder / "vwapA.dat", close, "<f4")
    _write_vec(folder / "turn.dat", turn_v, "<f4")
    _write_vec(folder / "volumeN.dat", vol_n, "<f4")
    _write_vec(folder / "volumeA.dat", vol_a, "<f4")
    _write_vec(folder / "tradeStatus.dat", ts, "<f4")
    _write_vec(folder / "negMarketValue.dat", [1.0e9] * n, "<f8")
    _write_vec(folder / "accumAdjFactorA.dat", [adj_factor] * n, "<f4")


def _write_pool(path: Path, dates: list[int], values: dict[str, list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(values, index=dates).to_parquet(path)


def _write_industry(root: Path, dates: list[int], values: dict[str, list]) -> None:
    industry_dir = root / "LX_STK_INFO_INDUSTRY"
    industry_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(values, index=dates).to_parquet(
        industry_dir / "申万行业分类(2021)_股票行业分类.parquet"
    )
    pd.DataFrame(
        {
            "industryID": [1032121, 1032101],
            "indexSymbol": ["801780", "801010"],
            "industryName": ["银行", "农林牧渔"],
        }
    ).to_parquet(industry_dir / "申万行业分类(2021)_行业代码名称映射.parquet")


def _write_minute_year_archive(
    root: Path,
    year: str,
    entries: list[tuple[str, str, pd.DataFrame]],
) -> None:
    tmp_dir = root / f"_tmp_1min_{year}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(root / f"LX_STK_BASIC_1MIN_{year}.tar.gz", "w:gz") as tf:
        for day, ticker, frame in entries:
            fth = tmp_dir / f"{day}_{ticker}.fth"
            frame.to_feather(fth)
            tf.add(fth, arcname=f"LX_STK_BASIC_1MIN/{day}/{ticker}.fth")
            fth.unlink()
    tmp_dir.rmdir()


def test_local_sample_opens_and_aligns() -> None:
    """本地 data/ 是完整离线库，只在测试里读。训练脚本按项目目录下的 data/ 读取。"""
    dates = offline_trade_dates(SAMPLE_ROOT, "20240102", "20240131")
    assert dates[0] == "20240102"
    assert dates[-1] <= "20240131"

    stock = read_offline_stock(SAMPLE_ROOT / "LX_STK_BASIC_DAILY" / "000001.XSHE")
    assert len(stock["di"]) == len(stock["close"]) == len(stock["pre_close"])
    assert stock["is_open"].dtype == np.bool_

    pool = read_pool(SAMPLE_ROOT / "LX_STK_POOL_BASIC" / "advanceWholeMarketNew.parquet")
    assert "000001.XSHE" in pool.columns

    codes = shenwan_industry_codes(SAMPLE_ROOT, ["20060104", "20261117"], ["000001.XSHE"])
    names = shenwan_name_map(SAMPLE_ROOT)
    assert int(codes[0, 0]) == 1032133
    assert names[int(codes[1, 0])] == "银行"

    # 验证 1 分钟聚合覆盖全部 241 根（含 1130），8 根成交量之和严格等于日线 volumeN
    frame = read_minute_frame(SAMPLE_ROOT / "LX_STK_BASIC_1MIN_2019.tar.gz", "20190102", "000001")
    price, volume = aggregate_half_hour(frame)
    folder = SAMPLE_ROOT / "LX_STK_BASIC_DAILY" / "000001.XSHE"
    di = np.fromfile(folder / "di.dat", dtype="<i4")
    factor = np.fromfile(folder / "accumAdjFactorA.dat", dtype="<f4")
    close_a = np.fromfile(folder / "closeA.dat", dtype="<f4")
    open_a = np.fromfile(folder / "openA.dat", dtype="<f4")
    high_a = np.fromfile(folder / "highA.dat", dtype="<f4")
    low_a = np.fromfile(folder / "lowA.dat", dtype="<f4")
    vol_n = np.fromfile(folder / "volumeN.dat", dtype="<f4")
    turn = np.fromfile(folder / "turn.dat", dtype="<f4") / np.float32(10000)

    i = int(np.where(di == 20190102)[0][0])
    assert float(volume.sum()) == pytest.approx(float(vol_n[i]), rel=1e-6)
    adjusted = apply_half_hour_adjust(price, volume, float(factor[i]), float(turn[i]), float(vol_n[i]))
    assert adjusted[0, 1] == pytest.approx(float(open_a[i]), rel=1e-4)
    assert float(np.max(adjusted[:, 0])) == pytest.approx(float(high_a[i]), rel=1e-4)
    assert float(np.min(adjusted[:, 2])) == pytest.approx(float(low_a[i]), rel=1e-4)
    assert adjusted[7, 3] == pytest.approx(float(close_a[i]), rel=1e-4)
    assert float(np.sum(adjusted[:, 5])) == pytest.approx(float(turn[i]), rel=1e-5)
    zero_day = apply_half_hour_adjust(price, volume, float(factor[i]), float(turn[i]), 0.0)
    assert np.isfinite(zero_day[np.isfinite(price[:, 3]), 5]).all()
    assert np.all(zero_day[np.isfinite(price[:, 3]), 5] == 0.0)

    # 熔断日零成交半小时 bar 的 vwap 沿用该根收盘价，不产生 NaN
    cb_frame = read_minute_frame(SAMPLE_ROOT / "LX_STK_BASIC_1MIN_2016.tar.gz", "20160104", "600846")
    cb_price, cb_vol = aggregate_half_hour(cb_frame)
    assert cb_vol[6] == 0.0 and cb_vol[7] == 0.0
    assert np.isfinite(cb_price[6, 4]) and cb_price[6, 4] == pytest.approx(cb_price[6, 3])
    assert np.isfinite(cb_price[7, 4]) and cb_price[7, 4] == pytest.approx(cb_price[7, 3])


def test_offline_panel_halts_bins_resume_and_errors(tmp_path: Path) -> None:
    root = tmp_path / "offline"
    dates = [20240102, 20240103, 20240104, 20240105]
    _write_vec(root / "LX_GEN_TIME_TRADEDAY" / "tradeDay.dat", dates + [20240108], "<i4")
    # 000001 在第 2 天 (20240103) 停牌，检验停牌日不会把 0 价格写入 daily.npy 或 bar30m.npy
    _write_offline_stock(
        root / "LX_STK_BASIC_DAILY" / "000001.XSHE",
        dates,
        [10.0, 10.0, 12.0, 13.0],
        [10000.0, 200.0, 300.0, 100.0],
        trade_status=[1.0, 0.0, 1.0, 1.0],
    )
    _write_offline_stock(
        root / "LX_STK_BASIC_DAILY" / "600000.XSHG",
        dates[1:],
        [20.0, 21.0, 22.0],
        [100.0, 100.0, 100.0],
    )
    _write_offline_stock(
        root / "LX_STK_BASIC_DAILY" / "830000.BJ",
        dates,
        [5.0, 5.0, 5.0, 5.0],
        [100.0, 100.0, 100.0, 100.0],
    )
    pool_path = root / "LX_STK_POOL_BASIC" / "advanceWholeMarketNew.parquet"
    _write_pool(
        pool_path,
        dates,
        {"000001.XSHE": [1, 0, 1, 1], "600000.XSHG": [0, 1, 1, 1]},
    )

    # 缺少 1 分钟年包时应直接抛异常
    with pytest.raises(FileNotFoundError):
        build_panel(
            offline_root=root,
            begin_date="20240102",
            end_date="20240108",
            dataset_dir=tmp_path / "panel_no_ms",
            label_start=0,
            label_end=1,
            neutralize_label=False,
            min_stocks_per_day=1,
        )

    # 写入 2024 年 1 分钟包：包含 1130 边界分钟和停牌日的零成交文件
    bar_ok = pd.DataFrame(
        {
            "time": [930, 1000, 1130, 1500],
            "open": [10.0, 10.2, 11.0, 12.0],
            "high": [11.0, 11.2, 11.5, 12.5],
            "low": [9.0, 9.5, 10.5, 11.5],
            "close": [10.5, 10.8, 11.2, 12.0],
            "amount": [100.0, 100.0, 112.0, 200.0],
            "volume": [10, 10, 10, 20],
            "vwap": [10.0, 10.0, 11.2, 10.0],
        }
    )
    bar_halt = pd.DataFrame(
        {
            "time": [930, 1500],
            "open": [5.0, 5.0],
            "high": [5.0, 5.0],
            "low": [5.0, 5.0],
            "close": [5.0, 5.0],
            "amount": [0.0, 0.0],
            "volume": [0, 0],
            "vwap": [5.0, 5.0],
        }
    )
    _write_minute_year_archive(
        root,
        "2024",
        [
            ("20240102", "000001", bar_ok),
            ("20240103", "000001", bar_halt),
        ],
    )

    panel = tmp_path / "panel"
    meta = build_panel(
        offline_root=root,
        begin_date="20240102",
        end_date="20240108",
        dataset_dir=panel,
        label_start=0,
        label_end=1,
        neutralize_label=False,
        min_stocks_per_day=1,
    )
    assert meta["dates"] == ["20240102", "20240103", "20240104", "20240105"]
    assert meta["stocks"] == ["000001.XSHE", "600000.XSHG"]

    daily = np.load(panel / "daily.npy")
    # 20240102 000001 开市，close=10.0，turnover=1.0
    assert daily[0, 0, 3] == pytest.approx(10.0)
    assert daily[0, 0, 5] == pytest.approx(1.0)
    # 20240103 000001 停牌：所有 6 个 K 线特征均为 NaN，而非 0.0
    assert np.all(np.isnan(daily[1, 0, :]))
    # 20240102 600000 尚未上市：NaN；20240103 上市：20.0
    assert np.all(np.isnan(daily[0, 1, :]))
    assert daily[1, 1, 3] == pytest.approx(20.0)

    bars = np.load(panel / "bar30m.npy")
    # bin 0 包含 930 和 1000 两根：high=11.2, open=10.0, low=9.0, close=10.8, vwap=200/20=10.0，乘因子 2
    assert list(bars[0, 0, 0, :5]) == pytest.approx([22.4, 20.0, 18.0, 21.6, 20.0])
    assert bars[0, 0, 0, 5] == pytest.approx(1.0 * 20 / 1000)
    # bin 3 包含 1130（旧实现曾漏掉 1130）
    assert bars[0, 3, 0, 3] == pytest.approx(22.4)
    # bin 7 包含 1500
    assert bars[0, 7, 0, 3] == pytest.approx(24.0)
    # 停牌日 (20240103) 的 000001 不写入半小时线
    assert np.all(np.isnan(bars[1, :, 0, :]))

    ms_valid = np.load(panel / "ms_valid.npy")
    assert ms_valid.tolist() == [True, False, False, False]

    # 断点重跑锁定日期，且配置不一致时抛异常
    again = build_panel(
        offline_root=root,
        begin_date="20240102",
        end_date="20240115",
        dataset_dir=panel,
        label_start=0,
        label_end=1,
        neutralize_label=False,
        min_stocks_per_day=1,
    )
    assert again["n_dates"] == 4
    # 已有完整分钟数据时再传 skip_minutes=True 不能把 ms_valid.npy 盖成全 False
    again_skip = build_panel(
        offline_root=root,
        begin_date="20240102",
        end_date="20240108",
        dataset_dir=panel,
        label_start=0,
        label_end=1,
        neutralize_label=False,
        min_stocks_per_day=1,
        skip_minutes=True,
    )
    assert again_skip["ms_valid_days"] == 1
    assert np.load(panel / "ms_valid.npy").tolist() == [True, False, False, False]

    # 修改 begin_date 或 offline_root 时断点重跑必须报错
    with pytest.raises(ValueError, match="begin_date"):
        build_panel(
            offline_root=root,
            begin_date="20240103",
            end_date="20240108",
            dataset_dir=panel,
            label_start=0,
            label_end=1,
            neutralize_label=False,
            min_stocks_per_day=1,
        )
    other_root = tmp_path / "other_offline"
    other_root.mkdir()
    with pytest.raises(ValueError, match="offline_root"):
        build_panel(
            offline_root=other_root,
            begin_date="20240102",
            end_date="20240108",
            dataset_dir=panel,
            label_start=0,
            label_end=1,
            neutralize_label=False,
            min_stocks_per_day=1,
        )

    rebuilt = build_panel(
        offline_root=root,
        begin_date="20240102",
        end_date="20240108",
        dataset_dir=panel,
        label_start=1,
        label_end=2,
        neutralize_label=False,
        min_stocks_per_day=1,
    )
    assert rebuilt["n_dates"] == 4
    with open(panel / "D1" / "meta.json", "r", encoding="utf-8") as f:
        assert json.load(f)["label_spec"]["label_start"] == 1

    # 空 offline_root 抛异常
    with pytest.raises(ValueError):
        build_panel(
            offline_root="",
            begin_date="20240102",
            end_date="20240105",
            dataset_dir=tmp_path / "bad",
        )


def test_end_to_end_train_week_day_ms_and_ms_valid_gating(tmp_path: Path) -> None:
    """构造两年合成离线库（仅第二年有 1 分钟年包），验证 week/day/ms 全部跑通且 ms 不读全零年份。"""
    rng = np.random.default_rng(123)
    root = tmp_path / "offline_e2e"
    # 2023 年 20 天（无 1 分钟包）+ 2024 年 40 天（有 1 分钟包）= 60 个交易日
    dates_2023 = [20230100 + d for d in range(1, 21)]
    dates_2024 = [20240100 + d for d in range(1, 31)] + [20240200 + d for d in range(1, 11)]
    all_dates = dates_2023 + dates_2024
    n_days = len(all_dates)
    n_stocks = 12
    sec_ids = [f"{600000 + i:06d}.XSHG" for i in range(n_stocks)]

    _write_vec(root / "LX_GEN_TIME_TRADEDAY" / "tradeDay.dat", all_dates, "<i4")

    pool_vals: dict[str, list] = {}
    ind_vals: dict[str, list] = {}
    minute_entries: list[tuple[str, str, pd.DataFrame]] = []

    bar_times = [930, 1015, 1045, 1130, 1315, 1345, 1415, 1500]
    for j, code in enumerate(sec_ids):
        rets = rng.normal(0.001, 0.02, size=n_days)
        closes = 20.0 * np.cumprod(1.0 + rets)
        ts = [1.0] * n_days
        # 第 0 只股票在某个交易日停牌，验证 week/day 正常处理
        if j == 0:
            ts[12] = 0.0
            closes[12] = closes[11]
        turns = rng.uniform(50.0, 300.0, size=n_days).tolist()
        _write_offline_stock(
            root / "LX_STK_BASIC_DAILY" / code,
            all_dates,
            closes.tolist(),
            turns,
            trade_status=ts,
            adj_factor=1.0,
        )
        pool_vals[code] = [int(t) for t in ts]
        ind_vals[code] = [1032121 if j < n_stocks // 2 else 1032101] * n_days

        ticker = code.split(".")[0]
        for day_int, c in zip(dates_2024, closes[len(dates_2023) :]):
            c_f = float(c)
            frame = pd.DataFrame(
                {
                    "time": bar_times,
                    "open": [c_f * 0.99] * 8,
                    "high": [c_f * 1.01] * 8,
                    "low": [c_f * 0.98] * 8,
                    "close": [c_f] * 8,
                    "amount": [c_f * 125.0] * 8,
                    "volume": [125] * 8,
                    "vwap": [c_f] * 8,
                }
            )
            minute_entries.append((f"{day_int:08d}", ticker, frame))

    _write_pool(root / "LX_STK_POOL_BASIC" / "advanceWholeMarketNew.parquet", all_dates, pool_vals)
    _write_industry(root, all_dates, ind_vals)
    minute_entries.sort(key=lambda item: (item[0], item[1]))
    _write_minute_year_archive(root, "2024", minute_entries)

    panel_dir = tmp_path / "panel_e2e"
    meta = build_panel(
        offline_root=root,
        begin_date=str(all_dates[0]),
        end_date=str(all_dates[-1]),
        dataset_dir=panel_dir,
        label_start=1,
        label_end=3,
        neutralize_label=True,
        min_stocks_per_day=8,
    )
    assert meta["ms_valid_days"] == len(dates_2024)

    # 训练不读建行情进度。删掉 state.json 后，缓存和训练仍使用已经落盘的行情。
    (panel_dir / "state.json").unlink()
    assert not (panel_dir / "state.json").exists()

    # frozen_2016 on data with no windows before frozen_end raises actionable error
    with pytest.raises(ValueError, match="frozen_end"):
        DayFeatureEngine(
            panel_dir=panel_dir,
            dataset_version="1",
            freq="day",
            seq_len=5,
            x_preprocess="frozen_2016",
            frozen_end="20160101",
            T=5,
        )
    # Setting frozen_end within available dates succeeds and creates frozen_stats.npz
    frozen_engine = DayFeatureEngine(
        panel_dir=panel_dir,
        dataset_version="1",
        freq="day",
        seq_len=5,
        x_preprocess="frozen_2016",
        frozen_end="20240101",
        T=5,
    )
    assert frozen_engine.frozen_stats is not None
    assert (panel_dir / "cmm" / "D1" / "P1" / "frozen_stats.npz").is_file()

    # 验证 freq="ms" 自动跳过没有 1 分钟数据的 2023 年以及 2024 前 days_needed-1 天
    ms_engine = DayFeatureEngine(
        panel_dir=panel_dir,
        dataset_version="1",
        freq="ms",
        seq_len=16,
        T=5,
    )
    # L=16 -> days_needed=2，2024 从索引 20 开始，最早有效日为 21
    assert ms_engine.compute_day(len(dates_2023)) is None
    first_ms = ms_engine.compute_day(len(dates_2023) + 1)
    assert first_ms is not None
    assert first_ms["x"].shape[1] == 16

    # 三个频率 week / day / ms 全部端到端跑通单 seed 训练与评估，校验目录名与 config.json
    for freq, L in (("day", 5), ("week", 4), ("ms", 16)):
        samples = _write_samples(panel_dir, freq, L, week_bar_days=2, T=5, dataset_version="1", label_end=3)
        dates = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))["dates"]
        eligible = sample_day_indices(dates, samples, min_stocks=8, require_y=True)
        ds = CMMSampleDataset(
            dataset_dir=panel_dir,
            sample_folder=samples,
            day_indices=eligible,
            T=5,
            L=L,
            require_y=True,
            min_stocks=2,
        )
        sample = ds[0]
        assert sample.x.shape == (len(sample.stock), L, 6)
        assert sample.r.shape == (len(sample.stock), 5)
        assert torch.isfinite(sample.x).all()
        assert torch.isfinite(sample.r).all()
        assert torch.isfinite(sample.y).all()

        m_cfg = ModelConfig(input_dim=6, T=5, hidden_size=8)
        t_cfg = TrainConfig(
            dataset_dir=str(panel_dir),
            freq=freq,  # type: ignore[arg-type]
            dataset_version="1",
            output_dir=str(tmp_path / "outputs"),
            T=5,
            L=L,
            week_bar_days=2,
            min_stocks_per_day=8,
            purge_days=3,
            epochs=2,
            batch_days=3,
            seed=42,
            device="cpu",
        )
        res = train_and_evaluate(
            m_cfg,
            t_cfg,
            verbose=False,
            day_splits=_short_day_splits(panel_dir, samples, 8),
        )
        run_dir = Path(str(res["run_dir"]))
        version = "1"
        assert re.fullmatch(rf"cmm-d{version}-t1_s42_\d{{8}}_\d{{6}}(_\d{{2}})?", run_dir.name)
        assert run_dir.parent.name == "outputs"
        assert Path(str(res["checkpoint"])).name == "best.pt"
        assert Path(str(res["checkpoint"])).is_file()
        assert (run_dir / "predict_pred.parquet").is_file()
        with open(run_dir / "config.json", "r", encoding="utf-8") as f:
            saved_cfg = json.load(f)
        assert "gate_mode" not in saved_cfg["model"]
        assert "weight_act" not in saved_cfg["model"]
        assert saved_cfg["model"]["use_abs_return"] is False
        assert saved_cfg["model_arch"] == "CMM1"
        assert saved_cfg["train"]["loss_type"] == "neg_ic"
        assert saved_cfg["train"]["mse_standardize_alpha"] is False
        assert saved_cfg["split"]["mode"] == "custom"
        assert saved_cfg["run_dir"] == str(run_dir)
        assert saved_cfg["train"]["run_name"] is None
        ckpt = torch.load(Path(str(res["checkpoint"])), map_location="cpu", weights_only=False)
        assert "gate_mode" not in ckpt["model_cfg"]
        assert ckpt["model_cfg"]["use_abs_return"] is False
        assert "preprocess" in ckpt
        factors = pd.read_parquet(str(res["factors_file"]))
        assert list(factors.columns) == ["tradeDate", "secID", "alpha", "y_label"]
        assert "top_excess_mean" not in res["test"]  # type: ignore[operator]

        model, payload = loadModel(Path(str(res["checkpoint"])), m_cfg, device="cpu")
        pred_days = sample_day_indices(dates, samples, min_stocks=8, require_y=False)[-3:]
        rebuilt = predictModel(model, panel_dir, pred_days, t_cfg, device="cpu", payload=payload)
        cutoff = predictModel(
            model,
            panel_dir,
            [pred_days[0]],
            t_cfg,
            device="cpu",
            asof_by_day={pred_days[0]: pred_days[0]},
            payload=payload,
        )
        full = predictModel(
            model,
            panel_dir,
            [pred_days[0]],
            t_cfg,
            device="cpu",
            asof_by_day={pred_days[0]: pred_days[-1]},
            payload=payload,
        )
        pd.testing.assert_frame_equal(cutoff, full, rtol=1e-5, atol=1e-6)
        daily_path = panel_dir / "daily.npy"
        daily_backup = np.load(daily_path)
        tampered = daily_backup.copy()
        tampered[pred_days[0] + 1 :] = tampered[pred_days[0] + 1 :] + 10.0
        np.save(daily_path, tampered)
        try:
            hidden_future = predictModel(
                model,
                panel_dir,
                [pred_days[0]],
                t_cfg,
                device="cpu",
                asof_by_day={pred_days[0]: pred_days[0]},
                payload=payload,
            )
            pd.testing.assert_frame_equal(cutoff, hidden_future, rtol=1e-5, atol=1e-6)
        finally:
            np.save(daily_path, daily_backup)
        with pytest.raises(ValueError, match="晚于行情截止日"):
            predictModel(
                model,
                panel_dir,
                [pred_days[0]],
                t_cfg,
                device="cpu",
                asof_by_day={pred_days[0]: pred_days[0] - 1},
                payload=payload,
            )
        assert rebuilt.index.name == "date"

    # 训练读取每日样本。十 seed 集成共用同一份样本目录
    day_samples = _write_samples(panel_dir, "day", 5, week_bar_days=2, T=5, dataset_version="1", label_end=3)
    mtime_before = next(day_samples.glob("*.parquet")).stat().st_mtime_ns

    m_cfg_ens = ModelConfig(input_dim=6, T=5, hidden_size=8)
    t_cfg_ens = TrainConfig(
        dataset_dir=str(panel_dir),
        freq="day",
        dataset_version="1",
        output_dir=str(tmp_path / "outputs_ens"),
        T=5,
        L=5,
        week_bar_days=2,
        min_stocks_per_day=8,
        purge_days=3,
        epochs=2,
        batch_days=3,
        seeds=DEFAULT_SEEDS,
        device="cpu",
    )
    ens_res = train_ensemble(
        m_cfg_ens,
        t_cfg_ens,
        verbose=False,
        day_splits=_short_day_splits(panel_dir, day_samples, 8),
    )
    assert next(day_samples.glob("*.parquet")).stat().st_mtime_ns == mtime_before

    ens_dir = Path(str(ens_res["run_dir"]))
    assert re.fullmatch(r"cmm-d1-t1_ens_\d{8}_\d{6}(_\d{2})?", ens_dir.name)
    assert ens_dir.parent.name == "outputs_ens"
    assert not list(ens_dir.glob("*.pt"))  # 禁止平均参数
    with open(ens_dir / "config.json", "r", encoding="utf-8") as f:
        ens_cfg = json.load(f)
    assert "gate_mode" not in ens_cfg["model"]
    assert ens_cfg["run_dir"] == str(ens_dir)
    assert ens_cfg["train"]["run_name"] is None
    assert ens_cfg["split"]["mode"] == "custom"
    assert ens_res["split"]["mode"] == "custom"  # type: ignore[index]

    # 十个 seed 的目录、checkpoint、test_factors.parquet 必须全部保留且共用同一缓存
    seed_runs = ens_res["seed_runs"]
    assert isinstance(seed_runs, list) and len(seed_runs) == 10
    assert [r["seed"] for r in seed_runs] == list(DEFAULT_SEEDS)

    seed_dfs = []
    for r in seed_runs:
        sdir = Path(str(r["run_dir"]))
        assert sdir.is_dir()
        assert re.fullmatch(rf"cmm-d1-t1_s{r['seed']}_\d{{8}}_\d{{6}}(_\d{{2}})?", sdir.name)
        assert (sdir / "best.pt").is_file()
        assert (sdir / "test_factors.parquet").is_file()
        with open(sdir / "config.json", "r", encoding="utf-8") as f:
            scfg = json.load(f)
        assert scfg["run_dir"] == str(sdir)
        assert scfg["train"]["run_name"] is None
        seed_dfs.append(pd.read_parquet(sdir / "test_factors.parquet"))

    # 校验 _ens/test_factors.parquet 严格等于十个 seed 按 tradeDate + secID 等权平均
    ens_df = pd.read_parquet(ens_dir / "test_factors.parquet")
    if "tradeDate" not in ens_df.columns:
        ens_df = ens_df.reset_index().melt(id_vars=ens_df.index.name or "index", var_name="secID", value_name="alpha")
        date_col = "date" if "date" in ens_df.columns else ens_df.columns[0]
        ens_df = ens_df.rename(columns={date_col: "tradeDate"})
        ens_df["tradeDate"] = ens_df["tradeDate"].astype(str)
    merged = (
        pd.concat(seed_dfs, ignore_index=True)
        .groupby(["tradeDate", "secID"], as_index=False)["alpha"]
        .mean()
        .sort_values(["tradeDate", "secID"])
        .reset_index(drop=True)
    )
    ens_sorted = ens_df.sort_values(["tradeDate", "secID"]).reset_index(drop=True)
    assert ens_sorted["tradeDate"].equals(merged["tradeDate"])
    assert ens_sorted["secID"].equals(merged["secID"])
    assert np.allclose(ens_sorted["alpha"].to_numpy(), merged["alpha"].to_numpy(), atol=1e-6)

    # 额外真跑一次 spawn 多进程分支（在无 CUDA 机器上将任务 device 设为 cpu 但保留 gpu_id=i%2，验证两批并发调度与共享缓存）
    import training.train as cmm_train

    fake_tasks = [
        cmm_train.SeedTask(index=i, seed=s, device="cpu", gpu_id=i % 2, batch=i // 2)
        for i, s in enumerate((3407, 0, 42))
    ]
    orig_plan = cmm_train.plan_seed_schedule
    try:
        cmm_train.plan_seed_schedule = lambda **_: fake_tasks  # type: ignore[assignment]
        t_cfg_mp = TrainConfig(
            dataset_dir=str(panel_dir),
            freq="day",
            dataset_version="1",
            output_dir=str(tmp_path / "outputs_mp"),
            T=5,
            L=5,
            week_bar_days=2,
            min_stocks_per_day=8,
            purge_days=3,
            epochs=1,
            batch_days=3,
            seeds=(3407, 0, 42),
            jobs_per_gpu=1,
            device="cpu",
        )
        mp_res = train_ensemble(
            m_cfg_ens,
            t_cfg_mp,
            verbose=False,
            day_splits=_short_day_splits(panel_dir, day_samples, 8),
        )
    finally:
        cmm_train.plan_seed_schedule = orig_plan

    assert next(day_samples.glob("*.parquet")).stat().st_mtime_ns == mtime_before
    assert len(mp_res["seed_runs"]) == 3  # type: ignore[arg-type]
    assert Path(str(mp_res["factors_file"])).is_file()

    # 额外验证显式 day_splits + lr_schedule="none" 在 train_ensemble 中完整透传并写入 config.json
    dates = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))["dates"]
    elig = sample_day_indices(dates, day_samples, min_stocks=8, require_y=True)
    explicit_splits = (elig[:4], elig[5:7], elig[8:])
    t_cfg_exp = TrainConfig(
        dataset_dir=str(panel_dir),
        freq="day",
        dataset_version="1",
        output_dir=str(tmp_path / "outputs_explicit"),
        T=5,
        L=5,
        week_bar_days=2,
        min_stocks_per_day=8,
        epochs=2,
        batch_days=2,
        lr_schedule="none",
        seeds=(3407, 0),
        device="cpu",
    )
    exp_res = train_ensemble(
        m_cfg_ens,
        t_cfg_exp,
        verbose=False,
        day_splits=explicit_splits,
    )
    exp_dir = Path(str(exp_res["run_dir"]))
    with open(exp_dir / "config.json", "r", encoding="utf-8") as f:
        exp_cfg = json.load(f)
    assert exp_cfg["split"]["mode"] == "custom"
    assert exp_cfg["split"]["train"]["n_days"] == len(explicit_splits[0])
    assert exp_cfg["train"]["lr_schedule"] == "none"


def test_window_nan_filtering_syncs_x_r_y_in_dataset(tmp_path: Path) -> None:
    """校验聚合后、归一化前的缺失处理同步过滤 x/r/y，且 r/y 按缓存股票行号从面板切出。"""
    rng = np.random.default_rng(7)
    root = tmp_path / "offline_nan"
    n_days = 14
    dates = [20240100 + d for d in range(1, n_days + 1)]
    n_stocks = 8
    sec_ids = [f"{600100 + i:06d}.XSHG" for i in range(n_stocks)]
    _write_vec(root / "LX_GEN_TIME_TRADEDAY" / "tradeDay.dat", dates, "<i4")

    # 关注目标日 t=8 (窗口 L=6 覆盖索引 3..8):
    # - stock 0: 最老一根 (idx=3) 停牌 -> 无论 tol 多大都必须丢弃
    # - stock 1: idx=4,5 连续停牌 2 天 -> tol=2 保留, tol=1 丢弃
    # - stock 2: idx=4,5,6 连续停牌 3 天 -> tol=2 丢弃, tol=3 保留
    # - stock 3..7: 全部正常开市
    pool_vals: dict[str, list] = {}
    minute_entries: list[tuple[str, str, pd.DataFrame]] = []
    bar_times = [930, 1015, 1045, 1130, 1315, 1345, 1415, 1500]

    for j, code in enumerate(sec_ids):
        closes = (15.0 + j + np.cumsum(rng.normal(0.05, 0.2, size=n_days))).tolist()
        ts = [1.0] * n_days
        if j == 0:
            ts[3] = 0.0
        elif j == 1:
            ts[4] = ts[5] = 0.0
        elif j == 2:
            ts[4] = ts[5] = ts[6] = 0.0
        turns = rng.uniform(80.0, 200.0, size=n_days).tolist()
        _write_offline_stock(root / "LX_STK_BASIC_DAILY" / code, dates, closes, turns, trade_status=ts, adj_factor=1.0)
        pool_vals[code] = [int(v) for v in ts]
        ticker = code.split(".")[0]
        frame = pd.DataFrame(
            {
                "time": bar_times,
                "open": [15.0] * 8,
                "high": [16.0] * 8,
                "low": [14.0] * 8,
                "close": [15.5] * 8,
                "amount": [1550.0] * 8,
                "volume": [100] * 8,
                "vwap": [15.5] * 8,
            }
        )
        minute_entries.append((f"{dates[0]:08d}", ticker, frame))

    _write_pool(root / "LX_STK_POOL_BASIC" / "advanceWholeMarketNew.parquet", dates, pool_vals)
    _write_minute_year_archive(root, "2024", minute_entries)

    panel_dir = tmp_path / "panel_nan"
    build_panel(
        offline_root=root,
        begin_date=str(dates[0]),
        end_date=str(dates[-1]),
        dataset_dir=panel_dir,
        label_start=1,
        label_end=2,
        neutralize_label=False,
        min_stocks_per_day=3,
    )
    r_cs = np.load(panel_dir / "D1" / "r_cs.npy")
    y_label = np.load(panel_dir / "D1" / "y_label.npy")

    def _sample_at_t8(tol: int):
        engine = DayFeatureEngine(
            panel_dir=panel_dir,
            dataset_version="1",
            freq="day",
            seq_len=6,
            feature_nan_tolerance=tol,
            T=4,
        )
        computed = engine.compute_day(8, asof=8)
        assert computed is not None
        return computed

    s_tol1 = _sample_at_t8(1)
    assert sec_ids[0] not in s_tol1["stock_id"]
    assert sec_ids[1] not in s_tol1["stock_id"]
    assert sec_ids[2] not in s_tol1["stock_id"]
    assert list(s_tol1["stock_id"]) == sec_ids[3:]

    s_tol2 = _sample_at_t8(2)
    assert sec_ids[0] not in s_tol2["stock_id"]
    assert sec_ids[1] in s_tol2["stock_id"]
    assert sec_ids[2] not in s_tol2["stock_id"]
    assert list(s_tol2["stock_id"]) == [sec_ids[1]] + sec_ids[3:]

    s_tol3 = _sample_at_t8(3)
    assert sec_ids[0] not in s_tol3["stock_id"]  # 最老一根缺失即使 tol=3 也严禁回填
    assert sec_ids[1] in s_tol3["stock_id"]
    assert sec_ids[2] in s_tol3["stock_id"]
    assert list(s_tol3["stock_id"]) == sec_ids[1:]

    # 校验 x、r、y 行数一致且 r、y 严格按股票列从 r_cs.npy / y_label.npy 切出
    kept_cols = [1, 3, 4, 5, 6, 7]
    assert s_tol2["x"].shape == (len(kept_cols), 6, 6)
    assert np.isfinite(s_tol2["x"]).all()
    assert np.allclose(s_tol2["r"], r_cs[5:9, kept_cols].T, atol=1e-6)
    assert np.allclose(s_tol2["y"], y_label[8, kept_cols], atol=1e-6)

    # 校验 skip_minutes=True 仍写出全 False 的 ms_valid.npy，且训练 ms 时给出明确报错
    panel_noms = tmp_path / "panel_skip_minutes"
    meta_noms = build_panel(
        offline_root=root,
        begin_date=str(dates[0]),
        end_date=str(dates[-1]),
        dataset_dir=panel_noms,
        label_start=1,
        label_end=2,
        neutralize_label=False,
        min_stocks_per_day=3,
        skip_minutes=True,
    )
    assert meta_noms["ms_valid_days"] == 0
    ms_valid_arr = np.load(panel_noms / "ms_valid.npy")
    assert ms_valid_arr.dtype == bool and not ms_valid_arr.any()
    with pytest.raises(FileNotFoundError, match="半小时"):
        DayFeatureEngine(
            panel_dir=panel_noms,
            dataset_version="1",
            freq="ms",
            seq_len=8,
            T=4,
        )

    # 校验单只股票归一化后产生非有限值（如异常负换手）时仅丢弃该股票，不让整天样本报错
    panel_bad_row = tmp_path / "panel_bad_norm"
    shutil.copytree(panel_dir, panel_bad_row)
    daily_bad = np.load(panel_bad_row / "daily.npy")
    daily_bad[8, 7, 5] = -5.0  # stock 7 on day 8 has negative turnover -> NaN after normalize
    np.save(panel_bad_row / "daily.npy", daily_bad)
    bad_engine = DayFeatureEngine(
        panel_dir=panel_bad_row,
        dataset_version="1",
        freq="day",
        seq_len=6,
        feature_nan_tolerance=2,
        T=4,
    )
    s_bad = bad_engine.compute_day(8, asof=8)
    assert s_bad is not None
    assert sec_ids[7] not in s_bad["stock_id"]
    assert list(s_bad["stock_id"]) == [sec_ids[1], sec_ids[3], sec_ids[4], sec_ids[5], sec_ids[6]]
    assert np.isfinite(s_bad["x"]).all()

    # 面板日期签名变化后必须重算标签，不能沿用旧文件
    label_meta = json.loads((panel_dir / "D1" / "meta.json").read_text(encoding="utf-8"))
    assert label_meta["panel"]["n_dates"] == n_days
    stale = dict(label_meta)
    stale["panel"] = {**label_meta["panel"], "last_date": "20240101"}
    (panel_dir / "D1" / "meta.json").write_text(json.dumps(stale), encoding="utf-8")
    y_before = np.load(panel_dir / "D1" / "y_label.npy")
    cfg = DatasetConfig(
        dataset_version="1",
        dataset_dir=str(panel_dir),
        offline_root=str(root),
        label_start=1,
        label_end=2,
        neutralize_label=False,
        min_stocks_per_day=3,
    )
    write_dataset_labels(panel_dir, cfg)
    y_after = np.load(panel_dir / "D1" / "y_label.npy")
    refreshed = json.loads((panel_dir / "D1" / "meta.json").read_text(encoding="utf-8"))
    assert refreshed["panel"]["last_date"] == str(dates[-1])
    assert y_after.shape == y_before.shape

    # 校验若验证集 RankIC 全程非有限（NaN），train_and_evaluate 抛出清晰 RuntimeError 而非 FileNotFoundError
    import training.train as cmm_train
    from training.metrics import EvaluationSummary

    nan_summary = EvaluationSummary(
        n_days=1,
        mean_ic=float("nan"),
        icir=float("nan"),
        ic_win_rate=float("nan"),
        mean_rank_ic=float("nan"),
        rank_icir=float("nan"),
        rank_ic_win_rate=float("nan"),
    )
    orig_eval = cmm_train.evaluate_dataset
    try:
        cmm_train.evaluate_dataset = lambda *a, **kw: (nan_summary, pd.DataFrame())  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="未产生有限的验证集 RankIC"):
            _write_samples(panel_dir, "day", 4, week_bar_days=2, T=4, dataset_version="1", label_end=2)
            nan_samples = sample_dir(panel_dir, "1")
            train_and_evaluate(
                ModelConfig(T=4, hidden_size=8),
                TrainConfig(
                    dataset_dir=str(panel_dir),
                    freq="day",
                    dataset_version="1",
                    output_dir=str(tmp_path / "outputs_nan"),
                    T=4,
                    L=4,
                    min_stocks_per_day=3,
                    purge_days=0,
                    epochs=2,
                    patience=2,
                    device="cpu",
                ),
                verbose=False,
                day_splits=_short_day_splits(panel_dir, nan_samples, 3),
            )
    finally:
        cmm_train.evaluate_dataset = orig_eval
