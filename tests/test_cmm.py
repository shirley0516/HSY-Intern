from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from config import (
    DEFAULT_FEATURE_NAN_TOLERANCE,
    DEFAULT_SEEDS,
    FREQ_DATASET_VERSION,
    DatasetConfig,
    ModelConfig,
    TrainConfig,
    cmm_artifact_dirs,
    experiment_model_tag,
    frequency_cache_dir,
    load_model_experiment_config,
    period_name,
    version_dir_name,
)
from models import CMMModel
from training.dataset import split_rolling_period
from training.loss import mse_loss, neg_ic_loss
from training.metrics import cross_sectional_ic, cross_sectional_rank_ic, evaluate_predictions
from dataset.preprocess import (
    apply_frozen_mad,
    fill_and_filter_kline_window,
    frozen_mad_stats,
    make_time_decay,
    normalize_kline_window,
    neutralize_label,
    preprocess_cross_section_matrix,
)
from training.train import average_seed_factors, factors_to_wide, plan_seed_schedule, split_rolling_year


def test_model_shapes_and_softmax_l1_bound() -> None:
    N, L, T, F = 40, 20, 20, 6
    model = CMMModel(ModelConfig(input_dim=F, T=T, hidden_size=16))
    x = torch.randn(N, L, F)
    r = torch.randn(N, T)
    lam = torch.from_numpy(make_time_decay(T, half_life=10.0))

    out = model(x, r, lam)
    assert out.alpha.shape == (N,)
    assert out.w.shape == (N, T)
    assert out.gate.shape == (N, T)
    assert out.s_mom.shape == (N, 1)
    assert out.s_rev.shape == (N, 1)
    assert torch.all(out.gate > 0.0) and torch.all(out.gate < 1.0)
    assert torch.all(out.w_mom > 0.0) and torch.all(out.w_rev > 0.0)
    assert torch.allclose(out.w_mom.sum(dim=-1), torch.ones(N), atol=1e-5)
    assert torch.allclose(out.w_rev.sum(dim=-1), torch.ones(N), atol=1e-5)
    assert torch.all(torch.abs(out.w) <= 1.0 + 1e-5)
    # Time-softmax on both heads: sum_t |w(t)| cannot exceed 2, so a flat
    # 0.21–0.34 profile over 20 days (sum near 4.8) is not representable.
    assert torch.all(torch.abs(out.w).sum(dim=-1) <= 2.0 + 1e-5)


def test_model_defaults() -> None:
    default_mcfg = ModelConfig()
    default_tcfg = TrainConfig()
    assert default_mcfg.use_abs_return is False
    assert default_tcfg.loss_type == "neg_ic"
    assert default_tcfg.mse_standardize_alpha is False
    assert default_tcfg.x_preprocess == "cross_section"
    assert default_tcfg.log_turnover is False
    assert default_tcfg.resolved_log_turnover() is False
    assert default_tcfg.batch_days == 1
    assert default_tcfg.grad_clip == pytest.approx(3.0)
    assert default_tcfg.grad_clip_mode == "value"
    assert default_tcfg.lr_schedule == "none"
    assert TrainConfig(x_preprocess="frozen_2016").resolved_log_turnover() is False
    assert TrainConfig(x_preprocess="frozen_2016", log_turnover=False).resolved_log_turnover() is False
    default_model = CMMModel(default_mcfg)
    out = default_model(
        torch.randn(8, 20, 6),
        torch.randn(8, 20),
        torch.from_numpy(make_time_decay(20, half_life=10.0)),
    )
    assert out.alpha.shape == (8,)


def test_model_degeneration_and_sparsity_properties() -> None:
    """Verify key theoretical properties stated in README.md."""
    N, L, T, F = 12, 20, 20, 6
    cfg = ModelConfig(input_dim=F, T=T, hidden_size=8)
    model = CMMModel(cfg)
    x = torch.randn(N, L, F)
    r = torch.randn(N, T)
    lam = torch.from_numpy(make_time_decay(T, half_life=10.0))

    with torch.no_grad():
        model.head.linear_mom.weight.zero_()
        model.head.linear_mom.bias.zero_()
        model.head.linear_rev.weight.zero_()
        model.head.linear_rev.bias.zero_()
        model.head.linear_gate.weight.zero_()
        model.head.linear_gate.bias.fill_(20.0)

    out_mom = model(x, r, lam)
    expected_decay = torch.softmax(lam, dim=-1).unsqueeze(0).expand(N, T)
    assert torch.allclose(out_mom.w, expected_decay, atol=1e-5)

    with torch.no_grad():
        model.head.linear_gate.bias.fill_(-20.0)
    out_rev = model(x, r, lam)
    assert torch.allclose(out_rev.w, -expected_decay, atol=1e-5)

    with torch.no_grad():
        model.head.linear_gate.bias.fill_(20.0)
        model.head.linear_mom.bias.fill_(5.0)
    out_sparse = model(x, r, lam)
    assert out_sparse.w_mom.max(dim=-1).values.mean() > expected_decay.max(dim=-1).values.mean()


def test_abs_return_weight_symmetry_and_volatility_focus() -> None:
    """With use_abs_return=True, weights depend on |r(t)| (even in r) and alpha is odd in r."""
    N, T, F = 8, 10, 6
    cfg = ModelConfig(input_dim=F, T=T, hidden_size=8, use_abs_return=True)
    model = CMMModel(cfg)
    model.eval()

    x = torch.randn(N, T, F)
    r = torch.randn(N, T)
    lam = torch.from_numpy(make_time_decay(T, half_life=10.0))

    out_pos = model(x, r, lam)
    out_neg = model(x, -r, lam)
    assert torch.allclose(out_pos.w, out_neg.w, atol=1e-6)
    assert torch.allclose(out_pos.alpha, -out_neg.alpha, atol=1e-6)

    # With s_mom > 0 and equal time decay, large |r(t)| gets higher weight regardless of sign
    with torch.no_grad():
        model.head.linear_mom.weight.zero_()
        model.head.linear_mom.bias.fill_(3.0)
    r_test = torch.tensor([[0.1, -3.0, 0.1, 3.0] + [0.1] * (T - 4)], dtype=torch.float32)
    zero_lam = torch.zeros(T, dtype=torch.float32)
    out_focus = model(x[:1], r_test, zero_lam)
    assert torch.isclose(out_focus.w_mom[0, 1], out_focus.w_mom[0, 3], atol=1e-6)
    assert out_focus.w_mom[0, 1] > out_focus.w_mom[0, 0]


def test_loss_raw_mse_default_and_standardized_equivalence() -> None:
    """Default MSE is raw (scale-sensitive); standardize_alpha=True matches 2 * (1 - IC)."""
    rng = torch.Generator().manual_seed(0)
    a0 = torch.randn(100, generator=rng) * 0.2 + 0.5
    # Non-zero mean and non-unit std simulates y after window NaN filtering
    y = torch.randn(100, generator=rng) * 1.3 - 0.4

    # Default mse_loss is raw MSE (standardize_alpha=False), sensitive to alpha scale
    raw_mse_default = mse_loss(a0, y)
    raw_mse_scaled = mse_loss(a0 * 2.0, y)
    assert torch.isclose(raw_mse_default, torch.mean((a0 - y) ** 2), atol=1e-6)
    assert not torch.isclose(raw_mse_default, raw_mse_scaled, atol=1e-3)

    a_ic = a0.clone().requires_grad_(True)
    loss_ic = neg_ic_loss(a_ic, y)
    loss_ic.backward()

    a_mse = a0.clone().requires_grad_(True)
    loss_mse = mse_loss(a_mse, y, standardize_alpha=True)
    loss_mse.backward()

    ic = -loss_ic.detach()
    assert torch.isclose(loss_mse.detach(), 2.0 * (1.0 - ic), atol=1e-5)
    assert torch.allclose(a_mse.grad, 2.0 * a_ic.grad, atol=1e-5)
    assert not torch.isclose(raw_mse_default, 2.0 * (1.0 - ic), atol=1e-2)


def test_frozen_mad_clips_with_preperiod_stats_and_nan_policy() -> None:
    values = np.array(
        [
            [0.0, 10.0],
            [1.0, 10.0],
            [2.0, 10.0],
            [3.0, 10.0],
            [100.0, 10.0],
        ],
        dtype=np.float64,
    )
    stats = frozen_mad_stats(values, n_mad=1.0)
    # Chunked sequence input must match monolithic array input identically
    stats_chunked = frozen_mad_stats([values[:2], values[2:]], n_mad=1.0)
    for k in ("median", "mad", "mean", "std"):
        assert np.allclose(stats[k], stats_chunked[k])

    # Median of column 0 is 2, MAD is 1, so ±1 MAD clips 100 down to 3.
    assert stats["median"][0] == pytest.approx(2.0)
    assert stats["mad"][0] == pytest.approx(1.0)

    # Default fill_value=None preserves NaNs so downstream checks catch corrupt inputs
    out_nan = apply_frozen_mad(np.array([[[np.nan, 10.0], [100.0, 10.0]]]), stats)
    assert out_nan.shape == (1, 2, 2)
    assert np.isnan(out_nan[0, 0, 0])
    clipped = np.clip(100.0, stats["median"][0] - stats["mad"][0], stats["median"][0] + stats["mad"][0])
    expect = (clipped - stats["mean"][0]) / stats["std"][0]
    assert out_nan[0, 1, 0] == pytest.approx(expect)

    # Explicit fill_value=0.0 fills NaNs when requested
    out_zero = apply_frozen_mad(np.array([[[np.nan, 10.0], [100.0, 10.0]]]), stats, fill_value=0.0)
    assert out_zero[0, 0, 0] == pytest.approx(0.0)
    assert out_zero[0, 1, 0] == pytest.approx(expect)

    raw = np.array([[[12.0, 11.0, 9.0, 8.0, 10.5, 0.2]]], dtype=np.float64)
    scaled = normalize_kline_window(raw, ref_close=np.array([10.0]))
    assert scaled[0, 0, :5].tolist() == pytest.approx([1.2, 1.1, 0.9, 0.8, 1.05])
    assert scaled[0, 0, 5] == pytest.approx(0.2)
    missing_ref = normalize_kline_window(raw, ref_close=np.array([np.nan]))
    assert not np.isfinite(missing_ref[0, 0, :5]).any()
    assert missing_ref[0, 0, 5] == pytest.approx(0.2)


def test_frozen_mad_zero_mad_column_does_not_collapse() -> None:
    """When >50% of values equal the median (MAD == 0), skip clipping instead of collapsing."""
    sparse = np.array(
        [
            [0.0],
            [0.0],
            [0.0],
            [0.0],
            [2.0],
            [4.0],
        ],
        dtype=np.float64,
    )
    stats = frozen_mad_stats(sparse, n_mad=7.0)
    assert stats["median"][0] == pytest.approx(0.0)
    assert stats["mad"][0] == pytest.approx(0.0)
    assert stats["mean"][0] == pytest.approx(1.0)
    assert stats["std"][0] > 1.0
    out = apply_frozen_mad(sparse, stats)
    assert np.isfinite(out).all()
    assert out[-1, 0] > out[-2, 0] > out[0, 0]


def test_split_rolling_year_uses_prior_eleven_years() -> None:
    dates = [f"{year}{month:02d}{day:02d}" for year in range(2006, 2027) for month, day in ((1, 15), (6, 15), (12, 15))]
    # 人为补上每年最后一个决策日的下一开仓日，便于按开仓年切分
    extra = [f"{year}1231" for year in range(2006, 2027)]
    dates = sorted(set(dates + extra))
    eligible = list(range(len(dates)))
    train, val, test = split_rolling_year(dates, eligible, 2018, lookback=1, label_end=2)
    assert {dates[i + 1][:4] for i in test} == {"2018"}
    assert {dates[i + 1][:4] for i in val} == {"2017"}
    assert min(int(dates[i + 1][:4]) for i in train) == 2007
    assert max(int(dates[i + 1][:4]) for i in train) == 2016
    train_p, val_p, test_p = split_rolling_year(dates, eligible, 2018, lookback=1, label_end=3)
    assert len(train_p) <= len(train)
    assert len(val_p) <= len(val)
    assert test_p == test


def test_neutralize_label_orthogonality_and_rank_check() -> None:
    rng = np.random.default_rng(7)
    n = 90
    ind = np.repeat(np.array([1032101, 1032103, 1032121], dtype=np.int32), n // 3)
    log_mcap = rng.normal(22.0, 1.5, size=n)
    ind_effect = np.where(ind == 1032101, 0.05, np.where(ind == 1032103, -0.03, 0.01))
    y = ind_effect + 0.02 * (log_mcap - 22.0) + rng.normal(0.0, 0.01, size=n)

    resid = neutralize_label(y, industry=ind, log_mcap=log_mcap, mad_n=10.0)
    assert np.isfinite(resid).all()
    assert abs(float(np.mean(resid))) < 1e-5
    assert abs(float(np.std(resid)) - 1.0) < 1e-5
    # Residuals must be orthogonal to industry means and log_mcap
    for code in (1032101, 1032103, 1032121):
        assert abs(float(np.mean(resid[ind == code]))) < 1e-5
    assert abs(float(np.corrcoef(resid, log_mcap)[0, 1])) < 1e-5

    # Underdetermined regression (more columns than valid rows) must raise
    small_ind = np.arange(1, 11, dtype=np.int32)
    with pytest.raises(ValueError):
        neutralize_label(np.ones(10), industry=small_ind, log_mcap=np.arange(10, dtype=float))


def test_metrics_training_only() -> None:
    a1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    a2 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y2 = np.array([2.0, 1.0, 4.0, 3.0, 5.0])
    w1 = np.full((5, 4), 0.25, dtype=np.float32)
    w2 = np.full((5, 4), -0.5, dtype=np.float32)

    assert cross_sectional_ic(a1, y1) == pytest.approx(1.0)
    assert cross_sectional_rank_ic(a1, y1) == pytest.approx(1.0)

    summary = evaluate_predictions(alphas=[a1, a2], ys=[y1, y2], weights=[w1, w2])
    payload = summary.to_dict()
    assert summary.n_days == 2
    assert summary.mean_ic > 0.8
    assert summary.ic_win_rate == pytest.approx(1.0)
    assert summary.mean_weight_by_lag.tolist() == pytest.approx([-0.125] * 4)
    assert summary.mean_abs_weight_by_lag.tolist() == pytest.approx([0.375] * 4)
    assert "top_excess_mean" not in payload
    assert "top_excess_max_dd" not in payload
    assert "top_turnover_mean" not in payload


def test_config_json_templates() -> None:
    root = Path(__file__).resolve().parent.parent
    ds_cfg = DatasetConfig.from_json(root / "configs" / "dataset" / "D1.json")
    assert ds_cfg.dataset_version == "1"
    assert ds_cfg.freq == "day"
    assert DatasetConfig.from_json(root / "configs" / "dataset" / "D2.json").freq == "week"
    assert DatasetConfig.from_json(root / "configs" / "dataset" / "D3.json").freq == "ms"
    assert ds_cfg.ms_bars_per_day == 8
    assert ds_cfg.offline_root == ""

    m_cfg, t_cfg = load_model_experiment_config(root / "configs" / "training" / "CMM1_D1_T1.json")
    assert m_cfg.model_version == "1"
    assert m_cfg.use_abs_return is False
    assert m_cfg.learnable_lambda is False
    assert t_cfg.loss_type == "neg_ic"
    assert t_cfg.mse_standardize_alpha is False
    assert t_cfg.x_preprocess == "frozen_2016"
    assert t_cfg.log_turnover is False
    assert t_cfg.resolved_log_turnover() is False
    assert t_cfg.frozen_end == "20160101"
    assert t_cfg.frozen_mad_n == pytest.approx(7.0)
    assert t_cfg.T == 20
    assert t_cfg.weight_decay == 0.0
    assert t_cfg.batch_days == 1
    assert t_cfg.grad_clip == pytest.approx(3.0)
    assert t_cfg.grad_clip_mode == "value"
    assert t_cfg.lr_schedule == "none"
    assert t_cfg.seeds == DEFAULT_SEEDS == (3407, 0, 42, 1, 2, 1234, 7, 8, 9, 10)
    assert t_cfg.jobs_per_gpu == 10
    assert experiment_model_tag("day", "1") == "cmm-d1-t1"
    assert experiment_model_tag("week", "2") == "cmm-d2-t2"
    assert experiment_model_tag("ms", "3") == "cmm-d3-t3"
    assert experiment_model_tag("ms", "4", "4") == "cmm-d4-t4"
    assert period_name(2017) == "P1"
    assert period_name(2026) == "P10"
    assert version_dir_name("D", "1") == "D1"
    assert version_dir_name("T", "T2") == "T2"
    dataset_dir, model_dir, result_dir = cmm_artifact_dirs("/proj", "1", "1")
    assert (Path("/proj") / "configs" / "dataset" / "D1.json").as_posix().endswith("configs/dataset/D1.json")
    assert (Path("/proj") / "configs" / "training" / "CMM1_D1_T1.json").as_posix().endswith(
        "configs/training/CMM1_D1_T1.json"
    )
    assert dataset_dir.as_posix().endswith("dataset")
    assert model_dir.as_posix().endswith("trainings/CMM1_D1_T1")
    assert result_dir.as_posix().endswith("results/CMM1_D1_T1")
    assert FREQ_DATASET_VERSION == {"day": "1", "week": "2", "ms": "3"}
    week_ds, week_model, week_result = cmm_artifact_dirs("/proj", "2", "2")
    ms_ds, ms_model, ms_result = cmm_artifact_dirs("/proj", "3", "3")
    assert week_ds == ms_ds == dataset_dir
    assert frequency_cache_dir(dataset_dir, "1").as_posix().endswith("dataset/D1")
    assert frequency_cache_dir(dataset_dir, "2").as_posix().endswith("dataset/D2")
    assert frequency_cache_dir(dataset_dir, "3").as_posix().endswith("dataset/D3")
    assert week_model.as_posix().endswith("trainings/CMM1_D2_T2")
    assert week_result.as_posix().endswith("results/CMM1_D2_T2")
    assert ms_model.as_posix().endswith("trainings/CMM1_D3_T3")
    assert ms_result.as_posix().endswith("results/CMM1_D3_T3")
    assert t_cfg.feature_nan_tolerance == DEFAULT_FEATURE_NAN_TOLERANCE == 2
    assert t_cfg.run_name is None


def test_rolling_purge_uses_sell_date() -> None:
    dates = []
    for year in range(2014, 2026):
        dates.extend([f"{year}{month:02d}{day:02d}" for month in range(1, 13) for day in (5, 15, 25)])
        dates.append(f"{year}1231")
    dates = sorted(set(dates))
    split = split_rolling_period(dates, 2025, label_end=11, lookback=3)
    cutoff = split["valid_candidates"][0]
    assert split["train"]
    assert all(t + 11 <= cutoff for t in split["train"])
    assert all(t + 11 > cutoff for t in split["train_purge"])
    assert split["predict"] == split_rolling_period(dates, 2025, label_end=11, lookback=3)["predict"]


def test_fill_and_filter_kline_window_rules() -> None:
    # 4 stocks, L=5, F=6
    base = np.arange(1, 5 * 6 + 1, dtype=np.float64).reshape(5, 6)
    kline = np.stack([base, base + 100, base + 200, base + 300], axis=0)

    # Stock 0: fully complete
    # Stock 1: oldest bar (k=0) missing a single feature -> must drop (no backfill!)
    kline[1, 0, 4] = np.nan
    # Stock 2: oldest bar complete; k=1 all-NaN, k=2 single-feature NaN (run=2); k=4 single-feature NaN (run=1)
    kline[2, 1, :] = np.nan
    kline[2, 2, 2] = np.nan
    kline[2, 4, 5] = np.nan
    # Stock 3: oldest bar complete; k=1,2,3 missing (run=3)
    kline[3, 1:4, :] = np.nan

    # tol=2: keeps stocks 0 and 2; drops stock 1 (oldest missing) and stock 3 (run 3 > 2)
    filled_2, keep_2 = fill_and_filter_kline_window(kline, feature_nan_tolerance=2)
    assert keep_2.tolist() == [True, False, True, False]
    assert np.isfinite(filled_2).all()
    assert np.array_equal(filled_2[0], kline[0])
    # Stock 2 bars 1 and 2 must be forward-filled ALL 6 columns together from bar 0
    assert np.array_equal(filled_2[1, 0], kline[2, 0])
    assert np.array_equal(filled_2[1, 1], kline[2, 0])
    assert np.array_equal(filled_2[1, 2], kline[2, 0])
    assert np.array_equal(filled_2[1, 3], kline[2, 3])
    # Stock 2 bar 4 forward-filled ALL 6 columns together from bar 3
    assert np.array_equal(filled_2[1, 4], kline[2, 3])

    # tol=1: drops stock 2 as well (smaller tolerance -> drops more)
    _, keep_1 = fill_and_filter_kline_window(kline, feature_nan_tolerance=1)
    assert keep_1.tolist() == [True, False, False, False]

    # tol=3: also keeps stock 3 (larger tolerance -> fills more)
    filled_3, keep_3 = fill_and_filter_kline_window(kline, feature_nan_tolerance=3)
    assert keep_3.tolist() == [True, False, True, True]
    assert np.array_equal(filled_3[2, 1], kline[3, 0])
    assert np.array_equal(filled_3[2, 2], kline[3, 0])
    assert np.array_equal(filled_3[2, 3], kline[3, 0])
    assert np.array_equal(filled_3[2, 4], kline[3, 4])

    # tol=0: only fully complete stock 0 survives
    _, keep_0 = fill_and_filter_kline_window(kline, feature_nan_tolerance=0)
    assert keep_0.tolist() == [True, False, False, False]

    with pytest.raises(ValueError):
        fill_and_filter_kline_window(kline, feature_nan_tolerance=-1)


def test_preprocess_cross_section_matrix_preserves_nan() -> None:
    # Column 0: normal variance with 1 NaN
    # Column 1: constant finite values (std < eps) with 1 NaN
    # Column 2: only 1 finite value (< 2)
    mat = np.array(
        [
            [1.0, 5.0, 3.0],
            [2.0, 5.0, np.nan],
            [3.0, np.nan, np.nan],
            [np.nan, 5.0, np.nan],
        ],
        dtype=np.float64,
    )
    out = preprocess_cross_section_matrix(mat, method="mad", mad_n=3.0)
    # NaNs MUST stay NaN (no zero-filling after standardization)
    assert np.isnan(out[3, 0])
    assert np.isnan(out[2, 1])
    assert np.all(np.isnan(out[:, 2]))
    # Finite values are standardized cleanly (constant column -> 0.0 on finite entries)
    assert np.isfinite(out[:3, 0]).all()
    assert np.allclose(out[[0, 1, 3], 1], 0.0)
    noisy_one = np.array([[1.0], [1.0 + 1e-6], [1.0 - 2e-6], [1.0 + 5e-7]])
    flat = preprocess_cross_section_matrix(noisy_one, method="mad", mad_n=3.0)
    assert np.allclose(flat, 0.0)


def test_plan_seed_schedule_gpu_binding_and_serial_fallback() -> None:
    seeds = DEFAULT_SEEDS

    # 4 GPUs, jobs_per_gpu=1 -> two batches (4+2), i % 4 GPU binding
    tasks_1 = plan_seed_schedule(
        seeds=seeds, device="auto", jobs_per_gpu=1, cuda_available=True, gpu_count=4
    )
    assert [t.device for t in tasks_1] == [f"cuda:{i % 4}" for i in range(10)]
    assert [t.gpu_id for t in tasks_1] == [i % 4 for i in range(10)]
    assert [t.batch for t in tasks_1] == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2]

    # 4 GPUs, jobs_per_gpu=2 -> 8 concurrent in batch 0, remaining 2 in batch 1
    tasks_2 = plan_seed_schedule(
        seeds=seeds, device="auto", jobs_per_gpu=2, cuda_available=True, gpu_count=4
    )
    assert [t.device for t in tasks_2] == [f"cuda:{i % 4}" for i in range(10)]
    assert [t.batch for t in tasks_2] == [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]

    # No CUDA -> serial execution
    tasks_serial = plan_seed_schedule(
        seeds=seeds, device="auto", jobs_per_gpu=2, cuda_available=False, gpu_count=0
    )
    assert all(t.gpu_id is None for t in tasks_serial)
    assert [t.batch for t in tasks_serial] == list(range(10))

    with pytest.raises(ValueError):
        plan_seed_schedule(seeds=seeds, jobs_per_gpu=0, cuda_available=True, gpu_count=4)
    with pytest.raises(ValueError):
        plan_seed_schedule(seeds=(1, 1), jobs_per_gpu=1, cuda_available=False, gpu_count=0)
    with pytest.raises(RuntimeError):
        plan_seed_schedule(seeds=seeds, device="cuda", jobs_per_gpu=1, cuda_available=False, gpu_count=0)


def test_average_seed_factors_alignment_and_errors(tmp_path: Path) -> None:
    import pandas as pd

    p1 = tmp_path / "s1.parquet"
    p2 = tmp_path / "s2.parquet"
    pd.DataFrame(
        {
            "tradeDate": ["20240102", "20240102", "20240103"],
            "secID": ["000001.XSHE", "600000.XSHG", "000001.XSHE"],
            "alpha": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            "y_label": np.array([0.1, -0.2, 0.3], dtype=np.float32),
        }
    ).to_parquet(p1, index=False)
    # Reversed row order to test explicit (tradeDate, secID) alignment
    pd.DataFrame(
        {
            "tradeDate": ["20240103", "20240102", "20240102"],
            "secID": ["000001.XSHE", "600000.XSHG", "000001.XSHE"],
            "alpha": np.array([5.0, 6.0, 3.0], dtype=np.float32),
            "y_label": np.array([0.3, -0.2, 0.1], dtype=np.float32),
        }
    ).to_parquet(p2, index=False)

    ens = average_seed_factors([p1, p2])
    wide = factors_to_wide(ens)
    assert wide.index.dtype.kind == "i"
    assert wide.index.tolist() == [20240102, 20240103]
    assert wide.columns.tolist() == ["000001.XSHE", "600000.XSHG"]
    assert wide.loc[20240102, "000001.XSHE"] == pytest.approx(2.0)
    assert wide.loc[20240102, "600000.XSHG"] == pytest.approx(4.0)
    assert wide.loc[20240103, "000001.XSHE"] == pytest.approx(4.0)
    assert np.isnan(wide.loc[20240103, "600000.XSHG"])
    assert ens["tradeDate"].tolist() == ["20240102", "20240102", "20240103"]
    assert ens["secID"].tolist() == ["000001.XSHE", "600000.XSHG", "000001.XSHE"]
    assert ens["alpha"].tolist() == pytest.approx([2.0, 4.0, 4.0])
    assert ens["y_label"].tolist() == pytest.approx([0.1, -0.2, 0.3])

    # Mismatched stock keys must raise
    p_bad = tmp_path / "bad.parquet"
    pd.DataFrame(
        {
            "tradeDate": ["20240102"],
            "secID": ["000001.XSHE"],
            "alpha": np.array([1.0], dtype=np.float32),
            "y_label": np.array([0.1], dtype=np.float32),
        }
    ).to_parquet(p_bad, index=False)
    with pytest.raises(ValueError):
        average_seed_factors([p1, p_bad])

    p_nan_a = tmp_path / "nan_a.parquet"
    p_nan_b = tmp_path / "nan_b.parquet"
    nan_frame = pd.DataFrame(
        {
            "tradeDate": ["20240102", "20240103"],
            "secID": ["000001.XSHE", "000001.XSHE"],
            "alpha": np.array([1.0, 2.0], dtype=np.float32),
            "y_label": np.array([0.1, np.nan], dtype=np.float32),
        }
    )
    nan_frame.to_parquet(p_nan_a, index=False)
    nan_frame.assign(alpha=np.array([3.0, 4.0], dtype=np.float32)).to_parquet(p_nan_b, index=False)
    ens_nan = average_seed_factors([p_nan_a, p_nan_b])
    assert ens_nan["alpha"].tolist() == pytest.approx([2.0, 3.0])
    assert np.isnan(ens_nan.loc[1, "y_label"])


def test_rolling_resume_and_leakage_guards(tmp_path: Path) -> None:
    from config import save_model_experiment_config
    import training.roll as mod

    m_cfg = ModelConfig()
    t_cfg = TrainConfig(x_preprocess="frozen_2016", frozen_end="20160101", seed=3407)
    seed_dir = tmp_path / "y2017_s3407"
    save_model_experiment_config(seed_dir / "config.json", m_cfg, t_cfg, run_dir=seed_dir)

    # Matching config passes
    dummy_spec = {"dataset_version": "1"}
    dummy_panel = {"n_dates": 1, "n_stocks": 1, "first_date": "20170103", "last_date": "20170103"}
    save_model_experiment_config(
        seed_dir / "config.json",
        m_cfg,
        t_cfg,
        run_dir=seed_dir,
        split_info={"label_spec": dummy_spec, "panel": dummy_panel},
    )
    mod._check_resume_compatibility(
        seed_dir, m_cfg, t_cfg, seed=3407, label_spec_now=dummy_spec, panel_sig=dummy_panel
    )

    # Mismatched loss or model width raises RuntimeError
    with pytest.raises(RuntimeError, match="断点续跑冲突"):
        mod._check_resume_compatibility(
            seed_dir,
            m_cfg,
            TrainConfig(x_preprocess="frozen_2016", loss_type="mse"),
            seed=3407,
            label_spec_now=dummy_spec,
            panel_sig=dummy_panel,
        )
    with pytest.raises(RuntimeError, match="断点续跑冲突"):
        mod._check_resume_compatibility(
            seed_dir,
            ModelConfig(num_layers=2),
            t_cfg,
            seed=3407,
            label_spec_now=dummy_spec,
            panel_sig=dummy_panel,
        )

    # Frozen leakage guard: val OR test starting before frozen_end raises
    dates = ["20150105", "20160104", "20170103"]
    # year=2017: val=2016 (>=20160101), test=2017 (>=20160101) -> passes
    mod._check_frozen_leakage(dates, [1], [2], 2017, t_cfg)
    # year=2016: val=2015 (<20160101), test=2016 -> must raise for val leakage
    with pytest.raises(ValueError, match="验证段起始日"):
        mod._check_frozen_leakage(dates, [0], [1], 2016, t_cfg)
    # year=2015: test=2015 (<20160101) -> must raise
    with pytest.raises(ValueError, match="早于 frozen_end"):
        mod._check_frozen_leakage(dates, [1], [0], 2015, t_cfg)

    assert t_cfg.seeds == DEFAULT_SEEDS
    assert len(t_cfg.seeds) == 10
