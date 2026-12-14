from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import List

# 直接 `python scripts/run_train.py` 时，sys.path[0] 是 scripts/，包在上一级。
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cmm.config import (
    FreqType,
    ModelConfig,
    TrainConfig,
    load_model_experiment_config,
)
from cmm.train import train_and_evaluate, train_ensemble


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练与评估 CMM 动量因子模型（支持多 seed 并发与测试集等权集成）")
    p.add_argument(
        "--config",
        default=None,
        help="模型与训练 JSON 配置文件路径 (如 configs/model_t1.json)，CLI 参数可覆盖其中字段",
    )
    p.add_argument("--model-version", default=None, help="模型版本号 y (checkpoint 命名为 cmm-d{x}-t{y}.pt)")
    p.add_argument("--dataset-dir", default=None, help="面板数据集根目录")
    p.add_argument("--cache-dir", default=None, help="可选特征缓存根目录，默认 <dataset_dir>/cache")
    p.add_argument("--output-dir", default=None, help="实验结果根目录 (实际写入 outputs/{freq}/...)")
    p.add_argument("--run-name", default=None, help="可选实验目录名前缀，缺省自动生成含时间戳目录")
    p.add_argument(
        "--freq",
        choices=["week", "day", "ms", "all"],
        default=None,
        help="训练数据集频度 (week / day / ms / all)",
    )

    # Dynamic window, missing-value tolerance & time-decay hyperparameters
    p.add_argument("--T", type=int, default=None, help="收益率权重窗口交易日数 T")
    p.add_argument("--L", type=int, default=None, help="GRU 输入 K 线根数 L")
    p.add_argument("--week-bar-days", type=int, default=None, help="每根周 K 聚合的交易日数")
    p.add_argument("--half-life", type=float, default=None, help="时间半衰期 H(交易日)")
    p.add_argument(
        "--feature-nan-tolerance",
        type=int,
        default=None,
        help="GRU 输入窗口最老一根之后允许连续缺失并前向填充的最大 bar 数（越大越倾向填充，越小越严格丢样本）",
    )
    p.add_argument(
        "--x-preprocess",
        choices=["cross_section", "frozen_2016"],
        default=None,
        help="输入特征预处理方式：cross_section（当日截面去极值标准化）或 frozen_2016（面板冻结统计量）",
    )
    p.add_argument(
        "--log-turnover",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="换手率是否先取 log1p（默认开启；可用 --no-log-turnover 关闭）",
    )
    p.add_argument(
        "--frozen-end",
        default=None,
        help="frozen_2016 模式下估计面板统计量的截止日期（不含，默认 20160101）",
    )
    p.add_argument(
        "--frozen-mad-n",
        type=float,
        default=None,
        help="frozen_2016 模式下去极值的原始 MAD 倍数（默认 7.0）",
    )
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader 并发进程数")

    # Model hyperparameters
    p.add_argument("--hidden-size", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument(
        "--use-abs-return",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="权重内是否使用 |r(t)|（默认关闭，沿用公式里的带符号 r(t)）",
    )
    p.add_argument(
        "--learnable-lambda",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="将时间半衰系数 lambda 设为可微调参数（默认关闭）",
    )

    # Training hyperparameters
    p.add_argument("--loss-type", choices=["neg_ic", "mse"], default=None)
    p.add_argument(
        "--mse-standardize-alpha",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="MSE 损失是否在同截面标准化 alpha 与 y（开启后等价于 2*(1-IC)）",
    )
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr-schedule", choices=["cosine", "none"], default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--grad-clip-mode", choices=["norm", "value"], default=None)
    p.add_argument("--batch-days", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--purge-days", type=int, default=None)
    p.add_argument("--seed", type=int, default=None, help="仅训练单个指定 seed（不生成 _ens 目录）")
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="多 seed 列表，默认 3407 0 42 1 2 1234，训练完毕后按 tradeDate+secID 等权集成写入 _ens",
    )
    p.add_argument(
        "--jobs-per-gpu",
        type=int,
        default=None,
        help="每张 CUDA GPU 同时运行的进程数（默认 1，4 卡下 6 种子分 4+2 两批；设为 2 时 6 进程并发）",
    )
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed is not None and args.seeds is not None:
        raise ValueError("--seed 与 --seeds 不能同时指定")

    if args.config:
        base_model_cfg, base_train_cfg = load_model_experiment_config(args.config)
    else:
        base_model_cfg, base_train_cfg = ModelConfig(), TrainConfig()

    # Apply explicit CLI overrides onto model_cfg
    if args.model_version is not None:
        base_model_cfg.model_version = str(args.model_version)
    if args.T is not None:
        base_model_cfg.T = args.T
    if args.hidden_size is not None:
        base_model_cfg.hidden_size = args.hidden_size
    if args.num_layers is not None:
        base_model_cfg.num_layers = args.num_layers
    if args.dropout is not None:
        base_model_cfg.dropout = args.dropout
    if args.use_abs_return is not None:
        base_model_cfg.use_abs_return = args.use_abs_return
    if args.learnable_lambda is not None:
        base_model_cfg.learnable_lambda = args.learnable_lambda

    # Apply explicit CLI overrides onto train_cfg
    if args.dataset_dir is not None:
        base_train_cfg.dataset_dir = args.dataset_dir
    if args.cache_dir is not None:
        base_train_cfg.cache_dir = args.cache_dir
    if args.output_dir is not None:
        base_train_cfg.output_dir = args.output_dir
    if args.run_name is not None:
        base_train_cfg.run_name = args.run_name
    if args.T is not None:
        base_train_cfg.T = args.T
    if args.L is not None:
        base_train_cfg.L = args.L
    if args.week_bar_days is not None:
        base_train_cfg.week_bar_days = args.week_bar_days
    if args.half_life is not None:
        base_train_cfg.half_life = args.half_life
    if args.feature_nan_tolerance is not None:
        base_train_cfg.feature_nan_tolerance = args.feature_nan_tolerance
    if args.x_preprocess is not None:
        base_train_cfg.x_preprocess = args.x_preprocess
    if args.log_turnover is not None:
        base_train_cfg.log_turnover = args.log_turnover
    if args.frozen_end is not None:
        base_train_cfg.frozen_end = args.frozen_end
    if args.frozen_mad_n is not None:
        base_train_cfg.frozen_mad_n = args.frozen_mad_n
    if args.num_workers is not None:
        base_train_cfg.num_workers = args.num_workers
    if args.loss_type is not None:
        base_train_cfg.loss_type = args.loss_type
    if args.mse_standardize_alpha is not None:
        base_train_cfg.mse_standardize_alpha = args.mse_standardize_alpha
    if args.epochs is not None:
        base_train_cfg.epochs = args.epochs
    if args.lr is not None:
        base_train_cfg.lr = args.lr
    if args.lr_schedule is not None:
        base_train_cfg.lr_schedule = args.lr_schedule
    if args.weight_decay is not None:
        base_train_cfg.weight_decay = args.weight_decay
    if args.grad_clip is not None:
        base_train_cfg.grad_clip = args.grad_clip
    if args.grad_clip_mode is not None:
        base_train_cfg.grad_clip_mode = args.grad_clip_mode
    if args.batch_days is not None:
        base_train_cfg.batch_days = args.batch_days
    if args.patience is not None:
        base_train_cfg.patience = args.patience
    if args.purge_days is not None:
        base_train_cfg.purge_days = args.purge_days
    if args.jobs_per_gpu is not None:
        base_train_cfg.jobs_per_gpu = args.jobs_per_gpu
    if args.device is not None:
        base_train_cfg.device = args.device

    freq_arg = args.freq if args.freq is not None else base_train_cfg.freq
    freqs: List[FreqType] = ["week", "day", "ms"] if freq_arg == "all" else [freq_arg]  # type: ignore[list-item]

    for freq in freqs:
        m_cfg = replace(base_model_cfg)
        if args.seed is not None:
            t_cfg = replace(base_train_cfg, freq=freq, seed=args.seed)
            train_and_evaluate(m_cfg, t_cfg, verbose=True)
        else:
            seeds = tuple(args.seeds) if args.seeds is not None else base_train_cfg.seeds
            t_cfg = replace(base_train_cfg, freq=freq, seeds=seeds)
            train_ensemble(m_cfg, t_cfg, verbose=True)


if __name__ == "__main__":
    main()
