from __future__ import annotations

import argparse
from dataclasses import replace
from typing import List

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
    p.add_argument("--num-workers", type=int, default=None, help="DataLoader 并发进程数")

    # Model hyperparameters & ablations
    p.add_argument("--hidden-size", type=int, default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--gate-mode", choices=["last_step", "per_step"], default=None)
    p.add_argument("--weight-act", choices=["softmax", "sigmoid"], default=None)
    p.add_argument("--use-abs-return", action="store_true", help="权重内使用 |r(t)| 而非带符号 r(t)")
    p.add_argument("--learnable-lambda", action="store_true", help="将时间半衰系数 lambda 设为可微调参数")

    # Training hyperparameters
    p.add_argument("--loss-type", choices=["neg_ic", "mse"], default=None)
    p.add_argument("--mse-standardize-alpha", action="store_true")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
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
    if args.gate_mode is not None:
        base_model_cfg.gate_mode = args.gate_mode
    if args.weight_act is not None:
        base_model_cfg.weight_act = args.weight_act
    if args.use_abs_return:
        base_model_cfg.use_abs_return = True
    if args.learnable_lambda:
        base_model_cfg.learnable_lambda = True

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
    if args.num_workers is not None:
        base_train_cfg.num_workers = args.num_workers
    if args.loss_type is not None:
        base_train_cfg.loss_type = args.loss_type
    if args.mse_standardize_alpha:
        base_train_cfg.mse_standardize_alpha = True
    if args.epochs is not None:
        base_train_cfg.epochs = args.epochs
    if args.lr is not None:
        base_train_cfg.lr = args.lr
    if args.weight_decay is not None:
        base_train_cfg.weight_decay = args.weight_decay
    if args.grad_clip is not None:
        base_train_cfg.grad_clip = args.grad_clip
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
