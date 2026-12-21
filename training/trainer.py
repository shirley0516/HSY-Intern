"""训练、加载模型与不依赖未来标签的独立预测。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from config import ModelConfig, TrainConfig
from dataset.build import DayFeatureEngine
from dataset.preprocess import make_time_decay
from models import CMMModel
from training.train import factors_to_wide, resolve_device, train_and_evaluate


def trainModel(*args, **kwargs):
    """单 seed 训练入口，内部复用现有训练循环。"""

    return train_and_evaluate(*args, **kwargs)


def loadModel(
    checkpoint: str | Path,
    model_cfg: Optional[ModelConfig] = None,
    device: str = "cpu",
) -> Tuple[CMMModel, dict]:
    """加载验证选出的权重和预处理参数。独立预测不依赖训练进程中的变量。"""

    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = model_cfg or ModelConfig.from_dict(payload["model_cfg"])
    model = CMMModel(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, payload


def _engine_from_cfg(
    dataset_dir: str | Path,
    train_cfg: TrainConfig,
    payload: Optional[dict] = None,
) -> DayFeatureEngine:
    engine = DayFeatureEngine(
        panel_dir=dataset_dir,
        dataset_version=train_cfg.resolved_dataset_version(),
        freq=train_cfg.freq,
        seq_len=train_cfg.resolved_seq_len(),
        week_bar_days=train_cfg.week_bar_days,
        feature_nan_tolerance=train_cfg.feature_nan_tolerance,
        winsorize_method=train_cfg.winsorize_method,
        mad_n=train_cfg.mad_n,
        quantile_limits=train_cfg.quantile_limits,
        x_preprocess=train_cfg.x_preprocess,
        frozen_end=train_cfg.frozen_end,
        frozen_mad_n=train_cfg.frozen_mad_n,
        T=train_cfg.T,
        load_y=False,
    )
    if payload is not None:
        engine.restore_preprocess(payload.get("preprocess"))
    return engine


@torch.no_grad()
def predictModel(
    model: CMMModel,
    dataset_dir: str | Path,
    day_indices: Sequence[int],
    train_cfg: TrainConfig,
    device: Optional[str] = None,
    asof_by_day: Optional[dict[int, int]] = None,
    payload: Optional[dict] = None,
) -> pd.DataFrame:
    """按决策日重算特征并打分。不读取未来收益，也不复用训练时的缓存输入。"""

    resolved = resolve_device(device or train_cfg.device)
    model.to(resolved)
    model.eval()
    engine = _engine_from_cfg(dataset_dir, train_cfg, payload=payload)
    lam = torch.from_numpy(make_time_decay(train_cfg.T, train_cfg.half_life)).to(resolved)
    rows = []
    for t in day_indices:
        asof = int(asof_by_day[t]) if asof_by_day is not None else int(t)
        computed = engine.compute_day(int(t), asof=asof)
        if computed is None:
            continue
        x = torch.from_numpy(np.ascontiguousarray(computed["x"], dtype=np.float32)).to(resolved)
        r = torch.from_numpy(np.ascontiguousarray(computed["r"], dtype=np.float32)).to(resolved)
        out = model(x, r, lam)
        rows.append(
            pd.DataFrame(
                {
                    "tradeDate": engine.dates[int(t)],
                    "secID": computed["stock_id"],
                    "alpha": out.alpha.detach().cpu().numpy().astype(np.float32),
                }
            )
        )
    if not rows:
        raise ValueError("预测日为空或当天没有有效特征")
    long_df = pd.concat(rows, ignore_index=True)
    wide = factors_to_wide(long_df.assign(y_label=np.nan))
    wide.index.name = "date"
    return wide
