from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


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
