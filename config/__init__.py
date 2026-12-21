from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple, Type, TypeVar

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
    """权重文件名。日频 cmm-d1-t1，周频 cmm-d2-t2，半小时 5 天 cmm-d3-t3，3 天 cmm-d4-t4。"""
    version = FREQ_DATASET_VERSION[freq] if dataset_version is None else str(dataset_version)
    return f"cmm-d{version}-t{model_version}"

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
    output_dir: str = "outputs"
    run_name: Optional[str] = None  # None -> auto `cmm-d{x}-t{y}_s{seed}_{YYYYMMDD_HHMMSS}`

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
    # frozen_2016: frozen_end 前整张面板中位数 ± frozen_mad_n 倍原始离差，之后固定（实盘日/周频最优）。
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
    """行情在 dataset/。训练代码在 training/，训练结果在 trainings/。

    D 与 T 用同一个数字：日频 CMM1_D1_T1，周频 CMM1_D2_T2，半小时 CMM1_D3_T3。
    """
    root = Path(project_root)
    tag = (
        f"{family.upper()}{family_version}"
        f"_{version_dir_name('D', dataset_version)}"
        f"_{version_dir_name('T', model_version)}"
    )
    return (
        root / "dataset",
        root / "trainings" / tag,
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
    payload["model_arch"] = "CMM1"
    payload["dataset_prefix"] = f"cmm/D{train_cfg.resolved_dataset_version()}"
    if split_info is not None:
        payload["split"] = split_info
    payload["model"] = model_cfg.to_dict()
    payload["train"] = train_cfg.to_dict()
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return p
