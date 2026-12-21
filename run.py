"""选择建库、训练、独立预测或回放复核。"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DatasetConfig, load_model_experiment_config, period_name
from data.data import has_minute_archives, resolve_offline_root
from dataset.build import build_dataset
from dataset.panel import load_panel_meta
from training.roll import roll
from training.dataset import feature_lookback_days, split_rolling_period
from training.trainer import loadModel, predictModel
from utils.logger import log_stage

CONFIG = ROOT / "configs"
DATA = ROOT / "data"
DATASET = ROOT / "dataset"

EXPERIMENTS = {
    "CMM1_D1_T1": ("day", "1"),
    "CMM1_D2_T2": ("week", "2"),
    "CMM1_D3_T3": ("ms", "3"),
    "CMM1_D4_T4": ("ms", "4"),
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build(versions: list[str], begin_date: str, end_date: str) -> None:
    resolve_offline_root(DATA)
    with log_stage(ROOT / "logs/data" / f"{date.today().strftime('%Y%m%d')}.log", "data") as logger:
        logger.info("读取已有离线库 %s，不额外下载", DATA)
        logger.info("分钟年包可用: %s", has_minute_archives(DATA))

    for version in versions:
        cfg_raw = read_json(CONFIG / "dataset" / f"D{version}.json")
        cfg = DatasetConfig.from_json(CONFIG / "dataset" / f"D{version}.json")
        train_like = read_json(CONFIG / "training" / f"CMM1_D{version}_T{version}.json")["train"]
        skip_minutes = cfg.freq != "ms"
        log_path = ROOT / "logs/dataset/cmm" / f"D{version}" / "P1" / f"{date.today().strftime('%Y%m%d')}.log"
        with log_stage(log_path, "dataset") as logger:
            logger.info("开始构建 %s P1，freq=%s", cfg_raw.get("dataset_prefix"), cfg.freq)
            result = build_dataset(
                offline_root=DATA,
                dataset_dir=DATASET,
                dataset_cfg=cfg,
                train_like=train_like,
                begin_date=begin_date,
                end_date=end_date,
                skip_minutes=skip_minutes,
            )
            samples = Path(result["samples"])
            n_files = len(list(samples.glob("*.parquet"))) if samples.is_dir() else 0
            logger.info(
                "cmm/D%s P1 构建完成，样本日 %d，日期 %s~%s",
                version,
                n_files,
                result["panel"]["dates"][0],
                result["panel"]["dates"][-1],
            )


def train(experiments: list[str]) -> None:
    for name in experiments:
        freq, version = EXPERIMENTS[name]
        with log_stage(ROOT / "logs/training" / name / "main.log", "training") as logger:
            logger.info("开始实验 %s，数据集 cmm/D%s，10 个 seed", name, version)
            roll(freq, version)
            logger.info("实验 %s 滚动训练结束", name)


def _predict_days(experiment: str, year: int) -> tuple:
    freq, version = EXPERIMENTS[experiment]
    model_cfg, train_cfg = load_model_experiment_config(CONFIG / "training" / f"{experiment}.json")
    train_cfg = replace(train_cfg, dataset_dir=str(DATASET), freq=freq, dataset_version=version)  # type: ignore[arg-type]
    dates = load_panel_meta(DATASET)["dates"]
    lookback = feature_lookback_days(freq, train_cfg.resolved_seq_len(), train_cfg.week_bar_days, train_cfg.T)
    split = split_rolling_period(
        dates,
        year,
        label_end=11,
        lookback=lookback,
        min_train_open_year=2016 if freq == "ms" else None,
        max_train_years=10,
    )
    days = list(split["predict"])
    return freq, version, model_cfg, train_cfg, days


def predict(experiment: str, year: int, replay: bool = False, seed: Optional[int] = None) -> None:
    freq, version, model_cfg, train_cfg, days = _predict_days(experiment, year)
    period = period_name(year, train_cfg.period_origin)
    seed = int(train_cfg.seeds[0] if seed is None else seed)
    seed_dir = ROOT / "trainings" / experiment / period / f"seed{seed}"
    ckpt = seed_dir / "best.pt"
    out = seed_dir / "predict_pred.parquet"
    with log_stage(ROOT / "logs/training" / experiment / "main.log", "prediction") as logger:
        model, payload = loadModel(ckpt, model_cfg, device="cpu")
        if "preprocess" not in payload:
            raise ValueError(f"{ckpt} 缺少预处理参数")
        scores = predictModel(model, DATASET, days, train_cfg, device="cpu", payload=payload)
        last_day = days[-1]
        cutoff_scores = predictModel(
            model,
            DATASET,
            [days[0]],
            train_cfg,
            device="cpu",
            asof_by_day={days[0]: days[0]},
            payload=payload,
        )
        full_first = predictModel(
            model,
            DATASET,
            [days[0]],
            train_cfg,
            device="cpu",
            asof_by_day={days[0]: last_day},
            payload=payload,
        )
        pd.testing.assert_frame_equal(cutoff_scores, full_first, rtol=1e-5, atol=1e-6)
        if replay:
            saved = pd.read_parquet(out)
            pd.testing.assert_frame_equal(scores, saved, rtol=1e-5, atol=1e-6)
            logger.info("独立预测复核通过 %s %s seed%s，形状 %s", experiment, period, seed, scores.shape)
        else:
            seed_dir.mkdir(parents=True, exist_ok=True)
            scores.to_parquet(out)
            logger.info(
                "独立预测 %s %s seed%s，%d 日，有效分数 %d 个",
                experiment,
                period,
                seed,
                scores.shape[0],
                int(scores.count().sum()),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=["all", "build", "train", "predict", "replay"])
    parser.add_argument("--dataset", default="1,2,3,4")
    parser.add_argument("--experiment", default="CMM1_D1_T1,CMM1_D2_T2,CMM1_D3_T3,CMM1_D4_T4")
    parser.add_argument("--year", type=int, default=0)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--begin", default="20060104")
    parser.add_argument("--end", default=date.today().strftime("%Y%m%d"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    versions = [v.strip() for v in args.dataset.split(",") if v.strip()]
    experiments = [v.strip() for v in args.experiment.split(",") if v.strip()]
    stage = "replay" if args.replay else args.stage
    if stage in ("all", "build"):
        build(versions, args.begin, args.end)
    if stage in ("all", "train"):
        train(experiments)
    if stage in ("all", "predict", "replay"):
        year = args.year
        if year <= 0:
            _, train_cfg = load_model_experiment_config(CONFIG / "training" / f"{experiments[0]}.json")
            year = int(train_cfg.test_start_year)
        seed = None if args.seed < 0 else int(args.seed)
        predict(experiments[0], year, replay=stage == "replay", seed=seed)


if __name__ == "__main__":
    main()
