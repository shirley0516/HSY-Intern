"""从离线库构建 CMM 面板（供 week / day / ms 共用）。

日线、交易日历、票池、申万行业、1 分钟年包都在 --offline-root 下。
1 分钟线收成 8 根后复权半小时 K 线。
断线后重跑同一条命令，做完的股票和年份会跳过。
第一次运行会锁定起止日期，之后重跑不把结束日往前挪。

    python scripts/build_dataset.py --offline-root /服务器上的离线库根目录
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

# 直接 `python scripts/build_dataset.py` 时，sys.path[0] 是 scripts/，包在上一级。
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cmm.build_dataset import build_panel

FULL_BEGIN = "20060104"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="从离线库构建 CMM 面板，含后复权半小时线")
    p.add_argument(
        "--offline-root",
        required=True,
        help="离线库根目录，内含日线、交易日历、票池、申万行业和 LX_STK_BASIC_1MIN_年份.tar.gz",
    )
    p.add_argument("--config", default=None)
    p.add_argument("--dataset-version", default=None)
    p.add_argument("--dataset-dir", default=None)
    p.add_argument("--begin-date", default=FULL_BEGIN)
    p.add_argument("--end-date", default=date.today().strftime("%Y%m%d"))
    p.add_argument("--label-start", type=int, default=None)
    p.add_argument("--label-end", type=int, default=None)
    p.add_argument("--no-neutralize", action="store_true")
    p.add_argument(
        "--pool",
        default=None,
        help="现成票池 parquet（相对路径挂在 offline-root 下），默认 LX_STK_POOL_BASIC/advanceWholeMarketNew.parquet",
    )
    p.add_argument(
        "--skip-minutes",
        action="store_true",
        help="不聚合 1 分钟线。只生成 day/week 需要的日线面板，ms_valid 全为 False",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    build_panel(
        offline_root=args.offline_root,
        begin_date=args.begin_date,
        end_date=args.end_date,
        dataset_dir=args.dataset_dir,
        config_path=args.config,
        dataset_version=args.dataset_version,
        label_start=args.label_start,
        label_end=args.label_end,
        neutralize_label=False if args.no_neutralize else None,
        pool_path=args.pool,
        skip_minutes=args.skip_minutes,
    )


if __name__ == "__main__":
    main()
