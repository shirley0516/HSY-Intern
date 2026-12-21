from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import rankdata


@dataclass
class EvaluationSummary:
    """训练与验证阶段的截面指标及 CMM 权重统计（不含回测）。"""

    n_days: int
    mean_ic: float
    icir: float
    ic_win_rate: float
    mean_rank_ic: float
    rank_icir: float
    rank_ic_win_rate: float
    mean_weight_by_lag: Optional[np.ndarray] = None      # (T,) lag(T-1) .. lag0
    mean_abs_weight_by_lag: Optional[np.ndarray] = None  # (T,) lag(T-1) .. lag0

    def to_dict(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "n_days": self.n_days,
            "mean_ic": round(self.mean_ic, 6),
            "icir": round(self.icir, 6),
            "ic_win_rate": round(self.ic_win_rate, 6),
            "mean_rank_ic": round(self.mean_rank_ic, 6),
            "rank_icir": round(self.rank_icir, 6),
            "rank_ic_win_rate": round(self.rank_ic_win_rate, 6),
        }
        if self.mean_weight_by_lag is not None:
            payload["mean_weight_by_lag"] = [
                round(float(v), 5) for v in self.mean_weight_by_lag
            ]
        if self.mean_abs_weight_by_lag is not None:
            payload["mean_abs_weight_by_lag"] = [
                round(float(v), 5) for v in self.mean_abs_weight_by_lag
            ]
        return payload


def cross_sectional_ic(alpha: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(alpha, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    a_c = a - np.mean(a)
    t_c = t - np.mean(t)
    denom = float(np.sqrt(np.sum(a_c * a_c) * np.sum(t_c * t_c)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(a_c * t_c) / denom)


def cross_sectional_rank_ic(alpha: np.ndarray, y: np.ndarray) -> float:
    return cross_sectional_ic(rankdata(alpha), rankdata(y))


def evaluate_predictions(
    alphas: Sequence[np.ndarray],
    ys: Sequence[np.ndarray],
    weights: Optional[Sequence[np.ndarray]] = None,
) -> EvaluationSummary:
    """汇总各交易日的 IC / RankIC 及 CMM 权重按 lag 的均值。"""
    paired_ic: List[float] = []
    paired_ric: List[float] = []
    for alpha, y in zip(alphas, ys):
        a = np.asarray(alpha, dtype=np.float64)
        t = np.asarray(y, dtype=np.float64)
        keep = np.isfinite(a) & np.isfinite(t)
        if int(keep.sum()) < 2:
            continue
        paired_ic.append(cross_sectional_ic(a[keep], t[keep]))
        paired_ric.append(cross_sectional_rank_ic(a[keep], t[keep]))
    ic_arr = np.array(paired_ic, dtype=np.float64)
    ric_arr = np.array(paired_ric, dtype=np.float64)
    n_days = int(len(ic_arr))
    if n_days == 0:
        mean_ic = icir = ic_win = float("nan")
        mean_ric = ricir = ric_win = float("nan")
    else:
        mean_ic = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr, ddof=1)) if n_days > 1 else 0.0
        icir = mean_ic / ic_std if ic_std > 1e-12 else 0.0
        ic_win = float(np.mean(ic_arr > 0))

        mean_ric = float(np.mean(ric_arr))
        ric_std = float(np.std(ric_arr, ddof=1)) if n_days > 1 else 0.0
        ricir = mean_ric / ric_std if ric_std > 1e-12 else 0.0
        ric_win = float(np.mean(ric_arr > 0))

    mean_w: Optional[np.ndarray] = None
    mean_abs_w: Optional[np.ndarray] = None
    if weights is not None:
        mean_w = np.mean(np.stack([np.mean(w, axis=0) for w in weights], axis=0), axis=0)
        mean_abs_w = np.mean(
            np.stack([np.mean(np.abs(w), axis=0) for w in weights], axis=0), axis=0
        )

    return EvaluationSummary(
        n_days=n_days,
        mean_ic=mean_ic,
        icir=icir,
        ic_win_rate=ic_win,
        mean_rank_ic=mean_ric,
        rank_icir=ricir,
        rank_ic_win_rate=ric_win,
        mean_weight_by_lag=mean_w,
        mean_abs_weight_by_lag=mean_abs_w,
    )
