from __future__ import annotations

import torch

from cmm.config import LossType


def neg_ic_loss(alpha: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative cross-sectional Pearson correlation (-IC) between alpha and y."""
    a_c = alpha - alpha.mean()
    t_c = y - y.mean()
    cov = torch.sum(a_c * t_c)
    denom = torch.sqrt(torch.sum(a_c * a_c) * torch.sum(t_c * t_c) + eps)
    return -cov / denom


def mse_loss(
    alpha: torch.Tensor,
    y: torch.Tensor,
    standardize_alpha: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Cross-sectional MSE loss.

    By default (`standardize_alpha=False`), computes raw MSE between `alpha` and
    the neutralized, cross-sectionally standardized label `y`, preserving scale
    constraints on `alpha`. When `standardize_alpha=True`, both `alpha` and `y`
    are z-score standardized on the same cross-section so MSE = 2 * (1 - IC),
    equivalent to `neg_ic_loss`.
    """
    a = alpha
    t = y
    if standardize_alpha:
        a = (a - a.mean()) / torch.sqrt(torch.var(a, unbiased=False) + eps)
        t = (t - t.mean()) / torch.sqrt(torch.var(t, unbiased=False) + eps)
    return torch.mean((a - t) ** 2)


def compute_loss(
    alpha: torch.Tensor,
    y: torch.Tensor,
    loss_type: LossType = "neg_ic",
    mse_standardize_alpha: bool = False,
) -> torch.Tensor:
    if loss_type == "neg_ic":
        return neg_ic_loss(alpha, y)
    if loss_type == "mse":
        return mse_loss(alpha, y, standardize_alpha=mse_standardize_alpha)
    raise ValueError(f"Unsupported loss_type: {loss_type}")
