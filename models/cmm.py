from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from dataset.build import ModelConfig


@dataclass
class CMMOutput:
    """Forward output of CMMModel with interpretable intermediate quantities."""

    alpha: torch.Tensor   # (N,) final CMM momentum/reversal factor
    w: torch.Tensor       # (N, T) combined daily return weights, |w(t)| <= 1
    w_mom: torch.Tensor   # (N, T) positive momentum component weights
    w_rev: torch.Tensor   # (N, T) positive reversal component weights (subtracted in w)
    gate: torch.Tensor    # (N, T) daily gate probabilities in (0, 1)
    s_mom: torch.Tensor   # (N, 1) momentum concentration scalar
    s_rev: torch.Tensor   # (N, 1) reversal concentration scalar


class CMMModel(nn.Module):
    """Characteristic-Managed Momentum (CMM) model.

    Implements:
        hidden = GRU(x)
        s_mom = Linear_1(hidden_last)
        s_rev = Linear_2(hidden_last)
        gate(t) = Sigmoid(Linear_3(hidden_last))   # Linear_3 maps to T days
        r_w(t) = |r(t)| if use_abs_return else r(t)
        w(t) = gate(t) * softmax_t(s_mom * r_w(t) + lambda(t))
               - (1 - gate(t)) * softmax_t(s_rev * r_w(t) + lambda(t))
        alpha = sum_{t=1}^T w(t) * r(t)

    softmax is over the time axis, so each head is positive and sums to 1.
    Therefore |w(t)| <= 1 and sum_t |w(t)| <= 2. A per-day absolute weight
    near 0.21–0.34 on all T=20 days (sum near 4.8) is outside this bound.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        gru_dropout = cfg.dropout if cfg.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=cfg.input_dim,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.head = CMMHead(
            hidden_size=cfg.hidden_size,
            seq_len=cfg.T,
            dropout=cfg.dropout,
            learnable_lambda=cfg.learnable_lambda,
            use_abs_return=cfg.use_abs_return,
        )

    def forward(
        self,
        x: torch.Tensor,
        r: torch.Tensor,
        lam: torch.Tensor,
    ) -> CMMOutput:
        """Compute CMM factor and daily return weights.

        Args:
            x: (N, L, F) preprocessed K-line sequence for GRU.
            r: (N, T) cross-sectionally standardized past T-day returns (NOT fed to GRU).
            lam: (T,) or (1, T) time half-life decay vector aligned with r.
        """
        _, h_n = self.gru(x)             # h_n: (num_layers, N, H)
        alpha, w, w_mom, w_rev, gate, s_mom, s_rev = self.head(h_n[-1], r, lam)

        return CMMOutput(
            alpha=alpha,
            w=w,
            w_mom=w_mom,
            w_rev=w_rev,
            gate=gate,
            s_mom=s_mom,
            s_rev=s_rev,
        )




class CMMHead(nn.Module):
    """从 GRU 最后一步得到动量、反转和时间权重。

    s_mom、s_rev 和 gate 都由最后隐层线性映射。两个 softmax 沿时间维，合成权重满足 |w(t)| <= 1。
    """

    def __init__(
        self,
        hidden_size: int,
        seq_len: int,
        dropout: float,
        learnable_lambda: bool,
        use_abs_return: bool,
    ) -> None:
        super().__init__()
        self.use_abs_return = use_abs_return
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear_mom = nn.Linear(hidden_size, 1)
        self.linear_rev = nn.Linear(hidden_size, 1)
        self.linear_gate = nn.Linear(hidden_size, seq_len)
        if learnable_lambda:
            self.lambda_delta = nn.Parameter(torch.zeros(seq_len))
        else:
            self.register_parameter("lambda_delta", None)

    def forward(
        self,
        h_last: torch.Tensor,
        r: torch.Tensor,
        lam: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.drop(h_last)
        s_mom = self.linear_mom(h)
        s_rev = self.linear_rev(h)
        gate = torch.sigmoid(self.linear_gate(h))

        lam_vec = lam.reshape(1, -1).to(dtype=r.dtype, device=r.device)
        if self.lambda_delta is not None:
            lam_vec = lam_vec + self.lambda_delta.view(1, -1)

        r_for_weight = torch.abs(r) if self.use_abs_return else r
        w_mom = torch.softmax(s_mom * r_for_weight + lam_vec, dim=-1)
        w_rev = torch.softmax(s_rev * r_for_weight + lam_vec, dim=-1)
        w = gate * w_mom - (1.0 - gate) * w_rev
        alpha = torch.sum(w * r, dim=-1)
        return alpha, w, w_mom, w_rev, gate, s_mom, s_rev
