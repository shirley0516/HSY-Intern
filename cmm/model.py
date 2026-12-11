from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from cmm.config import ModelConfig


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
        s_mom = Linear_1(hidden)
        s_rev = Linear_2(hidden)
        gate(t) = Sigmoid(Linear_3(hidden))
        w(t) = gate(t) * sigma(s_mom * r(t) + lambda(t))
               - (1 - gate(t)) * sigma(s_rev * r(t) + lambda(t))
        alpha = sum_{t=1}^T w(t) * r(t)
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
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

        self.linear_mom = nn.Linear(cfg.hidden_size, 1)
        self.linear_rev = nn.Linear(cfg.hidden_size, 1)

        if cfg.gate_mode == "last_step":
            self.linear_gate = nn.Linear(cfg.hidden_size, cfg.T)
        elif cfg.gate_mode == "per_step":
            self.linear_gate = nn.Linear(cfg.hidden_size, 1)
        else:
            raise ValueError(f"Unsupported gate_mode: {cfg.gate_mode}")

        if cfg.learnable_lambda:
            self.lambda_delta = nn.Parameter(torch.zeros(cfg.T))
        else:
            self.register_parameter("lambda_delta", None)

    def _activate(self, logits: torch.Tensor) -> torch.Tensor:
        if self.cfg.weight_act == "softmax":
            return torch.softmax(logits, dim=-1)
        if self.cfg.weight_act == "sigmoid":
            return torch.sigmoid(logits)
        raise ValueError(f"Unsupported weight_act: {self.cfg.weight_act}")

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
        out, h_n = self.gru(x)           # out: (N, L, H), h_n: (num_layers, N, H)
        h_last = self.drop(h_n[-1])      # (N, H)

        s_mom = self.linear_mom(h_last)  # (N, 1)
        s_rev = self.linear_rev(h_last)  # (N, 1)

        if self.cfg.gate_mode == "last_step":
            gate = torch.sigmoid(self.linear_gate(h_last))  # (N, T)
        else:  # per_step
            if out.shape[1] != self.cfg.T:
                raise ValueError(
                    f"gate_mode='per_step' requires L == T ({self.cfg.T}), got L={out.shape[1]}"
                )
            gate = torch.sigmoid(self.linear_gate(self.drop(out))).squeeze(-1)  # (N, T)

        lam_vec = lam.reshape(1, -1).to(dtype=r.dtype, device=r.device)
        if self.lambda_delta is not None:
            lam_vec = lam_vec + self.lambda_delta.view(1, -1)

        r_for_weight = torch.abs(r) if self.cfg.use_abs_return else r

        w_mom = self._activate(s_mom * r_for_weight + lam_vec)  # (N, T)
        w_rev = self._activate(s_rev * r_for_weight + lam_vec)  # (N, T)

        w = gate * w_mom - (1.0 - gate) * w_rev                 # (N, T), |w| <= 1
        alpha = torch.sum(w * r, dim=-1)                        # (N,)

        return CMMOutput(
            alpha=alpha,
            w=w,
            w_mom=w_mom,
            w_rev=w_rev,
            gate=gate,
            s_mom=s_mom,
            s_rev=s_rev,
        )
