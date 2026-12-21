from __future__ import annotations

import torch
import torch.nn as nn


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
