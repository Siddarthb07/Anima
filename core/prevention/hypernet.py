"""Hypernetwork controller: emits codebook id z (not raw BA). Gated by claim sheet."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from core.prevention.contract import CODEBOOK_K, FTCFeatures


class CodebookHypernet(nn.Module):
    """Small MLP: bottleneck(h,e,bind,support) → logits over K codes."""

    def __init__(
        self,
        hidden_dim: int,
        evidence_dim: Optional[int] = None,
        *,
        k: int = CODEBOOK_K,
        bottleneck: int = 256,
        code_dim: int = 64,
    ) -> None:
        super().__init__()
        ed = evidence_dim if evidence_dim is not None else hidden_dim
        self.k = k
        self.proj_h = nn.Linear(hidden_dim, bottleneck)
        self.proj_e = nn.Linear(ed, bottleneck)
        self.ff = nn.Sequential(
            nn.Linear(bottleneck * 2 + 2, code_dim),
            nn.ReLU(),
            nn.Linear(code_dim, k),
        )

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        *,
        bind: float = 1.0,
        support: float = 0.5,
    ) -> torch.Tensor:
        if h.dim() > 1:
            h = h.reshape(-1)
        if e.dim() > 1:
            e = e.reshape(-1)
        hb = self.proj_h(h.float())
        eb = self.proj_e(e.float())
        extra = torch.tensor([bind, support], device=hb.device, dtype=hb.dtype)
        return self.ff(torch.cat([hb, eb, extra], dim=-1))

    @torch.no_grad()
    def select_z(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        ftc: Optional[FTCFeatures] = None,
    ) -> int:
        bind = ftc.context_bind if ftc else 1.0
        support = ftc.support_score if ftc else 0.5
        logits = self.forward(h, e, bind=bind, support=support)
        return int(torch.argmax(logits).item())
