"""Factual Trajectory Controller — support_score + context_bind (not AffectProbe composite)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from core.prevention.contract import FTCFeatures
from core.prevention.l2_anchor import AnchorBank


class SupportHead(nn.Module):
    """Linear P(supported | concat(h, e)). Separate from HallProbe / AffectProbe."""

    def __init__(self, hidden_dim: int, evidence_dim: Optional[int] = None):
        super().__init__()
        ed = evidence_dim if evidence_dim is not None else hidden_dim
        self.hidden_dim = hidden_dim
        self.evidence_dim = ed
        self.fc = nn.Linear(hidden_dim + ed, 1)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        if h.dim() > 1:
            h = h.reshape(-1)
        if e.dim() > 1:
            e = e.reshape(-1)
        x = torch.cat([h.float(), e.float()], dim=-1)
        return torch.sigmoid(self.fc(x)).squeeze(-1)


@dataclass
class FTCConfig:
    bind_floor: float = 0.35
    entropy_ceil: float = 2.5
    support_abstain: float = 0.35
    spec_version: str = "ftc_v1"


class FactualTrajectoryController:
    def __init__(
        self,
        support_head: Optional[SupportHead] = None,
        anchor: Optional[AnchorBank] = None,
        config: Optional[FTCConfig] = None,
    ) -> None:
        self.support_head = support_head
        self.anchor = anchor or AnchorBank()
        self.config = config or FTCConfig()

    @torch.no_grad()
    def features(
        self,
        h_t: torch.Tensor,
        e: Optional[torch.Tensor] = None,
        *,
        entropy: float = 0.0,
        origin_summary: float = 0.0,
    ) -> FTCFeatures:
        bind = self.anchor.bind_score(h_t)
        support = 0.5
        if self.support_head is not None and e is not None:
            self.support_head.eval()
            support = float(self.support_head(h_t, e).item())
        elif e is not None:
            # Untrained fallback: cosine(h, e) mapped to [0,1] — observe-only until G1.
            hf = h_t.detach().float().reshape(-1)
            ef = e.detach().float().reshape(-1)
            if hf.numel() == ef.numel() and hf.numel() > 0:
                cos = float(torch.nn.functional.cosine_similarity(hf.unsqueeze(0), ef.unsqueeze(0)).item())
                support = 0.5 * (cos + 1.0)
        return FTCFeatures(
            support_score=support,
            context_bind=bind,
            origin_summary=float(origin_summary),
            entropy=float(entropy),
            spec_version=self.config.spec_version,
        )
