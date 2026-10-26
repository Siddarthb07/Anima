"""Auditable LoRA codebook — K discrete adapters; hypernet selects z, does not emit BA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from core.prevention.contract import CODEBOOK_K, LORA_RANK


@dataclass
class CodeEntry:
    z: int
    A: torch.Tensor  # [rank, in_features]
    B: torch.Tensor  # [out_features, rank]

    def frobenius(self) -> float:
        return float((self.A.float().norm() * self.B.float().norm()).item())


class LoRACodebook(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        k: int = CODEBOOK_K,
        rank: int = LORA_RANK,
    ) -> None:
        super().__init__()
        self.k = k
        self.rank = rank
        self.in_features = in_features
        self.out_features = out_features
        # Store as parameters so they can be trained / loaded.
        self.A = nn.Parameter(torch.zeros(k, rank, in_features))
        self.B = nn.Parameter(torch.zeros(k, out_features, rank))
        nn.init.normal_(self.A, std=0.02)
        nn.init.zeros_(self.B)

    def get(self, z: int) -> CodeEntry:
        z = int(z) % self.k
        return CodeEntry(z=z, A=self.A[z], B=self.B[z])

    def delta(self, x: torch.Tensor, z: int, alpha: float = 1.0) -> torch.Tensor:
        """Functional residual: alpha * (x @ A.T) @ B.T  for last-dim features."""
        entry = self.get(z)
        a = entry.A.to(device=x.device, dtype=x.dtype)
        b = entry.B.to(device=x.device, dtype=x.dtype)
        # x: [..., in]
        mid = torch.matmul(x, a.transpose(0, 1))
        return float(alpha) * torch.matmul(mid, b.transpose(0, 1))
