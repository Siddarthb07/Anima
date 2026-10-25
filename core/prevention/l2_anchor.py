"""L2: request-scoped context anchor bank + bind score (cosine v1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class AnchorBank:
    """Frozen keys from early context (system / user facts / signed chunks)."""

    keys: Optional[torch.Tensor] = None  # [N, D] or [D]
    texts: list[str] = field(default_factory=list)
    request_id: str = ""
    reinject_count: int = 0
    last_reinject_cue: str = ""

    def clear(self) -> None:
        self.keys = None
        self.texts.clear()
        self.reinject_count = 0
        self.last_reinject_cue = ""

    def set_from_hidden(self, h: torch.Tensor, texts: Optional[list[str]] = None) -> None:
        """h: [T, D] or [D] — store mean-pooled early anchor."""
        if h.dim() == 1:
            key = h.detach().float().cpu()
        elif h.dim() == 2:
            key = h.detach().float().mean(dim=0).cpu()
        else:
            key = h.detach().float().reshape(-1, h.shape[-1]).mean(dim=0).cpu()
        self.keys = key
        if texts:
            self.texts = list(texts)

    def bind_score(self, h_t: torch.Tensor) -> float:
        """Cosine similarity of current hidden to frozen anchor. 1 = bound, 0 = drifted."""
        if self.keys is None:
            return 1.0
        cur = h_t.detach().float().reshape(-1)
        if cur.numel() != self.keys.numel():
            # Dim mismatch — treat as unbound rather than crash.
            return 0.0
        a = F.normalize(cur.unsqueeze(0), dim=-1)
        b = F.normalize(self.keys.reshape(-1).unsqueeze(0), dim=-1)
        return float((a * b).sum().clamp(-1.0, 1.0).item())

    def reinject_cue(self, *, max_chars: int = 320) -> str:
        """Grounded regenerate cue from pinned evidence texts (no weight edit)."""
        if not self.texts:
            return ""
        blob = " ".join(t.strip() for t in self.texts if t and t.strip())
        cue = (
            "\n[L2 re-anchor] Use ONLY these evidence facts; do not invent APIs or entities:\n"
            + blob[:max_chars]
            + "\n"
        )
        self.last_reinject_cue = cue
        self.reinject_count += 1
        return cue

    def reanchor_from_hidden(self, h: torch.Tensor) -> float:
        """Refresh keys toward current h blended with prior anchor; return new bind."""
        if h is None:
            return self.bind_score(torch.zeros(1))
        cur = h.detach().float().reshape(-1).cpu()
        if self.keys is None or self.keys.numel() != cur.numel():
            self.keys = cur
            return 1.0
        # Pull anchor halfway toward current state after reinject (stabilize bind).
        self.keys = 0.5 * self.keys.reshape(-1) + 0.5 * cur
        return self.bind_score(h)


def confident_drift(bind: float, entropy: float, *, bind_floor: float = 0.35, entropy_ceil: float = 2.5) -> bool:
    """Drift = bind collapsed while model still looks confident (low entropy)."""
    return bind < bind_floor and entropy <= entropy_ceil


def apply_l2_rebind(
    anchor: AnchorBank,
    h: torch.Tensor,
    *,
    entropy: float,
    bind: Optional[float] = None,
) -> dict:
    """If confident drift, reinject evidence cue + reanchor. Skip L1 when bind restored.

    Returns dict: fired, cue, bind_before, bind_after, skip_l1.
    """
    b0 = float(bind if bind is not None else anchor.bind_score(h))
    out = {
        "fired": False,
        "cue": "",
        "bind_before": b0,
        "bind_after": b0,
        "skip_l1": False,
        "reason": "",
    }
    if not confident_drift(b0, entropy):
        return out
    cue = anchor.reinject_cue()
    b1 = anchor.reanchor_from_hidden(h)
    out.update(
        {
            "fired": True,
            "cue": cue,
            "bind_after": b1,
            "skip_l1": b1 >= 0.35,
            "reason": "context_bind_collapse_reanchor",
        }
    )
    return out
