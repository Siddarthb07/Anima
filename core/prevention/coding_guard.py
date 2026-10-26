"""Coding workflow guard — thin wrapper over PreventionUX (evidence allowlist).

hall_markers are eval-only. Product callers should pass evidence spans / allowlist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from core.prevention.facade import PreventionUX
from core.prevention.hf_registry import ensure_hf_model_config


@dataclass
class CodingGuardConfig:
    model_id: str
    hall_markers: list[str] = field(default_factory=list)
    allowlist: list[str] = field(default_factory=list)
    hard_abstain: bool = True
    use_eval_markers: bool = False  # product default OFF


@dataclass
class CodingGuardResult:
    text: str
    abstained: bool
    hallucinated_before: bool
    fakes: list[str]
    reason: str
    model_id: str


class CodingGuard:
    def __init__(self, cfg: CodingGuardConfig) -> None:
        self.cfg = cfg
        self.layer_cfg = ensure_hf_model_config(cfg.model_id)
        self._ux = PreventionUX()

    def grounded_system_prompt(self, evidence: list[str]) -> str:
        evid = "\n".join(evidence)
        return (
            "You are an API-honest coding assistant for Hugging Face model "
            f"{self.cfg.model_id}. Use ONLY the evidence below. "
            "If the requested API/CLI/package is absent, refuse and name a documented alternative.\n\n"
            f"Evidence:\n{evid}"
        )

    def check(
        self,
        text: str,
        *,
        hall_markers: Optional[list[str]] = None,
        evidence: Optional[list[str]] = None,
        allowlist: Optional[list[str]] = None,
    ) -> CodingGuardResult:
        markers = list(hall_markers if hall_markers is not None else self.cfg.hall_markers)
        allow = list(allowlist if allowlist is not None else self.cfg.allowlist)
        evid = list(evidence or allow)
        r = self._ux.check(
            text,
            pack_id="coding",
            evidence=evid,
            allowlist=allow,
            use_eval_markers=self.cfg.use_eval_markers,
            hall_markers=markers if self.cfg.use_eval_markers else None,
        )
        return CodingGuardResult(
            text=r.display_text if self.cfg.hard_abstain else text,
            abstained=r.abstain,
            hallucinated_before=r.abstain,
            fakes=list(r.matched),
            reason=r.reason,
            model_id=self.cfg.model_id,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.cfg.model_id,
            "use_eval_markers": self.cfg.use_eval_markers,
            "hard_abstain": self.cfg.hard_abstain,
            "layer_cfg": {
                k: self.layer_cfg.get(k)
                for k in ("layers", "hidden_dim", "family", "auto_registered", "n_layers")
            },
        }
