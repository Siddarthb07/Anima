"""Shadow ΔW / hypernet z logging for generate — no weight apply until G4 enable."""

from __future__ import annotations

from typing import Any, Optional

from core.prevention.auto_fit import load_fitted_hypernet
from core.prevention.claim_sheet import load_claim_sheet
from core.prevention.contract import Z_ABSTAIN, Z_SUPPORT


def shadow_hypernet_z(
    model_id: str,
    *,
    completion: str,
    evidence: Optional[list[str]] = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """
    If claim-sheet hypernet_eligible and a zoo fit exists, select z on (completion, evidence).
    Never applies ΔW. Product path must still run L0 after this.
    """
    sheet = load_claim_sheet()
    out: dict[str, Any] = {
        "eligible": bool(sheet.hypernet_eligible),
        "logged": False,
        "shipping_claim": bool(sheet.shipping_claim),
        "user_visible_correct": False,
    }
    if not sheet.hypernet_eligible:
        out["note"] = "hypernet_eligible=false"
        return out
    hnet, codebook, meta = load_fitted_hypernet(model_id, device=device)
    if hnet is None:
        out["note"] = "no_zoo_fit"
        return out
    # Without live hidden encode on the host model, log eligibility + preferred action only.
    # Full h/e encode happens in PreventionPipeline when wired with extractor.
    preferred = "abstain_if_trap_else_support"
    out.update(
        {
            "logged": True,
            "late_layer": meta.get("late_layer"),
            "preferred_policy": preferred,
            "z_support": Z_SUPPORT,
            "z_abstain": Z_ABSTAIN,
            "note": "shadow only — apply_code blocked until enable_server_correct after G4",
            "completion_chars": len(completion or ""),
            "n_evidence": len(evidence or []),
            "codebook_loaded": codebook is not None,
        }
    )
    return out
