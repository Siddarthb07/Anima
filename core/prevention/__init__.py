"""White-box hallucination prevention plane (L0 → L2 → L1 codebook hypernet).

Measurement (affect/guard) stays read-only. This package owns policy, actuators,
receipts, and the decode lease. Hypernet actuation stays gated by claim sheet flags.
"""

from __future__ import annotations

from core.prevention.claim_sheet import PreventionClaimSheet, load_claim_sheet, save_claim_sheet
from core.prevention.contract import (
    BENCH_MODEL_ID,
    KVState,
    PreventionMode,
    PolicyDecision,
    RegimeRecord,
)
from core.prevention.receipts import PreventionReceipt, build_receipt
from core.prevention.pipeline import PreventionConfig, PreventionPipeline
from core.prevention.runtime import PreventionSession, InterventionBackend
from core.prevention.coding_guard import CodingGuard, CodingGuardConfig, CodingGuardResult
from core.prevention.facade import PreventionUX, guard
from core.prevention.hf_registry import ensure_hf_model_config
from core.prevention.hub import PreventionHub, get_hub
from core.prevention.auto_fit import auto_fit_hypernet, load_fitted_hypernet

__all__ = [
    "BENCH_MODEL_ID",
    "CodingGuard",
    "CodingGuardConfig",
    "CodingGuardResult",
    "InterventionBackend",
    "KVState",
    "PreventionClaimSheet",
    "PreventionConfig",
    "PreventionHub",
    "PreventionMode",
    "PreventionPipeline",
    "PreventionReceipt",
    "PreventionSession",
    "PreventionUX",
    "PolicyDecision",
    "RegimeRecord",
    "auto_fit_hypernet",
    "build_receipt",
    "ensure_hf_model_config",
    "get_hub",
    "guard",
    "load_claim_sheet",
    "load_fitted_hypernet",
    "save_claim_sheet",
]
