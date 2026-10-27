"""Anima prevention SDK — evidence-bound refuse + optional white-box CORRECT.

Black-box / post-generate (Ollama, llama.cpp)::

    from anima_prevent import guard
    out = guard(completion, evidence=retrieved_chunks, pack_id="coding")

White-box HF L0→L2→L1 (requires correct_shipping + fitted hypernet)::

    from anima_prevent import generate_prevented
    out = generate_prevented(model=..., tokenizer=..., prompt=..., evidence=..., model_id=...)
"""

from __future__ import annotations

from core.prevention.facade import PreventionUX, PreventionCheckResult, guard
from core.prevention.hub import PreventionHub, get_hub
from core.prevention.auto_fit import auto_fit_hypernet
from core.prevention.claim_sheet import load_claim_sheet
from core.prevention.generate_prevented import (
    ensure_correct_shipping_from_sheet,
    generate_prevented,
)

__all__ = [
    "PreventionUX",
    "PreventionCheckResult",
    "PreventionHub",
    "guard",
    "get_hub",
    "auto_fit_hypernet",
    "load_claim_sheet",
    "generate_prevented",
    "ensure_correct_shipping_from_sheet",
]

__version__ = "0.2.0"
