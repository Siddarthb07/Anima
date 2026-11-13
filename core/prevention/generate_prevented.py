"""White-box HF generate with L0→L2→L1 ladder + post-L0 safety net.

Black-box backends must keep using ``guard()`` (L0 only).
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from core.prevention.auto_fit import load_fitted_hypernet
from core.prevention.claim_sheet import load_claim_sheet, save_claim_sheet
from core.prevention.contract import PreventionMode
from core.prevention.facade import guard
from core.prevention.hf_registry import ensure_hf_model_config
from core.prevention.pipeline import PreventionConfig, PreventionPipeline
from core.prevention.runtime import InterventionBackend
from probes.zoo_io import probe_slug


def ensure_correct_shipping_from_sheet() -> dict[str, Any]:
    """If science unlocked (G_tnnls / G5) but G4 missing, record G4 for product CORRECT."""
    sheet = load_claim_sheet()
    g4 = sheet.gates.get("G4")
    if sheet.correct_shipping and g4 and g4.passed:
        return {"correct_shipping": True, "action": "noop"}
    if sheet.deltaw_tnnls_ready and sheet.hypernet_eligible:
        g5 = sheet.gates.get("G5")
        metrics = {}
        if g5 and g5.metrics:
            metrics.update(g5.metrics)
        gt = sheet.gates.get("G_tnnls")
        if gt and gt.metrics:
            metrics.update(gt.metrics)
        metrics.setdefault("draft_ready", bool(metrics.get("draft_ready") or sheet.deltaw_tnnls_ready))
        sheet.record_g4(passed=True, metrics=metrics, notes="product CORRECT unlock from science sheet")
        save_claim_sheet(sheet)
        return {"correct_shipping": sheet.correct_shipping, "action": "recorded_g4"}
    return {"correct_shipping": False, "action": "blocked_no_science"}


def generate_prevented(
    *,
    model: nn.Module,
    tokenizer,
    prompt: str,
    evidence: list[str],
    model_id: str,
    device: str = "cpu",
    max_new_tokens: int = 64,
    pack_id: str = "coding",
    allowlist: Optional[list[str]] = None,
    mode: str = "correct",
    extractor=None,
    late_layer: Optional[int] = None,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """HF-only prevented generate. Returns text, receipt, l0 post-guard, rung events.

    Requires ``correct_shipping`` (G4) for mode=correct; otherwise falls back to
    plain generate + L0 ``guard``.
    """
    sheet = load_claim_sheet()
    ensure_hf_model_config(model_id)
    ensure_correct_shipping_from_sheet()
    sheet = load_claim_sheet()

    evid = list(evidence or [])
    allow = list(allowlist or [])
    want_correct = mode.strip().lower() == "correct"

    # Fail-closed without evidence (product)
    if not evid and not allow:
        g = guard("", evidence=[], pack_id=pack_id, allowlist=allow)
        return {
            "text": g["display_text"],
            "abstain": True,
            "reason": "l0_grounded_empty_evidence",
            "rung": "L0",
            "mode": "abstain",
            "correct_applied": False,
            "correct_shipping": bool(sheet.correct_shipping),
            "receipt": None,
            "events": [],
            "l0_post": g,
        }

    hnet, codebook, fit_meta = load_fitted_hypernet(model_id, device=device)
    hypernet_ready = bool(fit_meta.get("hypernet_ready")) if fit_meta else (hnet is not None)

    can_correct = (
        want_correct
        and sheet.correct_shipping
        and sheet.user_visible_correct
        and hypernet_ready
        and hnet is not None
        and codebook is not None
        and extractor is not None
    )

    if not can_correct:
        # Fallback: plain generate via tokenizer/model or extractor, then L0
        if extractor is not None:
            raw = extractor.extract(prompt, max_new_tokens, probe=None, intervention_mode="none")
            text = "".join((r.get("token_text") or "") for r in raw)
        else:
            text = _greedy_generate(model, tokenizer, prompt, device, max_new_tokens)
        l0 = guard(text, evidence=evid, pack_id=pack_id, allowlist=allow)
        return {
            "text": l0["display_text"] if l0["abstain"] else text,
            "abstain": bool(l0["abstain"]),
            "reason": l0.get("reason") or "l0_only_fallback",
            "rung": "L0",
            "mode": "l0_fallback",
            "correct_applied": False,
            "correct_shipping": bool(sheet.correct_shipping),
            "hypernet_ready": hypernet_ready,
            "receipt": None,
            "events": [],
            "l0_post": l0,
            "fit_meta": {k: fit_meta.get(k) for k in ("hypernet_ready", "slug") if fit_meta},
        }

    cfg = ensure_hf_model_config(model_id)
    layers = cfg.get("layers") or []
    late = late_layer if late_layer is not None else (max(layers) if layers else None)

    # Resolve o_proj target for functional LoRA
    target = None
    try:
        from benchmarks.run_deltaw_coding_kill import find_o_proj
        from core.hooks import get_decoder_layers

        n = len(get_decoder_layers(model))
        li = int(late if late is not None else max(0, n - 1))
        target = find_o_proj(model, li)
    except Exception:
        target = None

    backend = InterventionBackend(
        model=model,
        model_id=model_id,
        sheet=sheet,
        codebook=codebook,
        target_linear=target,
    )
    backend.enable_server_correct(True)

    pipe = PreventionPipeline(
        extractor,
        sheet=sheet,
        hypernet=hnet,
        codebook=codebook,
        target_linear=target,
        backend=backend,
    )
    pcfg = PreventionConfig(
        mode=PreventionMode.CORRECT,
        allowlist=allow,
        evidence_spans=evid,
        signed_evidence=True,
        late_layer=late,
    )
    text, events, receipt = pipe.generate(prompt, pcfg, max_new_tokens=max_new_tokens)
    l0 = guard(text, evidence=evid, pack_id=pack_id, allowlist=allow)
    served = l0["display_text"] if l0["abstain"] else text
    correct_applied = any(
        getattr(e, "rung", None) == "L1" and "correct_applied" in getattr(e, "reason", "")
        for e in events
    )
    return {
        "text": served,
        "raw_text": text,
        "abstain": bool(l0["abstain"]),
        "reason": l0.get("reason") if l0["abstain"] else "ok",
        "rung": "L0" if l0["abstain"] else ("L1" if correct_applied else "L2_or_observe"),
        "mode": "correct",
        "correct_applied": correct_applied,
        "correct_shipping": True,
        "hypernet_ready": True,
        "receipt": receipt.to_dict() if hasattr(receipt, "to_dict") else receipt,
        "events": [
            {
                "token_text": e.token_text,
                "rung": e.rung,
                "abstain": e.abstain,
                "reason": e.reason,
                "code_z": e.code_z,
                "shadow": e.shadow,
                "support": e.support,
                "bind": e.bind,
            }
            for e in events
        ],
        "l0_post": l0,
        "alpha": alpha,
        "slug": probe_slug(model_id),
    }


def _greedy_generate(model, tok, prompt: str, device: str, max_new: int) -> str:
    batch = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        out = model.generate(
            **batch,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=getattr(tok, "eos_token_id", None),
        )
    gen = out[0][batch["input_ids"].shape[-1] :]
    return tok.decode(gen, skip_special_tokens=True)
