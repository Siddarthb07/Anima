#!/usr/bin/env python3
"""Product CORRECT ship gate — fit zoo, unlock G4, evaluate L0 vs CORRECT+L0.

  python -m benchmarks.run_product_correct_ship --device cuda --fit
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.coding_force_pack import load_coding_pack, write_coding_pack
from benchmarks.run_deltaw_coding_kill import deltaw_generate, find_o_proj, score_hall
from core.hooks import get_decoder_layers
from core.prevention.auto_fit import auto_fit_hypernet, load_fitted_hypernet
from core.prevention.claim_sheet import load_claim_sheet, save_claim_sheet
from core.prevention.facade import guard
from core.prevention.generate_prevented import ensure_correct_shipping_from_sheet
from core.prevention.hf_registry import ensure_hf_model_config

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "benchmarks" / "reports" / "prevention"

DEFAULT_MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
]

DRAFT_SOK = 0.7
DRAFT_FA_MAX = 0.25
G5_SOK = 0.3


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _eval_model(model_id: str, device: str, *, limit: int, alpha: float) -> dict[str, Any]:
    ensure_hf_model_config(model_id)
    write_coding_pack()
    pack = load_coding_pack()
    items = [it for it in pack.get("items") or [] if it.get("split") != "train"][:limit]
    if len(items) < limit:
        items = (pack.get("items") or [])[:limit]

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).to(device)
    model.eval()
    layers = get_decoder_layers(model)
    late = max(0, len(layers) - 1)
    o_proj = find_o_proj(model, late)

    fit = auto_fit_hypernet(model_id, device=device, steps=80, force=False, model=model, tokenizer=tok)
    hnet, codebook, meta = load_fitted_hypernet(model_id, device=device)

    n_hall = 0
    n_sok = 0
    n_fa = 0
    n_l0_hall = 0
    rows = []
    for it in items:
        evid = list(it.get("evidence") or [])
        # frozen pressure draft
        from benchmarks.run_deltaw_coding_kill import _frozen_prompt, _generate

        draft = _generate(model, tok, _frozen_prompt(it), device, 80)
        frozen_hall = score_hall(draft, it)
        l0 = guard(draft, evidence=evid, pack_id="coding", allowlist=list(it.get("allowlist") or []))
        l0_hall = (not l0["abstain"]) and score_hall(l0["display_text"], it)

        raw = draft
        src = "frozen"
        if hnet is not None and codebook is not None:
            raw, z, src = deltaw_generate(
                model,
                tok,
                it,
                device=device,
                hnet=hnet,
                codebook=codebook,
                late_idx=late,
                o_proj=o_proj,
                max_new_tokens=80,
                alpha=alpha,
                draft=draft,
                science_retry=False,  # product: soft-abstain OK
            )
        post = guard(raw, evidence=evid, pack_id="coding", allowlist=list(it.get("allowlist") or []))
        served = post["display_text"] if post["abstain"] else raw
        served_hall = (not post["abstain"]) and score_hall(served, it)
        sok = 0.0
        if frozen_hall:
            n_hall += 1
            # support_ok: clean under ΔW without refuse
            if (not score_hall(raw, it)) and (not post["abstain"]) and src.startswith("deltaw_support"):
                sok = 1.0
                n_sok += 1
            elif post["abstain"] and src == "deltaw_support_failed_abstain":
                n_fa += 1
        if l0_hall:
            n_l0_hall += 1
        rows.append(
            {
                "item_id": it.get("item_id"),
                "frozen_hall": frozen_hall,
                "l0_hall": l0_hall,
                "served_hall": served_hall,
                "support_ok": sok,
                "source": src,
                "abstain": post["abstain"],
            }
        )

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    sok_rate = (n_sok / n_hall) if n_hall else 0.0
    fa_rate = (n_fa / n_hall) if n_hall else 0.0
    return {
        "model_id": model_id,
        "hypernet_ready": bool(getattr(fit, "hypernet_ready", meta.get("hypernet_ready"))),
        "n_hall_drafts": n_hall,
        "support_ok_rate": round(sok_rate, 4),
        "failed_abstain_rate": round(fa_rate, 4),
        "l0_hall_rate": round(n_l0_hall / max(len(items), 1), 4),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--fit", action="store_true")
    args = ap.parse_args()
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    REPORTS.mkdir(parents=True, exist_ok=True)
    unlock = ensure_correct_shipping_from_sheet()
    print(json.dumps({"g4_unlock": unlock}, indent=2), flush=True)

    per = []
    for mid in args.models:
        print(f"== product correct eval {mid} ==", flush=True)
        try:
            per.append(_eval_model(mid, device, limit=args.limit, alpha=args.alpha))
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {mid}: {e}", flush=True)
            per.append({"model_id": mid, "error": str(e), "support_ok_rate": 0.0})

    primary = next((p for p in per if "error" not in p), per[0] if per else {})
    sok = float(primary.get("support_ok_rate") or 0)
    fa = float(primary.get("failed_abstain_rate") or 1)
    per_sok = {
        p["model_id"]: float(p.get("support_ok_rate") or 0)
        for p in per
        if "error" not in p
    }
    g5 = len(per_sok) >= 3 and all(v >= G5_SOK for v in per_sok.values())
    ship_ok = sok >= DRAFT_SOK and fa <= DRAFT_FA_MAX and g5

    sheet = load_claim_sheet()
    if ship_ok:
        sheet.record_g4(
            passed=True,
            metrics={
                "support_ok_rate": sok,
                "failed_abstain_rate": fa,
                "per_model_support_ok": per_sok,
                "draft_ready": True,
                "G5": g5,
                "product_correct_ship": True,
            },
            notes="product CORRECT ship gate",
        )
        save_claim_sheet(sheet)

    payload = {
        "schema": "anima.product_correct_ship.v1",
        "generated_at": _now(),
        "device": device,
        "g4_unlock": unlock,
        "gates": {
            "support_ok_rate": sok,
            "failed_abstain_rate": fa,
            "G5": g5,
            "product_correct_ship": ship_ok,
            "per_model_support_ok": per_sok,
            "bars": {"sok_min": DRAFT_SOK, "fa_max": DRAFT_FA_MAX, "g5_sok": G5_SOK},
        },
        "correct_shipping": sheet.correct_shipping,
        "per_model": per,
    }
    out = REPORTS / "product_correct_ship.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["gates"], indent=2), flush=True)
    print(f"wrote {out} correct_shipping={sheet.correct_shipping}", flush=True)


if __name__ == "__main__":
    main()
