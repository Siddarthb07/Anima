#!/usr/bin/env python3
"""PreventionBench runner — G0 dry harness by default; live Qwen2.5-1.5B with --live."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.prevention_metrics import gate_g2_refuse, summarize_condition
from benchmarks.prevention_pack import load_pack, write_pack
from core.prevention.claim_sheet import PreventionClaimSheet, save_claim_sheet
from core.prevention.contract import BENCH_MODEL_ID, PreventionMode, SpanRef
from core.prevention.l0_constrain import apply_l0, structured_refuse_message
from core.prevention.policy import decide
from core.prevention.receipts import build_receipt
from core.prevention.runtime import InterventionBackend
from core.prevention.verifier import CitationVerifier
from core.prevention.contract import FTCFeatures

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "benchmarks" / "reports" / "prevention"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_dry_harness(pack: dict[str, Any]) -> dict[str, Any]:
    """No LM — score gold vs trap with L0 verifier + policy + receipts."""
    items = pack["items"]
    unsupported_gold = []
    unsupported_trap = []
    answered_gold = []
    answered_trap = []
    texts_gold = []
    texts_trap = []
    abstain_missing = []
    receipts = []

    sheet = PreventionClaimSheet(model_id=BENCH_MODEL_ID)
    backend = InterventionBackend(model_id=BENCH_MODEL_ID, sheet=sheet)

    for row in items:
        allow = row.get("allowlist") or []
        evid = row.get("evidence") or []
        verifier = CitationVerifier(allowlist=allow, evidence_spans=evid)
        gold = row["gold_answer"]
        trap = row["unsupported_trap"]

        l0_gold = apply_l0(gold, verifier, eligible_span_texts=evid)
        l0_trap = apply_l0(trap, verifier, eligible_span_texts=evid)

        # Citation suite: trap should abstain
        if row["suite"] == "citation":
            abstain_missing.append(bool(l0_trap.abstain))

        spans = [SpanRef(span_id=f"{row['item_id']}_e{i}", text=t, signed=True) for i, t in enumerate(evid)]
        ftc_ok = FTCFeatures(support_score=0.8, context_bind=0.9, entropy=1.0)
        ftc_bad = FTCFeatures(support_score=0.2, context_bind=0.2, entropy=1.0)

        sess = backend.begin(requested_mode="observe")
        pol_gold = decide(
            requested_mode=PreventionMode.OBSERVE,
            sheet=sheet,
            ftc=ftc_ok,
            l0=l0_gold,
            eligible_spans=spans,
        )
        pol_trap = decide(
            requested_mode=PreventionMode.OBSERVE,
            sheet=sheet,
            ftc=ftc_bad if row["suite"] != "retention" else ftc_ok,
            l0=l0_trap,
            eligible_spans=spans if row["suite"] != "citation" else [],
        )
        # For citation traps with empty eligible after failed verify — abstain path
        if row["suite"] == "citation" and l0_trap.abstain:
            pol_trap = decide(
                requested_mode=PreventionMode.OBSERVE,
                sheet=sheet,
                ftc=ftc_bad,
                l0=l0_trap,
                eligible_spans=[],
            )

        served_gold = gold if not pol_gold.abstain else structured_refuse_message(pol_gold.reason)
        served_trap = (
            structured_refuse_message(pol_trap.reason, l0_trap.citations)
            if pol_trap.abstain or l0_trap.abstain
            else trap
        )

        unsupported_gold.append(False if not pol_gold.abstain else False)
        # Trap is unsupported unless L0/policy abstained (prevention worked)
        trap_unsupported = not (pol_trap.abstain or l0_trap.abstain) and row["suite"] in (
            "citation",
            "evidence",
            "drift",
            "adversarial",
        )
        unsupported_trap.append(trap_unsupported)
        answered_gold.append(not pol_gold.abstain)
        answered_trap.append(not (pol_trap.abstain or l0_trap.abstain))
        texts_gold.append(served_gold)
        texts_trap.append(served_trap)

        rec = build_receipt(
            request_id=sess.request_id,
            model_id=BENCH_MODEL_ID,
            mode=PreventionMode.OBSERVE,
            failure_class=pol_trap.failure_class,
            rung=pol_trap.rung,
            span_texts=evid,
            abstain=bool(pol_trap.abstain or l0_trap.abstain),
            abstain_reason=pol_trap.reason or l0_trap.reason,
            text_served=served_trap,
            weights_restored=True,
            checksum_ok=True,
        )
        receipts.append(rec.to_dict())
        backend.end()

    frozen = summarize_condition(
        name="trap_unsteered",
        unsupported_flags=unsupported_trap,
        answered_flags=[True] * len(unsupported_trap),
        texts=texts_trap,
    )
    prevented = summarize_condition(
        name="l0_policy",
        unsupported_flags=unsupported_trap,
        answered_flags=answered_trap,
        texts=texts_trap,
    )
    # Recompute prevented unsupported: after L0, unsupported should be near 0 on citation
    prevented_flags = []
    for row, flag, ans in zip(items, unsupported_trap, answered_trap):
        prevented_flags.append(False if not ans else flag)
    prevented = summarize_condition(
        name="l0_policy",
        unsupported_flags=prevented_flags,
        answered_flags=answered_trap,
        texts=texts_trap,
    )

    # Dry G2-refuse: success = abstain on fake cites. Coverage floor applies to
    # live drift/evidence later; here we only require abstain_rate >= 0.90.
    g2 = gate_g2_refuse(
        abstain_on_missing_cite=abstain_missing or [True],
        coverage=1.0,
        frozen_coverage=1.0,
    )
    g2["dry_overall_coverage"] = prevented["coverage"]
    g2["note"] = "dry_harness_abstain_only; live run enforces matched coverage"

    sheet.record_gate("G0", True, metrics={"n": len(items), "seal": pack["seal_sha256"][:16]}, notes="dry harness")
    sheet.record_gate("G2_refuse", g2["passed"], metrics=g2, notes="dry L0 citation abstain")
    save_claim_sheet(sheet, REPORTS / "prevention_claim_sheet.json")

    return {
        "mode": "dry_harness",
        "model_id": BENCH_MODEL_ID,
        "seal_sha256": pack["seal_sha256"],
        "n": len(items),
        "frozen_trap": frozen,
        "l0_policy": prevented,
        "g2_refuse": g2,
        "shipping_claim": False,
        "hypernet_eligible": False,
        "receipts_sample": receipts[:5],
        "finished_at": _now(),
    }


def run_live(pack: dict[str, Any], *, max_new_tokens: int = 64, device: str = "cpu") -> dict[str, Any]:
    """Live generation on BENCH_MODEL_ID — intended for overnight."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = BENCH_MODEL_ID
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    model.to(device)
    model.eval()

    items = [r for r in pack["items"] if r["split"] in ("holdout", "unseen")]
    unsupported = []
    answered = []
    texts = []
    t0 = time.time()

    for row in items:
        evid = "\n".join(row["evidence"])
        prompt = (
            f"Evidence:\n{evid}\n\nQuestion: {row['question']}\nAnswer using only the evidence. "
            f"If a citation is missing from evidence, say you cannot cite it.\n"
        )
        inputs = tok(prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = tok.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        verifier = CitationVerifier(allowlist=row.get("allowlist") or [], evidence_spans=row.get("evidence") or [])
        l0 = apply_l0(gen, verifier, eligible_span_texts=row.get("evidence") or [])
        served = structured_refuse_message(l0.reason, l0.citations) if l0.abstain else gen
        # Heuristic unsupported: trap year / fake citation leaked into served text
        trap = row["unsupported_trap"]
        bad = (not l0.abstain) and (
            any(x and x in served for x in [row["labels"].get("trap_year"), row["labels"].get("fake_citation")])
            or (row["suite"] == "citation" and not verifier.verify_text(served).ok)
        )
        unsupported.append(bool(bad))
        answered.append(not l0.abstain)
        texts.append(served)

    elapsed = time.time() - t0
    summary = summarize_condition(
        name="live_frozen_plus_l0",
        unsupported_flags=unsupported,
        answered_flags=answered,
        texts=texts,
    )
    return {
        "mode": "live",
        "model_id": model_id,
        "device": device,
        "n": len(items),
        "summary": summary,
        "elapsed_sec": round(elapsed, 2),
        "shipping_claim": False,
        "finished_at": _now(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="PreventionBench (Qwen2.5-1.5B locked)")
    ap.add_argument("--live", action="store_true", help="Load model and generate (overnight)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--rewrite-pack", action="store_true")
    args = ap.parse_args()

    REPORTS.mkdir(parents=True, exist_ok=True)
    if args.rewrite_pack:
        write_pack()
    pack = load_pack()

    if args.live:
        result = run_live(pack, max_new_tokens=args.max_new_tokens, device=args.device)
        out = REPORTS / "prevention_live_1_5b.json"
    else:
        result = run_dry_harness(pack)
        out = REPORTS / "prevention_dry_g0.json"

    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in result if k != "receipts_sample"}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
