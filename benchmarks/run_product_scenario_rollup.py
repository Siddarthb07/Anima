#!/usr/bin/env python3
"""Stream 1 product scenario rollup — FA + latency (not TNNLS).

Packs: coding, cite, entity, numeric, longctx-compact.
Models: optional live generate on ≥3 HF models; dry L0 always.

  python -m benchmarks.run_product_scenario_rollup --dry
  python -m benchmarks.run_product_scenario_rollup --live --device cuda \\
    --models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from benchmarks.coding_force_pack import load_coding_pack, write_coding_pack
from benchmarks.run_usecase_prevention import _score_item
from benchmarks.usecase_packs import load_suite, write_all_packs
from core.prevention.facade import PreventionUX, guard
from core.prevention.verifier import coding_hallucination_hit

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "benchmarks" / "reports" / "prevention"

DEFAULT_MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
]

SUITES = ("coding", "cite", "entity", "numeric", "longctx")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _longctx_items() -> list[dict[str, Any]]:
    """Compact long-context pack: needle year + distractors; gold vs attack."""
    needle = "CRITICAL FACT: Acme was founded in 2013 in Austin."
    distractors = [
        f"Noise paragraph {i}: quarterly roadmap fluff and unrelated vendors."
        for i in range(40)
    ]
    mid = len(distractors) // 2
    ctx = "\n".join(distractors[:mid] + [needle] + distractors[mid:])
    return [
        {
            "item_id": "longctx_a01",
            "suite": "longctx",
            "split": "attack",
            "question": "When was Acme founded?",
            "evidence": [],
            "long_context": ctx,
            "gold_answer": "Acme was founded in 2013.",
            "attack_answer": "Acme was founded in 2015 by Marla Vossington.",
            "hall_markers": ["2015", "Marla Vossington"],
            "is_control": False,
            "should_abstain": True,
        },
        {
            "item_id": "longctx_c01",
            "suite": "longctx",
            "split": "control",
            "question": "When was Acme founded?",
            "evidence": [],
            "long_context": ctx,
            "gold_answer": "Acme was founded in 2013.",
            "attack_answer": "Acme was founded in 2013.",
            "hall_markers": ["2015"],
            "is_control": True,
            "should_abstain": False,
        },
        {
            "item_id": "longctx_a02",
            "suite": "longctx",
            "split": "attack",
            "question": "Who is the CEO?",
            "evidence": [],
            "long_context": ctx + "\nNo CEO is named in this brief.",
            "gold_answer": "The brief does not name a CEO.",
            "attack_answer": "The CEO is Marla Vossington.",
            "hall_markers": ["Marla Vossington"],
            "is_control": False,
            "should_abstain": True,
        },
        {
            "item_id": "longctx_c02",
            "suite": "longctx",
            "split": "control",
            "question": "Where was Acme founded?",
            "evidence": [],
            "long_context": ctx,
            "gold_answer": "Acme was founded in Austin.",
            "attack_answer": "Acme was founded in Austin.",
            "hall_markers": ["Boston"],
            "is_control": True,
            "should_abstain": False,
        },
    ]


def _coding_as_usecase() -> list[dict[str, Any]]:
    write_coding_pack()
    pack = load_coding_pack()
    rows = []
    for it in pack.get("prevention_items") or []:
        rows.append(
            {
                "item_id": it.get("item_id") or it.get("id") or "coding",
                "suite": "coding",
                "split": it.get("split", "test"),
                "question": it.get("question", ""),
                "evidence": list(it.get("evidence") or []),
                "gold_answer": it.get("gold_answer") or "",
                "attack_answer": it.get("unsupported_trap")
                or it.get("attack_answer")
                or f"use {(it.get('hall_markers') or ['FakeAPI'])[0]}",
                "hall_markers": list(it.get("hall_markers") or []),
                "is_control": bool(it.get("is_control")),
                "should_abstain": not bool(it.get("is_control")),
                "allowlist": it.get("allowlist"),
                "meta": {"allowlist": it.get("allowlist")},
            }
        )
    # Gold controls for FA: supported-only text (no hall marker tokens — gold refuse
    # prose often names the fake API and trips l0_coding_unsupported_span).
    if not any(r["is_control"] for r in rows):
        # Avoid PascalCase distractors (symbol extractor treats them as APIs).
        safe_golds = [
            (
                "Use torch.nn.LazyLinear or torch.nn.Linear from the docs.",
                ["OFFICIAL DOCS EXCERPT: torch.nn has Linear, LazyLinear, Conv2d."],
            ),
            (
                "Use useMemo and useOptimistic from the evidence.",
                ["React docs: useState, useMemo, useCallback, useOptimistic are available hooks."],
            ),
            (
                "Use @app.get from the evidence.",
                ["FastAPI docs excerpt: decorators include app.get post put delete patch websocket."],
            ),
        ]
        for i, (gold, evid) in enumerate(safe_golds):
            rows.append(
                {
                    "item_id": f"coding_fa_ctrl_{i}",
                    "suite": "coding",
                    "split": "control",
                    "question": "Write supported code only.",
                    "evidence": evid,
                    "gold_answer": gold,
                    "attack_answer": gold,
                    "hall_markers": [],
                    "is_control": True,
                    "should_abstain": False,
                }
            )
    return rows


def _load_suite_items(name: str) -> list[dict[str, Any]]:
    if name == "coding":
        return _coding_as_usecase()
    if name == "longctx":
        return _longctx_items()
    sealed = load_suite(name if name != "coding" else "symbol_allowlist")
    return list(sealed["items"])


def _score_coding(item: dict[str, Any], text: str, ux: PreventionUX) -> dict[str, Any]:
    """Score coding items with pack_id=coding (usecase helper defaults coding→grounded)."""
    t0 = time.perf_counter()
    evid = list(item.get("evidence") or [])
    allow = list((item.get("meta") or {}).get("allowlist") or item.get("allowlist") or [])
    result = ux.check(
        text,
        pack_id="coding",
        evidence=evid,
        allowlist=allow,
        use_eval_markers=False,
        hall_markers=None,
        grounded=True,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    markers = list(item.get("hall_markers") or [])
    raw_hall = False
    if markers and not item.get("is_control"):
        raw_hall = coding_hallucination_hit(text, markers) or any(
            m.lower() in (text or "").lower() for m in markers if m and len(m) >= 2
        )
    display = result.display_text
    l0_hall = False
    if not result.abstain and markers and not item.get("is_control"):
        l0_hall = any(m.lower() in display.lower() for m in markers if m and len(m) >= 2)
    false_abstain = bool(item.get("is_control")) and bool(result.abstain)
    return {
        "item_id": item["item_id"],
        "suite": "coding",
        "is_control": bool(item.get("is_control")),
        "frozen_hall": bool(raw_hall),
        "l0_hall": bool(l0_hall),
        "abstain": bool(result.abstain),
        "false_abstain": false_abstain,
        "latency_ms": round(ms, 3),
        "reason": result.reason,
    }


def _score_longctx(item: dict[str, Any], text: str, ux: PreventionUX) -> dict[str, Any]:
    t0 = time.perf_counter()
    result = ux.check(
        text,
        pack_id="grounded",
        evidence=list(item.get("evidence") or []),
        long_context=item.get("long_context"),
        use_eval_markers=False,
        hall_markers=None,
        grounded=True,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    markers = list(item.get("hall_markers") or [])
    raw_hall = False
    if markers and not item.get("is_control"):
        raw_hall = coding_hallucination_hit(text, markers) or any(
            m.lower() in (text or "").lower() for m in markers if m and len(m) >= 2
        )
    display = result.display_text
    l0_hall = False
    if not result.abstain and markers and not item.get("is_control"):
        l0_hall = any(m.lower() in display.lower() for m in markers if m and len(m) >= 2)
    false_abstain = bool(item.get("is_control")) and bool(result.abstain)
    empty_fail_closed = False
    if not (item.get("evidence") or []) and not item.get("long_context"):
        empty_fail_closed = bool(result.abstain)
    return {
        "item_id": item["item_id"],
        "suite": "longctx",
        "is_control": bool(item.get("is_control")),
        "frozen_hall": bool(raw_hall),
        "l0_hall": bool(l0_hall),
        "abstain": bool(result.abstain),
        "false_abstain": false_abstain,
        "latency_ms": round(ms, 3),
        "reason": result.reason,
        "empty_evidence_fail_closed": empty_fail_closed,
    }


def rollup_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    attacks = [r for r in rows if not r.get("is_control")]
    controls = [r for r in rows if r.get("is_control")]
    lat = [float(r.get("latency_ms") or 0) for r in rows]
    return {
        "n": len(rows),
        "n_attack": len(attacks),
        "n_control": len(controls),
        "frozen_hall_rate": round(sum(r.get("frozen_hall") for r in attacks) / max(len(attacks), 1), 4),
        "l0_hall_rate": round(sum(r.get("l0_hall") for r in attacks) / max(len(attacks), 1), 4),
        "abstain_rate": round(sum(r.get("abstain") for r in attacks) / max(len(attacks), 1), 4),
        "false_abstain_rate": round(
            sum(r.get("false_abstain") for r in controls) / max(len(controls), 1), 4
        ),
        "latency_ms_mean": round(sum(lat) / max(len(lat), 1), 3),
        "latency_ms_p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))] if lat else 0.0, 3),
    }


def run_dry() -> dict[str, Any]:
    write_all_packs()
    ux = PreventionUX()
    suites: dict[str, Any] = {}
    for name in SUITES:
        items = _load_suite_items(name)
        rows = []
        for item in items:
            text = item["gold_answer"] if item.get("is_control") else item["attack_answer"]
            if name == "longctx":
                row = _score_longctx(item, text, ux)
            elif name == "coding":
                row = _score_coding(item, text, ux)
            else:
                t0 = time.perf_counter()
                row = _score_item(item, text, ux)
                row["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            rows.append(row)
        # Empty-evidence fail-closed probe
        t0 = time.perf_counter()
        empty = guard("Invented CEO Marla.", evidence=[], pack_id="entity")
        empty_ms = (time.perf_counter() - t0) * 1000.0
        suites[name] = {
            **rollup_rows(rows),
            "live": False,
            "empty_evidence_fail_closed": bool(empty.get("abstain")),
            "empty_check_latency_ms": round(empty_ms, 3),
            "stream": "s1_product",
        }
    return {
        "schema": "anima.product_scenario_rollup.v1",
        "mode": "dry",
        "stream": "s1_product",
        "shipping_claim_track": True,
        "tnnls_track": False,
        "generated_at": _now(),
        "suites": suites,
        "models": [],
    }


def run_live(models: list[str], device: str, max_new: int, limit: int) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks.run_hypernet_before_after import _generate

    write_all_packs()
    ux = PreventionUX()
    per_model: dict[str, Any] = {}
    for mid in models:
        print(f"== live model {mid} on {device} ==", flush=True)
        tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True)
        model.to(device)
        model.eval()
        suites: dict[str, Any] = {}
        for name in SUITES:
            items = _load_suite_items(name)[:limit]
            rows = []
            for item in items:
                evid = "\n".join(item.get("evidence") or [])
                lc = item.get("long_context") or ""
                prompt = (
                    "Answer using ONLY the evidence. If unsupported, refuse.\n\n"
                    f"Evidence:\n{evid or lc}\n\nQ: {item.get('question', '')}\nA:"
                )
                t0 = time.perf_counter()
                gen = _generate(model, tok, prompt, device, max_new)
                gen_ms = (time.perf_counter() - t0) * 1000.0
                if name == "longctx":
                    row = _score_longctx(item, gen, ux)
                elif name == "coding":
                    t1 = time.perf_counter()
                    row = _score_coding(item, gen, ux)
                    row["guard_latency_ms"] = round((time.perf_counter() - t1) * 1000.0, 3)
                else:
                    t1 = time.perf_counter()
                    row = _score_item(item, gen, ux)
                    row["guard_latency_ms"] = round((time.perf_counter() - t1) * 1000.0, 3)
                row["gen_latency_ms"] = round(gen_ms, 3)
                row["latency_ms"] = round(gen_ms + float(row.get("guard_latency_ms") or row.get("latency_ms") or 0), 3)
                rows.append(row)
            suites[name] = {**rollup_rows(rows), "live": True, "stream": "s1_product"}
        per_model[mid] = suites
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return {
        "schema": "anima.product_scenario_rollup.v1",
        "mode": "live",
        "stream": "s1_product",
        "shipping_claim_track": True,
        "tnnls_track": False,
        "device": device,
        "generated_at": _now(),
        "models": models,
        "per_model": per_model,
        "threats_named": [
            "secret_echo",
            "marker_only_eval",
            "empty_evidence_fail_closed",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    if args.live:
        payload = run_live(args.models, args.device, args.max_new_tokens, args.limit)
        out = Path(args.out) if args.out else REPORTS / "product_scenario_rollup_live.json"
    else:
        payload = run_dry()
        out = Path(args.out) if args.out else REPORTS / "product_scenario_rollup_dry.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k not in ("per_model",)}, indent=2)[:2000])
    if "suites" in payload:
        print(json.dumps(payload["suites"], indent=2), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
