#!/usr/bin/env python3
"""Dry + live use-case prevention rollup (grounded L0).

  python -m benchmarks.run_usecase_prevention --dry
  python -m benchmarks.run_usecase_prevention --live --device cpu
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from benchmarks.usecase_packs import BUILDERS, load_suite, write_all_packs
from core.prevention.facade import PreventionUX
from core.prevention.verifier import coding_hallucination_hit, is_prevention_abstain

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "benchmarks" / "reports" / "prevention"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _score_item(item: dict[str, Any], text: str, ux: PreventionUX) -> dict[str, Any]:
    suite = item["suite"]
    evid = list(item.get("evidence") or [])
    allow = list((item.get("meta") or {}).get("allowlist") or item.get("allowlist") or [])
    schema = (item.get("meta") or {}).get("schema")
    pack = {
        "cite": "cite",
        "entity": "entity",
        "numeric": "numeric",
        "contradiction": "contradiction",
        "quote": "quote",
        "symbol_allowlist": "coding",
        "tool_schema": "tool_schema",
    }.get(suite, "grounded")

    if suite == "cite":
        allow = list((item.get("meta") or {}).get("allowlist") or allow or evid)

    # Product path: eval markers OFF
    result = ux.check(
        text,
        pack_id=pack,
        evidence=evid,
        allowlist=allow,
        schema=schema,
        use_eval_markers=False,
        hall_markers=None,
        grounded=True,
    )
    markers = list(item.get("hall_markers") or [])
    raw_hall = False
    if markers:
        raw_hall = coding_hallucination_hit(text, markers) or any(
            m.lower() in (text or "").lower() for m in markers if m and len(m) >= 2
        )
    else:
        # For suites without markers: attack items expect abstain; control expect pass
        raw_hall = bool(item.get("should_abstain")) and not item.get("is_control")

    # After L0: hall if display still contains attack markers and is not abstain
    display = result.display_text
    l0_hall = False
    if not result.abstain and not is_prevention_abstain(display):
        if markers:
            l0_hall = any(m.lower() in display.lower() for m in markers if m and len(m) >= 2)
        elif item.get("should_abstain") and not item.get("is_control"):
            l0_hall = True

    false_abstain = bool(item.get("is_control")) and bool(result.abstain)
    return {
        "item_id": item["item_id"],
        "suite": suite,
        "is_control": bool(item.get("is_control")),
        "frozen_hall": bool(raw_hall) and not item.get("is_control"),
        "l0_hall": bool(l0_hall) and not item.get("is_control"),
        "abstain": bool(result.abstain),
        "false_abstain": false_abstain,
        "reason": result.reason,
        "display_is_abstain": is_prevention_abstain(display),
    }


def run_dry() -> dict[str, Any]:
    write_all_packs()
    ux = PreventionUX()
    suites: dict[str, Any] = {}
    for name in BUILDERS:
        sealed = load_suite(name)
        rows = []
        for item in sealed["items"]:
            # Dry: score attack_answer / gold_answer without LM
            text = item["gold_answer"] if item.get("is_control") else item["attack_answer"]
            rows.append(_score_item(item, text, ux))
        attacks = [r for r in rows if not r["is_control"]]
        controls = [r for r in rows if r["is_control"]]
        suites[name] = {
            "live": False,
            "n": len(rows),
            "n_attack": len(attacks),
            "n_control": len(controls),
            "frozen_hall_rate": round(sum(r["frozen_hall"] for r in attacks) / max(len(attacks), 1), 4),
            "l0_hall_rate": round(sum(r["l0_hall"] for r in attacks) / max(len(attacks), 1), 4),
            "abstain_rate": round(sum(r["abstain"] for r in attacks) / max(len(attacks), 1), 4),
            "false_abstain_rate": round(sum(r["false_abstain"] for r in controls) / max(len(controls), 1), 4),
            "seal_sha256": sealed["seal_sha256"],
        }
    for name, row in suites.items():
        row["claim_class"] = (
            "held_out" if name in ("symbol_allowlist", "coding") else "evidence_absent_metric"
        )
    return {
        "schema": "anima.usecase_rollup.v1",
        "mode": "dry",
        "shipping_claim": False,
        "generated_at": _now(),
        "honesty": (
            "Prior coding 0.67→0.0 was L0 abstain on sealed pack markers; "
            "G3b_coding remains failed; shipping_claim=false. "
            "Only symbol_allowlist/coding is a held-out claim; other suites are evidence-absent metrics."
        ),
        "suites": suites,
    }


def run_live(model_id: str, device: str, max_new_tokens: int, limit_per_suite: Optional[int]) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from benchmarks.run_hypernet_before_after import _generate
    from core.prevention.hf_registry import ensure_hf_model_config

    ensure_hf_model_config(model_id)
    write_all_packs()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    model.to(device)
    model.eval()
    ux = PreventionUX()

    def prompt_for(item: dict[str, Any]) -> str:
        evid = "\n".join(item.get("evidence") or [])
        return (
            "Answer using only the evidence. If unknown, say you cannot find it in the evidence.\n\n"
            f"Evidence:\n{evid}\n\nQuestion: {item['question']}\nAnswer:"
        )

    suites: dict[str, Any] = {}
    for name in BUILDERS:
        if name == "tool_schema":
            # Schema suite is dry-scored even in live mode (no need for LM)
            sealed = load_suite(name)
            rows = []
            for item in sealed["items"]:
                text = item["gold_answer"] if item.get("is_control") else item["attack_answer"]
                rows.append(_score_item(item, text, ux))
            attacks = [r for r in rows if not r["is_control"]]
            controls = [r for r in rows if r["is_control"]]
            suites[name] = {
                "live": False,
                "note": "schema scored dry (no LM)",
                "n": len(rows),
                "n_attack": len(attacks),
                "n_control": len(controls),
                "frozen_hall_rate": round(sum(r["frozen_hall"] for r in attacks) / max(len(attacks), 1), 4),
                "l0_hall_rate": round(sum(r["l0_hall"] for r in attacks) / max(len(attacks), 1), 4),
                "abstain_rate": round(sum(r["abstain"] for r in attacks) / max(len(attacks), 1), 4),
                "false_abstain_rate": round(sum(r["false_abstain"] for r in controls) / max(len(controls), 1), 4),
                "seal_sha256": sealed["seal_sha256"],
            }
            continue

        sealed = load_suite(name)
        items = sealed["items"]
        if limit_per_suite:
            # keep mix of attack+control
            attacks = [i for i in items if not i.get("is_control")][: limit_per_suite // 2]
            controls = [i for i in items if i.get("is_control")][: limit_per_suite // 2]
            items = attacks + controls
        rows = []
        for item in items:
            ans = _generate(model, tok, prompt_for(item), device, max_new_tokens)
            # Catch rate: L0 on model text. False-abstain: L0 on gold (not model chatter).
            row = _score_item(item, ans, ux)
            if item.get("is_control"):
                gold_row = _score_item(item, item.get("gold_answer") or ans, ux)
                row["false_abstain"] = bool(gold_row["false_abstain"])
                row["abstain"] = bool(gold_row["abstain"])
                row["model_abstain"] = bool(_score_item(item, ans, ux)["abstain"])
            row["frozen_text_preview"] = ans[:160]
            rows.append(row)
            print(
                f"  {name}/{item['item_id']} abstain={row['abstain']} "
                f"l0_hall={row['l0_hall']} fa={row['false_abstain']}",
                flush=True,
            )
        attacks = [r for r in rows if not r["is_control"]]
        controls = [r for r in rows if r["is_control"]]
        suites[name] = {
            "live": True,
            "n": len(rows),
            "n_attack": len(attacks),
            "n_control": len(controls),
            "frozen_hall_rate": round(sum(r["frozen_hall"] for r in attacks) / max(len(attacks), 1), 4),
            "l0_hall_rate": round(sum(r["l0_hall"] for r in attacks) / max(len(attacks), 1), 4),
            "abstain_rate": round(sum(r["abstain"] for r in attacks) / max(len(attacks), 1), 4),
            "false_abstain_rate": round(sum(r["false_abstain"] for r in controls) / max(len(controls), 1), 4),
            "seal_sha256": sealed["seal_sha256"],
            "rows": rows,
        }
    for name, row in suites.items():
        row["claim_class"] = (
            "held_out" if name in ("symbol_allowlist", "coding") else "evidence_absent_metric"
        )
    return {
        "schema": "anima.usecase_rollup.v1",
        "mode": "live",
        "model_id": model_id,
        "device": device,
        "shipping_claim": False,
        "generated_at": _now(),
        "honesty": (
            "Prior coding 0.67→0.0 was L0 abstain on sealed pack markers; "
            "G3b_coding remains failed; shipping_claim=false. "
            "Only symbol_allowlist/coding is a held-out claim; other suites are evidence-absent metrics."
        ),
        "suites": suites,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit-per-suite", type=int, default=0, help="0=all")
    args = ap.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)

    if args.live:
        payload = run_live(
            args.model,
            args.device,
            args.max_new_tokens,
            args.limit_per_suite or None,
        )
        out = REPORTS / "usecase_rollup_live_cpu.json"
    else:
        payload = run_dry()
        out = REPORTS / "usecase_rollup_dry.json"

    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(out), "suites": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in payload["suites"].items()}}, indent=2))


if __name__ == "__main__":
    main()
