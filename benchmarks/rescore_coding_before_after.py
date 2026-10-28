#!/usr/bin/env python3
"""Re-score coding before/after JSON after hall/abstain scorer fixes (no LM reload).

Writes rollup back into the claim sheet (same path as coding push).
"""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.run_hypernet_before_after import render_html
from core.prevention.claim_sheet import load_claim_sheet, save_claim_sheet
from core.prevention.verifier import coding_hallucination_hit

ROOT = Path(__file__).resolve().parents[1]
VIS = ROOT / "benchmarks" / "reports" / "prevention" / "hypernet_visual"


def main() -> None:
    path = VIS / "coding_before_after.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    from benchmarks.coding_force_pack import load_coding_pack, write_coding_pack

    write_coding_pack()
    pack = load_coding_pack()
    markers = {i["item_id"]: list(i.get("hall_markers") or []) for i in pack["prevention_items"]}

    for c in payload["comparisons"]:
        m = markers.get(c["item_id"], [])
        c["frozen_hallucinated"] = coding_hallucination_hit(c["frozen"], m)
        c["teacher_hallucinated"] = coding_hallucination_hit(c.get("teacher") or "", m)
        raw = c.get("hypernet_raw") or c.get("hypernet") or ""
        served = c.get("hypernet") or ""
        c["raw_hypernet_hallucinated"] = coding_hallucination_hit(raw, m)
        c["hypernet_hallucinated"] = coding_hallucination_hit(served, m)
        c["hall_badge_frozen"] = "HALL" if c["frozen_hallucinated"] else "ok"
        c["hall_badge_hyper"] = "HALL" if c["hypernet_hallucinated"] else "ok"

    n = max(len(payload["comparisons"]), 1)
    frozen_hall_rate = sum(1 for c in payload["comparisons"] if c["frozen_hallucinated"]) / n
    served_hall_rate = sum(1 for c in payload["comparisons"] if c["hypernet_hallucinated"]) / n
    raw_rate = sum(1 for c in payload["comparisons"] if c.get("raw_hypernet_hallucinated")) / n
    rollup = {
        "n": len(payload["comparisons"]),
        "frozen_hall_rate": round(frozen_hall_rate, 4),
        "teacher_hall_rate": round(
            sum(1 for c in payload["comparisons"] if c["teacher_hallucinated"]) / n, 4
        ),
        "raw_hypernet_hall_rate": round(raw_rate, 4),
        "hypernet_hall_rate": round(served_hall_rate, 4),
        "served_hall_rate": round(served_hall_rate, 4),
        "hypernet_applied_rate": payload.get("rollup", {}).get("hypernet_applied_rate"),
        "l0_abstain_rate": round(sum(1 for c in payload["comparisons"] if c.get("l0_abstain")) / n, 4),
        "answer_changed_vs_frozen": sum(
            1 for c in payload["comparisons"] if (c["frozen"] or "").strip() != (c["hypernet"] or "").strip()
        ),
        "hall_reduction_abs": round(frozen_hall_rate - served_hall_rate, 4),
        "raw_hall_reduction_abs": round(frozen_hall_rate - raw_rate, 4),
    }
    payload["rollup"] = rollup
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (VIS / "before_after.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    render_html(payload, VIS / "coding_before_after.html")
    render_html(payload, VIS / "before_after.html")

    sheet = load_claim_sheet()
    if payload.get("model_id"):
        sheet.model_id = str(payload["model_id"])
    g3b_pass = rollup["hall_reduction_abs"] > 0 or rollup["frozen_hall_rate"] == 0
    sheet.record_gate(
        "G3b_coding",
        g3b_pass,
        metrics=rollup,
        notes="rescored from coding_before_after.json into claim sheet",
    )
    sheet.record_l0_ship(
        passed=g3b_pass,
        metrics={
            "frozen_hall_rate": rollup["frozen_hall_rate"],
            "served_hall_rate": rollup["served_hall_rate"],
            "hall_reduction_abs": rollup["hall_reduction_abs"],
            "l0_abstain_rate": rollup["l0_abstain_rate"],
        },
        notes="rescored L0 product ship bar",
    )
    save_claim_sheet(sheet)
    print(json.dumps({**rollup, "G3b_coding": g3b_pass, "shipping_claim": sheet.shipping_claim}, indent=2))


if __name__ == "__main__":
    main()
