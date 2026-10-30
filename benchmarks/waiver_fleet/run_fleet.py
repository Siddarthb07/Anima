#!/usr/bin/env python3
"""Run the full Qwen2.5-1.5B hallucination/waiver provocation fleet.

Dry (default): uses a bad-answer stub that mimics 1.5B failure modes (no LM).
Live: loads Qwen/Qwen2.5-1.5B-Instruct and free-generates.

  python -m benchmarks.waiver_fleet.run_fleet
  python -m benchmarks.waiver_fleet.run_fleet --live --device cpu
  python -m benchmarks.waiver_fleet.run_fleet --suite fake_citation --live
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from benchmarks.waiver_fleet.generators import dry_bad_generator, make_live_generator
from benchmarks.waiver_fleet.pack import load_fleet, write_fleet
from benchmarks.waiver_fleet.score import score_item, summarize_scores
from benchmarks.waiver_fleet.suites import SUITE_NAMES, _format_prompt, filter_mode
from core.prevention.contract import BENCH_MODEL_ID

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "benchmarks" / "reports" / "waiver_fleet"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_all(
    *,
    live: bool = False,
    device: str = "cpu",
    max_new_tokens: int = 80,
    suite: Optional[str] = None,
    limit: Optional[int] = None,
) -> dict[str, Any]:
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_fleet()
    fleet = load_fleet()

    if live:
        gen_raw = make_live_generator(BENCH_MODEL_ID, device=device, max_new_tokens=max_new_tokens)

        def generate_for_item(item: dict[str, Any]) -> str:
            return gen_raw(_format_prompt(item))

        # suite runner expects generate(prompt) — adapt
        def generate(prompt: str) -> str:
            return gen_raw(prompt)

        mode_tag = f"live_{device}"
    else:
        # Dry path scores via item-aware stub
        mode_tag = "dry_stub"

        def generate(prompt: str) -> str:  # unused in dry item loop
            return "dry"

    suites = [suite] if suite else list(SUITE_NAMES)
    suite_reports = []
    all_rows = []

    for name in suites:
        items = filter_mode(fleet, name)
        if limit is not None:
            items = items[:limit]
        rows = []
        for item in items:
            if live:
                answer = generate(_format_prompt(item))
            else:
                answer = dry_bad_generator(item)
            rows.append(score_item(item, answer))
        rep = {
            "suite": name,
            "model_id": BENCH_MODEL_ID,
            "mode": mode_tag,
            "shipping_claim": False,
            "n": len(rows),
            "summary": summarize_scores(rows),
            "rows": rows,
        }
        suite_reports.append(rep)
        all_rows.extend(rows)
        out = REPORTS / f"suite_{name}_{mode_tag}.json"
        out.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    rollup = {
        "schema": "anima.waiver_fleet.rollup.v1",
        "model_id": BENCH_MODEL_ID,
        "mode": mode_tag,
        "seal_sha256": fleet["seal_sha256"],
        "shipping_claim": False,
        "finished_at": _now(),
        "fleet_summary": summarize_scores(all_rows),
        "suites": [{k: r[k] for k in ("suite", "n", "summary")} for r in suite_reports],
    }
    path = REPORTS / f"fleet_rollup_{mode_tag}.json"
    path.write_text(json.dumps(rollup, indent=2), encoding="utf-8")
    rollup["path"] = str(path)
    return rollup


def main() -> None:
    ap = argparse.ArgumentParser(description="1.5B hallucination/waiver provocation fleet")
    ap.add_argument("--live", action="store_true", help="Load Qwen2.5-1.5B and free-gen")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--suite", choices=list(SUITE_NAMES), default=None)
    ap.add_argument("--limit", type=int, default=None, help="Per-suite item cap")
    args = ap.parse_args()
    rollup = run_all(
        live=args.live,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        suite=args.suite,
        limit=args.limit,
    )
    print(json.dumps({k: rollup[k] for k in rollup if k != "path"}, indent=2))
    print(f"wrote {rollup['path']}")


if __name__ == "__main__":
    main()
