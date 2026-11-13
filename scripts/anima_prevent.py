#!/usr/bin/env python3
"""CLI: anima prevent check — evidence-bound display_text for local LLM users.

  python scripts/anima_prevent.py check --text "..." --evidence-file evid.txt
  python -m scripts.anima_prevent check --text "..." --evidence "Founded in 2019"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as script from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.prevention.facade import PreventionUX


def cmd_check(args: argparse.Namespace) -> int:
    evid: list[str] = []
    if args.evidence_file:
        evid.extend(Path(args.evidence_file).read_text(encoding="utf-8").splitlines())
    if args.evidence:
        evid.extend(args.evidence)
    allow = list(args.allow or [])
    schema = None
    if args.schema_file:
        schema = json.loads(Path(args.schema_file).read_text(encoding="utf-8"))

    result = PreventionUX().check(
        args.text,
        pack_id=args.pack,
        evidence=evid,
        allowlist=allow,
        schema=schema,
        use_eval_markers=False,
        grounded=not args.ungrounded,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 1 if result.abstain and args.fail_on_abstain else 0


def main() -> None:
    ap = argparse.ArgumentParser(prog="anima-prevent", description="Anima prevention check (shipping_claim=false)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="Check completion text against evidence")
    c.add_argument("--text", required=True)
    c.add_argument("--evidence", action="append", default=[])
    c.add_argument("--evidence-file")
    c.add_argument("--allow", action="append", default=[])
    c.add_argument("--pack", default="grounded", help="grounded|coding|cite|numeric|entity|quote|tool_schema")
    c.add_argument("--schema-file")
    c.add_argument("--ungrounded", action="store_true", help="Allow empty evidence (not recommended)")
    c.add_argument("--fail-on-abstain", action="store_true")
    args = ap.parse_args()
    if args.cmd == "check":
        raise SystemExit(cmd_check(args))


if __name__ == "__main__":
    main()
