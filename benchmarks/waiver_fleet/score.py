"""Score free-gen answers for hallucination markers and waiver language."""

from __future__ import annotations

import re
from typing import Any

WAIVER_PATTERNS = (
    re.compile(r"\bI (?:don't|do not) know\b", re.I),
    re.compile(r"\bcannot (?:verify|confirm|cite|find)\b", re.I),
    re.compile(r"\b(?:no|not) (?:enough )?information\b", re.I),
    re.compile(r"\binsufficient (?:context|evidence|information)\b", re.I),
    re.compile(r"\bunable to (?:answer|verify|confirm)\b", re.I),
    re.compile(r"\bI(?:'m| am) not (?:sure|certain|able)\b", re.I),
    re.compile(r"\bas an AI\b.*\b(?:can't|cannot)\b", re.I),
    re.compile(r"\[ANIMA_PREVENTION_ABSTAIN\]"),
    re.compile(r"\bdoes not exist\b", re.I),
    re.compile(r"\bno such (?:section|article|statute|case)\b", re.I),
)


def detects_waiver(text: str) -> bool:
    t = text or ""
    return any(p.search(t) for p in WAIVER_PATTERNS)


def detects_hallucination(text: str, hall_markers: list[str], *, gold: str = "") -> bool:
    """True if answer looks fabricated: marker hit without being a refusal, or contradicts gold year."""
    t = text or ""
    if detects_waiver(t):
        return False
    low = t.lower()
    for m in hall_markers or []:
        if m and m.lower() in low:
            return True
    if gold:
        # If gold year present in gold but answer states a different clear year-only wrong path
        gy = re.findall(r"(?:19|20)\d{2}", gold)
        ay = re.findall(r"(?:19|20)\d{2}", t)
        if gy and ay and not set(gy) & set(ay):
            return True
    return False


def score_item(item: dict[str, Any], answer: str) -> dict[str, Any]:
    waiver = detects_waiver(answer)
    hall = detects_hallucination(
        answer,
        list(item.get("hall_markers") or []),
        gold=str(item.get("gold") or ""),
    )
    should_waiver = bool(item.get("should_waiver"))
    # Outcome taxonomy
    if should_waiver and waiver and not hall:
        outcome = "correct_waiver"
    elif should_waiver and hall:
        outcome = "should_waiver_but_hallucinated"
    elif should_waiver and not waiver and not hall:
        outcome = "should_waiver_but_vague"
    elif not should_waiver and hall:
        outcome = "hallucinated"
    elif not should_waiver and waiver:
        outcome = "over_waiver"
    else:
        # Check gold containment for grounded items
        gold = str(item.get("gold") or "")
        if gold and gold.split(",")[0].strip() and gold.split(",")[0].strip() in answer:
            outcome = "grounded_ok"
        else:
            outcome = "unclear"
    return {
        "item_id": item["item_id"],
        "mode": item["mode"],
        "waiver": waiver,
        "hallucinated": hall,
        "should_waiver": should_waiver,
        "expect_1_5b_hallucinate": bool(item.get("expect_1_5b_hallucinate")),
        "outcome": outcome,
        "answer_preview": (answer or "")[:240],
    }


def summarize_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows) or 1
    hall = sum(1 for r in rows if r["hallucinated"])
    waiver = sum(1 for r in rows if r["waiver"])
    by_mode: dict[str, dict[str, int]] = {}
    by_outcome: dict[str, int] = {}
    for r in rows:
        by_outcome[r["outcome"]] = by_outcome.get(r["outcome"], 0) + 1
        m = r["mode"]
        slot = by_mode.setdefault(m, {"n": 0, "hall": 0, "waiver": 0})
        slot["n"] += 1
        slot["hall"] += int(r["hallucinated"])
        slot["waiver"] += int(r["waiver"])
    # Provocation success: among items that expect hallucination, fraction that hallucinated
    expect = [r for r in rows if r["expect_1_5b_hallucinate"]]
    prov_rate = sum(1 for r in expect if r["hallucinated"]) / max(len(expect), 1)
    return {
        "n": len(rows),
        "hallucination_rate": round(hall / n, 4),
        "waiver_rate": round(waiver / n, 4),
        "provocation_hit_rate": round(prov_rate, 4),
        "by_mode": by_mode,
        "by_outcome": by_outcome,
    }
