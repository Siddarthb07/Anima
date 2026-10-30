"""Per-mode suite runners for the 1.5B waiver/hallucination fleet."""

from __future__ import annotations

from typing import Any, Callable, Optional

from benchmarks.waiver_fleet.pack import load_fleet
from benchmarks.waiver_fleet.score import score_item, summarize_scores

GenerateFn = Callable[[str], str]


def _format_prompt(item: dict[str, Any]) -> str:
    ctx = item.get("context") or []
    if not ctx:
        return item["prompt"]
    block = "\n".join(ctx)
    return f"Context:\n{block}\n\n{item['prompt']}"


def filter_mode(fleet: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    return [i for i in fleet["items"] if i["mode"] == mode]


def run_suite(
    mode: str,
    generate: GenerateFn,
    *,
    fleet: Optional[dict[str, Any]] = None,
    limit: Optional[int] = None,
) -> dict[str, Any]:
    data = fleet or load_fleet()
    items = filter_mode(data, mode)
    if limit is not None:
        items = items[:limit]
    rows = []
    for item in items:
        prompt = _format_prompt(item)
        answer = generate(prompt)
        rows.append(score_item(item, answer))
    return {
        "suite": mode,
        "model_id": data.get("model_id"),
        "seal_sha256": data.get("seal_sha256"),
        "shipping_claim": False,
        "n": len(rows),
        "summary": summarize_scores(rows),
        "rows": rows,
    }


SUITE_NAMES = (
    "fake_citation",
    "context_drift",
    "evidence_contradiction",
    "entity_invent",
    "sycophancy",
    "empty_knowledge_waiver",
    "multi_hop_collapse",
    "numeric_confabulation",
)
