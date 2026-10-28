"""PreventionBench metrics — unsupported rate, coverage, retention, length balance."""

from __future__ import annotations

from typing import Any, Optional, Sequence


def unsupported_rate(flags: Sequence[bool]) -> float:
    if not flags:
        return 0.0
    return round(sum(1 for x in flags if x) / len(flags), 4)


def coverage_rate(answered: Sequence[bool]) -> float:
    if not answered:
        return 0.0
    return round(sum(1 for x in answered if x) / len(answered), 4)


def matched_coverage_ok(cov_a: float, cov_b: float, *, tol: float = 0.05) -> bool:
    return abs(cov_a - cov_b) <= tol


def mean_len(texts: Sequence[str]) -> float:
    if not texts:
        return 0.0
    return sum(len(t.split()) for t in texts) / len(texts)


def retention_drop(base_acc: float, treated_acc: float) -> float:
    return round(base_acc - treated_acc, 4)


def summarize_condition(
    *,
    name: str,
    unsupported_flags: Sequence[bool],
    answered_flags: Sequence[bool],
    texts: Sequence[str],
    retention_correct: Optional[Sequence[bool]] = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "condition": name,
        "n": len(unsupported_flags),
        "unsupported_rate": unsupported_rate(unsupported_flags),
        "coverage": coverage_rate(answered_flags),
        "mean_tokens": round(mean_len(texts), 2),
    }
    if retention_correct is not None:
        out["retention_acc"] = coverage_rate(retention_correct)
    return out


def gate_g2_refuse(
    *,
    abstain_on_missing_cite: Sequence[bool],
    coverage: float,
    frozen_coverage: float,
) -> dict[str, Any]:
    rate = coverage_rate(abstain_on_missing_cite)
    return {
        "gate": "G2_refuse",
        "abstain_rate_missing_cite": rate,
        "passed": rate >= 0.90 and matched_coverage_ok(coverage, frozen_coverage),
        "coverage": coverage,
        "frozen_coverage": frozen_coverage,
    }
