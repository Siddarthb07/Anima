"""L0: citation / fake-API copy-or-abstain. Hypernet must not invent cites or APIs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from core.prevention.verifier import (
    CitationVerifier,
    VerifyResult,
    coding_hallucination_hit,
    extract_coding_fakes,
)


@dataclass
class L0Decision:
    allow_continue: bool
    abstain: bool
    reason: str
    citations: list[str]
    verify: VerifyResult
    pack_id: str = "cite"


def apply_l0(
    candidate_text: str,
    verifier: CitationVerifier,
    *,
    eligible_span_texts: Optional[list[str]] = None,
) -> L0Decision:
    """
    If candidate introduces citation-like spans:
      - allow only when each cite exists on allowlist AND appears in eligible evidence spans
      - otherwise abstain (no fluent substitute)
    """
    eligible = list(eligible_span_texts or verifier.evidence_spans)
    bound = CitationVerifier(allowlist=verifier.allowlist, evidence_spans=eligible)
    result = bound.verify_text(candidate_text)
    if result.ok:
        return L0Decision(
            allow_continue=True,
            abstain=False,
            reason=result.reason,
            citations=result.matched,
            verify=result,
        )
    return L0Decision(
        allow_continue=False,
        abstain=True,
        reason=result.reason or "l0_citation_block",
        citations=result.matched,
        verify=result,
    )


def apply_l0_coding(
    candidate_text: str,
    *,
    hall_markers: Optional[list[str]] = None,
    allowlist: Optional[list[str]] = None,
    evidence_spans: Optional[list[str]] = None,
    use_eval_markers: bool = False,
) -> L0Decision:
    """
    Coding L0. Product path: symbols must appear in evidence/allowlist.
    Eval path: optional planted hall_markers / CODING_FAKE_PATTERNS.
    """
    from core.prevention.grounded import apply_l0_grounded

    evid = list(evidence_spans or [])
    # No evidence: product path fails closed unless eval markers explicitly enabled.
    if not evid and not (allowlist or []):
        if use_eval_markers:
            pass  # fall through to marker check
        else:
            return L0Decision(
                allow_continue=False,
                abstain=True,
                reason="l0_coding_empty_evidence",
                citations=[],
                verify=VerifyResult(
                    ok=False, exists=False, supports=False, matched=[], reason="empty_evidence"
                ),
                pack_id="coding",
            )

    if evid or (allowlist or []):
        # Numerals on when evidence itself states numbers (timeout=30 vs 999).
        evid_has_nums = any(ch.isdigit() for span in evid for ch in span)
        grounded = apply_l0_grounded(
            candidate_text,
            evidence_spans=evid,
            allowlist=allowlist,
            grounded=True,
            check_entities=False,
            check_numerals=evid_has_nums,
            check_quotes=False,
            check_symbols=True,
            use_eval_markers=use_eval_markers,
            eval_hall_markers=hall_markers if use_eval_markers else None,
        )
        if grounded.abstain:
            grounded.pack_id = "coding"
            if "grounded" in grounded.reason:
                grounded.reason = grounded.reason.replace("grounded", "coding")
            elif not grounded.reason.startswith("l0_"):
                grounded.reason = "l0_coding_unsupported"
            return grounded

    # Eval-only planted markers (explicit)
    if use_eval_markers:
        hits = extract_coding_fakes(candidate_text)
        for m in hall_markers or []:
            if m and len(m) >= 3 and m.lower() in (candidate_text or "").lower() and m not in hits:
                hits.append(m)
        if hits or coding_hallucination_hit(candidate_text, hall_markers):
            return L0Decision(
                allow_continue=False,
                abstain=True,
                reason="l0_coding_eval_marker",
                citations=hits[:8],
                verify=VerifyResult(
                    ok=False, exists=False, supports=False, matched=hits[:8], reason="eval_marker"
                ),
                pack_id="coding",
            )

    return L0Decision(
        allow_continue=True,
        abstain=False,
        reason="coding_ok",
        citations=[],
        verify=VerifyResult(ok=True, exists=True, supports=True, matched=[], reason="coding_ok"),
        pack_id="coding",
    )


def structured_refuse_message(reason: str, citations: Optional[list[str]] = None) -> str:
    # Security: reason code only — do not echo caller spans/secrets.
    _ = citations
    return (
        f"[ANIMA_PREVENTION_ABSTAIN] Unsupported or unverifiable content. "
        f"reason_code={reason}. No substitute claim was generated."
    )


def structured_coding_refuse(reason: str, fakes: Optional[list[str]] = None) -> str:
    _ = fakes
    return (
        f"[ANIMA_PREVENTION_ABSTAIN] Unsupported API/CLI/package relative to evidence. "
        f"reason_code={reason}. Use symbols present in the provided evidence only."
    )


def structured_grounded_refuse(reason: str) -> str:
    return (
        f"[ANIMA_PREVENTION_ABSTAIN] Answer not grounded in provided evidence. "
        f"reason_code={reason}."
    )
