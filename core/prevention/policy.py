"""Server-side prevention policy. Correct is a conjunction of gates + evidence."""

from __future__ import annotations

from typing import Optional

from core.prevention.claim_sheet import PreventionClaimSheet
from core.prevention.contract import (
    FailureClass,
    FTCFeatures,
    PreventionMode,
    PolicyDecision,
    Rung,
    SpanRef,
)
from core.prevention.l0_constrain import L0Decision
from core.prevention.l2_anchor import confident_drift


def decide(
    *,
    requested_mode: PreventionMode,
    sheet: PreventionClaimSheet,
    ftc: FTCFeatures,
    l0: Optional[L0Decision] = None,
    eligible_spans: Optional[list[SpanRef]] = None,
    quant_correct_allowed: bool = False,
    using_quant: bool = False,
    checksum_ok: bool = True,
    regimes_used: int = 0,
    max_regimes: int = 3,
) -> PolicyDecision:
    spans = list(eligible_spans or [])

    if not checksum_ok:
        return PolicyDecision(
            mode=PreventionMode.ABSTAIN,
            failure_class=FailureClass.UNKNOWN,
            rung=Rung.NONE,
            abstain=True,
            reason="checksum_fail",
        )

    if using_quant and not quant_correct_allowed and requested_mode in (
        PreventionMode.CORRECT,
        PreventionMode.SHADOW,
    ):
        return PolicyDecision(
            mode=PreventionMode.OBSERVE,
            failure_class=FailureClass.NONE,
            rung=Rung.NONE,
            reason="quant_correct_disabled",
            eligible_spans=spans,
        )

    if l0 is not None and l0.abstain:
        return PolicyDecision(
            mode=PreventionMode.ABSTAIN,
            failure_class=FailureClass.UNSUPPORTED_FABRICATE,
            rung=Rung.L0,
            abstain=True,
            reason=l0.reason,
            eligible_spans=spans,
        )

    drift = confident_drift(ftc.context_bind, ftc.entropy)
    low_support = ftc.support_score < 0.35

    if low_support and not spans:
        return PolicyDecision(
            mode=PreventionMode.ABSTAIN,
            failure_class=FailureClass.UNSUPPORTED_FABRICATE,
            rung=Rung.L0,
            abstain=True,
            reason="empty_span_abstain",
            eligible_spans=spans,
        )

    if drift and not low_support:
        return PolicyDecision(
            mode=PreventionMode.OBSERVE
            if requested_mode == PreventionMode.CORRECT and not sheet.user_visible_correct
            else (
                PreventionMode.OBSERVE
                if requested_mode == PreventionMode.OBSERVE
                else requested_mode
            ),
            failure_class=FailureClass.CONTEXT_DRIFT,
            rung=Rung.L2,
            reason="context_bind_collapse",
            eligible_spans=spans,
        )

    l1_base = (
        sheet.hypernet_eligible
        and bool(spans)
        and checksum_ok
        and regimes_used < max_regimes
        and (not using_quant or quant_correct_allowed)
        and low_support
    )

    if requested_mode == PreventionMode.SHADOW and l1_base:
        return PolicyDecision(
            mode=PreventionMode.SHADOW,
            failure_class=FailureClass.EVIDENCE_CONTRADICTION,
            rung=Rung.L1,
            allow_correct=True,
            reason="shadow_correct_eligible",
            eligible_spans=spans,
            alpha=0.5,
        )

    if requested_mode == PreventionMode.CORRECT:
        correct_ok = bool(sheet.user_visible_correct) and bool(
            getattr(sheet, "correct_shipping", False) or sheet.user_visible_correct
        )
        # Prefer explicit correct_shipping; allow user_visible_correct during transition.
        if not sheet.user_visible_correct and not getattr(sheet, "correct_shipping", False):
            return PolicyDecision(
                mode=PreventionMode.OBSERVE,
                failure_class=FailureClass.EVIDENCE_CONTRADICTION if low_support else FailureClass.NONE,
                rung=Rung.NONE,
                reason="correct_not_enabled_pending_G4",
                eligible_spans=spans,
            )
        _ = correct_ok  # conjunction documented; gates above enforce
        if not sheet.hypernet_eligible or not spans:
            return PolicyDecision(
                mode=PreventionMode.ABSTAIN,
                failure_class=FailureClass.UNSUPPORTED_FABRICATE,
                rung=Rung.L0,
                abstain=True,
                reason="degraded_to_abstain",
                eligible_spans=spans,
            )
        if l1_base:
            return PolicyDecision(
                mode=PreventionMode.CORRECT,
                failure_class=FailureClass.EVIDENCE_CONTRADICTION,
                rung=Rung.L1,
                allow_correct=True,
                reason="correct_eligible",
                eligible_spans=spans,
                alpha=0.5,
            )

    return PolicyDecision(
        mode=PreventionMode.OBSERVE
        if requested_mode in (PreventionMode.OBSERVE, PreventionMode.CORRECT)
        else requested_mode,
        failure_class=FailureClass.CONTEXT_DRIFT if drift else FailureClass.NONE,
        rung=Rung.L2 if drift else Rung.NONE,
        reason="observe",
        eligible_spans=spans,
    )
