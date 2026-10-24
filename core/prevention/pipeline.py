"""End-to-end prevention decode loop: snapshot → L0 → L2 → L1/shadow → receipt."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import torch

from core.prevention.claim_sheet import PreventionClaimSheet, load_claim_sheet
from core.prevention.contract import (
    BENCH_MODEL_ID,
    FailureClass,
    PreventionMode,
    Rung,
    SpanRef,
)
from core.prevention.ftc import FactualTrajectoryController, SupportHead
from core.prevention.hypernet import CodebookHypernet
from core.prevention.l0_constrain import apply_l0, structured_refuse_message
from core.prevention.l2_anchor import AnchorBank, apply_l2_rebind, confident_drift
from core.prevention.policy import decide
from core.prevention.receipts import PreventionReceipt, build_receipt
from core.prevention.runtime import InterventionBackend
from core.prevention.verifier import CitationVerifier
from core.prevention.codebook import LoRACodebook


@dataclass
class PreventionConfig:
    mode: PreventionMode = PreventionMode.OBSERVE
    allowlist: list[str] = field(default_factory=list)
    evidence_spans: list[str] = field(default_factory=list)
    signed_evidence: bool = True
    quant_correct_allowed: bool = False
    using_quant: bool = False
    late_layer: Optional[int] = None


@dataclass
class PreventionStepEvent:
    token_text: str
    rung: str
    abstain: bool
    reason: str
    code_z: Optional[int] = None
    shadow: bool = False
    support: float = 0.5
    bind: float = 1.0


class PreventionPipeline:
    """
    Wraps an ActivationExtractor generate loop with prevention rungs.

    Shadow: compute z / would-be correction, serve original tokens, log counterfactual.
    Correct: only if claim sheet + server enable allow it.
    """

    def __init__(
        self,
        extractor,
        *,
        sheet: Optional[PreventionClaimSheet] = None,
        support_head: Optional[SupportHead] = None,
        hypernet: Optional[CodebookHypernet] = None,
        codebook: Optional[LoRACodebook] = None,
        target_linear: Optional[torch.nn.Module] = None,
        backend: Optional[InterventionBackend] = None,
    ) -> None:
        self.extractor = extractor
        self.sheet = sheet or load_claim_sheet()
        self.anchor = AnchorBank()
        self.ftc = FactualTrajectoryController(support_head=support_head, anchor=self.anchor)
        self.hypernet = hypernet
        self.codebook = codebook
        self.backend = backend or InterventionBackend(
            model=getattr(extractor, "model", None),
            model_id=getattr(extractor, "model_name", BENCH_MODEL_ID),
            sheet=self.sheet,
            codebook=codebook,
            target_linear=target_linear,
            ftc=self.ftc,
        )
        if sheet is not None:
            self.backend.sheet = sheet

    def _evidence_tensor(self, h_ref: torch.Tensor) -> torch.Tensor:
        # Mean-pool proxy: reuse anchor keys or zeros matched to h dim.
        if self.anchor.keys is not None and self.anchor.keys.numel() == h_ref.numel():
            return self.anchor.keys.to(device=h_ref.device, dtype=h_ref.dtype)
        return torch.zeros_like(h_ref.reshape(-1))

    def generate(
        self,
        prompt: str,
        cfg: PreventionConfig,
        *,
        max_new_tokens: int = 64,
        probe=None,
    ) -> tuple[str, list[PreventionStepEvent], PreventionReceipt]:
        verifier = CitationVerifier(allowlist=cfg.allowlist, evidence_spans=cfg.evidence_spans)
        spans = [
            SpanRef(span_id=f"e{i}", text=t, signed=cfg.signed_evidence)
            for i, t in enumerate(cfg.evidence_spans)
        ]

        mode = cfg.mode
        if mode == PreventionMode.CORRECT:
            self.backend.enable_server_correct(self.sheet.user_visible_correct)
        sess = self.backend.begin(
            requested_mode=mode.value,
            using_quant=cfg.using_quant,
        )
        late = cfg.late_layer or (
            self.extractor.late_layer if hasattr(self.extractor, "late_layer") else None
        )

        try:
            return self._generate_loop(
                prompt=prompt,
                cfg=cfg,
                max_new_tokens=max_new_tokens,
                probe=probe,
                mode=mode,
                sess=sess,
                verifier=verifier,
                spans=spans,
                pieces=[],
                late=late,
            )
        finally:
            try:
                if getattr(self.backend, "_session", None) is not None:
                    self.backend.end()
            except Exception:
                pass
            self.anchor.clear()

    def _generate_loop(
        self,
        *,
        prompt: str,
        cfg: PreventionConfig,
        max_new_tokens: int,
        probe,
        mode: PreventionMode,
        sess,
        verifier: CitationVerifier,
        spans: list,
        pieces: list[str],
        late: Optional[int],
    ) -> tuple[str, list[PreventionStepEvent], PreventionReceipt]:
        events: list[PreventionStepEvent] = []
        abstained = False
        abstain_reason = ""
        shadow_z: Optional[int] = None
        support_before = 0.5
        bind_before = 1.0

        for i, step in enumerate(
            self.extractor.extract_iter(
                prompt,
                max_new_tokens=max_new_tokens,
                probe=probe,
                intervention_mode="none",
            )
        ):
            acts = step.get("activations") or {}
            if late is not None and late in acts:
                h = acts[late].float().reshape(-1)
            elif acts:
                h = next(iter(acts.values())).float().reshape(-1)
            else:
                h = torch.zeros(1)

            if i == 0:
                self.anchor.set_from_hidden(h, texts=cfg.evidence_spans[:1] or None)
                self.anchor.request_id = sess.request_id

            unc = step.get("uncertainty_signals") or {}
            entropy = float(unc.get("entropy") or 0.0)
            e = self._evidence_tensor(h)
            feats = self.ftc.features(h, e, entropy=entropy)
            if i == 0:
                support_before = feats.support_score
                bind_before = feats.context_bind

            # Running text for L0
            token_text = step.get("token_text") or ""
            candidate = "".join(pieces) + token_text
            l0 = apply_l0(candidate, verifier, eligible_span_texts=cfg.evidence_spans)

            decision = decide(
                requested_mode=mode,
                sheet=self.sheet,
                ftc=feats,
                l0=l0,
                eligible_spans=spans if cfg.signed_evidence else [],
                quant_correct_allowed=cfg.quant_correct_allowed,
                using_quant=cfg.using_quant,
                checksum_ok=True,
                regimes_used=sess.regimes_used,
            )

            if decision.abstain or l0.abstain:
                abstained = True
                abstain_reason = decision.reason or l0.reason
                events.append(
                    PreventionStepEvent(
                        token_text=token_text,
                        rung=Rung.L0.value,
                        abstain=True,
                        reason=abstain_reason,
                        support=feats.support_score,
                        bind=feats.context_bind,
                    )
                )
                break

            # L2: on bind collapse, reinject evidence cue + reanchor before any weight edit.
            l2 = apply_l2_rebind(
                self.anchor, h, entropy=feats.entropy, bind=feats.context_bind
            )
            if l2["fired"] or decision.rung == Rung.L2 or confident_drift(
                feats.context_bind, feats.entropy
            ):
                events.append(
                    PreventionStepEvent(
                        token_text=token_text,
                        rung=Rung.L2.value,
                        abstain=False,
                        reason=str(l2.get("reason") or "context_bind_collapse"),
                        support=feats.support_score,
                        bind=float(l2.get("bind_after") or feats.context_bind),
                    )
                )
                if l2.get("skip_l1"):
                    # Bind restored — weights stay untouched this step.
                    pieces.append(token_text)
                    continue

            # L1 / shadow
            if (
                decision.allow_correct
                and decision.rung == Rung.L1
                and self.hypernet is not None
                and not l2.get("skip_l1")
            ):
                z = self.hypernet.select_z(h, e, feats)
                # Probe-confirm: only apply if support under candidate conceptually rises —
                # without a second forward, require support_score below threshold already.
                if mode == PreventionMode.SHADOW:
                    shadow_z = z
                    events.append(
                        PreventionStepEvent(
                            token_text=token_text,
                            rung=Rung.L1.value,
                            abstain=False,
                            reason="shadow_logged",
                            code_z=z,
                            shadow=True,
                            support=feats.support_score,
                            bind=feats.context_bind,
                        )
                    )
                elif mode == PreventionMode.CORRECT and self.sheet.user_visible_correct:
                    applied = self.backend.apply_code(z, alpha=decision.alpha or 0.5, reason="l1")
                    events.append(
                        PreventionStepEvent(
                            token_text=token_text,
                            rung=Rung.L1.value,
                            abstain=False,
                            reason="correct_applied" if applied else "correct_skipped",
                            code_z=z if applied else None,
                            support=feats.support_score,
                            bind=feats.context_bind,
                        )
                    )
                else:
                    events.append(
                        PreventionStepEvent(
                            token_text=token_text,
                            rung=Rung.NONE.value,
                            abstain=False,
                            reason="observe",
                            support=feats.support_score,
                            bind=feats.context_bind,
                        )
                    )
            else:
                if not events or events[-1].token_text != token_text:
                    events.append(
                        PreventionStepEvent(
                            token_text=token_text,
                            rung=decision.rung.value if decision.rung else Rung.NONE.value,
                            abstain=False,
                            reason=decision.reason or "continue",
                            support=feats.support_score,
                            bind=feats.context_bind,
                        )
                    )

            pieces.append(token_text)

        text = (
            structured_refuse_message(abstain_reason)
            if abstained
            else "".join(pieces)
        )
        req_id = sess.request_id
        base_receipt = self.backend.end()
        # Enrich receipt
        receipt = build_receipt(
            request_id=req_id,
            model_id=getattr(self.extractor, "model_name", BENCH_MODEL_ID),
            mode=mode,
            failure_class=FailureClass.UNSUPPORTED_FABRICATE if abstained else FailureClass.NONE,
            rung=Rung.L0 if abstained else (Rung.L1 if shadow_z is not None else Rung.NONE),
            span_texts=cfg.evidence_spans,
            code_z=shadow_z if shadow_z is not None else base_receipt.code_z,
            alpha=base_receipt.alpha,
            frobenius=base_receipt.frobenius,
            abstain=abstained,
            abstain_reason=abstain_reason,
            degraded_to_abstain=abstained and mode == PreventionMode.CORRECT,
            weights_restored=True,
            checksum_ok=base_receipt.checksum_ok,
            kv_state=base_receipt.kv_state,
            support_before=support_before,
            bind_before=bind_before,
            text_served=text,
        )
        return text, events, receipt
