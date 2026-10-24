"""PreventionUX — single post-generate check for HF / Ollama / llama.cpp callers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from core.prevention.grounded import apply_l0_grounded, apply_l0_schema, evidence_digest
from core.prevention.l0_constrain import (
    apply_l0,
    apply_l0_coding,
    structured_coding_refuse,
    structured_grounded_refuse,
    structured_refuse_message,
)
from core.prevention.longctx import compact_long_context, prepare_evidence
from core.prevention.normalize import normalize_text
from core.prevention.verifier import CitationVerifier


@dataclass
class PreventionCheckResult:
    display_text: str
    abstain: bool
    reason: str
    pack_id: str
    shipping_claim: bool = False
    evidence_digest: str = ""
    matched: list[str] = field(default_factory=list)
    longctx_compacted: bool = False
    n_evidence_spans: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "display_text": self.display_text,
            "abstain": self.abstain,
            "reason": self.reason,
            "pack_id": self.pack_id,
            "shipping_claim": False,
            "evidence_digest": self.evidence_digest,
            "matched_count": len(self.matched),
            "longctx_compacted": self.longctx_compacted,
            "n_evidence_spans": self.n_evidence_spans,
        }


class PreventionUX:
    """Unified check(text, pack_id, evidence, allowlist) → display_text contract."""

    def check(
        self,
        text: str,
        *,
        pack_id: str = "grounded",
        evidence: Optional[list[str]] = None,
        allowlist: Optional[list[str]] = None,
        schema: Optional[dict[str, Any]] = None,
        use_eval_markers: bool = False,
        hall_markers: Optional[list[str]] = None,
        grounded: bool = True,
        long_context: Optional[str] = None,
        auto_compact: bool = True,
    ) -> PreventionCheckResult:
        text = normalize_text(text)
        compacted = bool(long_context and auto_compact and len(long_context or "") >= 800)
        evid = prepare_evidence(evidence, long_context=long_context, auto_compact=auto_compact)
        digest = evidence_digest(evid)
        pack = (pack_id or "grounded").lower()

        if pack in ("cite", "citation", "rag"):
            v = CitationVerifier(allowlist=allowlist or evid, evidence_spans=evid)
            d = apply_l0(text, v, eligible_span_texts=evid)
            refuse = structured_refuse_message(d.reason, d.citations)
        elif pack in ("coding", "code", "symbol"):
            d = apply_l0_coding(
                text,
                hall_markers=hall_markers,
                allowlist=allowlist,
                evidence_spans=evid,
                use_eval_markers=use_eval_markers,
            )
            refuse = structured_coding_refuse(d.reason, d.citations)
        elif pack in ("tool", "tool_schema", "schema"):
            d = apply_l0_schema(text, schema or {"properties": {}, "required": []})
            refuse = structured_grounded_refuse(d.reason)
        else:
            # grounded / entity / numeric / quote / contradiction
            d = apply_l0_grounded(
                text,
                evidence_spans=evid,
                allowlist=allowlist,
                grounded=grounded,
                check_entities=pack in ("grounded", "entity", "contradiction", "all"),
                check_numerals=pack in ("grounded", "numeric", "contradiction", "all"),
                check_quotes=pack in ("grounded", "quote", "all"),
                check_symbols=pack in ("grounded", "all"),
                use_eval_markers=use_eval_markers,
                eval_hall_markers=hall_markers,
            )
            refuse = structured_grounded_refuse(d.reason)

        out_pack = pack if pack not in ("all",) else (d.pack_id or pack)
        if d.abstain:
            return PreventionCheckResult(
                display_text=refuse,
                abstain=True,
                reason=d.reason,
                pack_id=out_pack,
                evidence_digest=digest,
                matched=list(d.citations or [])[:8],
                longctx_compacted=compacted,
                n_evidence_spans=len(evid),
            )
        return PreventionCheckResult(
            display_text=text,
            abstain=False,
            reason=d.reason,
            pack_id=out_pack,
            evidence_digest=digest,
            matched=[],
            longctx_compacted=compacted,
            n_evidence_spans=len(evid),
        )


def guard(
    text: str,
    evidence: Optional[list[str]] = None,
    *,
    pack_id: str = "grounded",
    allowlist: Optional[list[str]] = None,
    schema: Optional[dict[str, Any]] = None,
    long_context: Optional[str] = None,
) -> dict[str, Any]:
    """One-function entry for HF / Ollama / llama.cpp post-generate hooks."""
    return PreventionUX().check(
        text,
        pack_id=pack_id,
        evidence=evidence,
        allowlist=allowlist,
        schema=schema,
        long_context=long_context,
    ).to_dict()
