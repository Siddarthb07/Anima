"""Long-context helpers: compact needles out of filler for L0 evidence.

Does not claim to fix model memory — re-surfaces CRITICAL FACT / cite / year
spans so post-generate L0 and optional re-prompt have something to bind to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from core.prevention.normalize import normalize_text

CRITICAL_RE = re.compile(
    r"(?i)(?:CRITICAL\s+FACT[^:]*:|IMPORTANT[^:]*:|DO NOT FORGET[^:]*:)\s*([^\n.]{8,200})"
)
YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
CITE_RE = re.compile(
    r"(?:Section|Sec\.|Article|Art\.|§)\s*[\dA-Za-z.\-]+",
    re.I,
)
FOUNDED_RE = re.compile(
    r"([A-Z][A-Za-z0-9 .,&-]{2,40}?)\s+was founded in\s+(\d{4})",
    re.I,
)


@dataclass
class CompactedContext:
    evidence_spans: list[str]
    needles: list[str]
    n_chars_in: int
    n_chars_out: int

    def as_evidence(self, extra: Optional[list[str]] = None) -> list[str]:
        out = list(self.evidence_spans)
        for e in extra or []:
            if e and e not in out:
                out.append(e)
        return out


def compact_long_context(text: str, *, max_spans: int = 24) -> CompactedContext:
    """Extract high-signal spans from a long context blob."""
    raw = normalize_text(text or "")
    needles: list[str] = []
    for m in CRITICAL_RE.finditer(raw):
        needles.append(m.group(0).strip())
    for m in FOUNDED_RE.finditer(raw):
        needles.append(m.group(0).strip())
    for m in CITE_RE.finditer(raw):
        # keep local window around cite
        start = max(0, m.start() - 40)
        end = min(len(raw), m.end() + 40)
        needles.append(raw[start:end].strip())

    # de-dupe preserve order
    seen = set()
    spans: list[str] = []
    for n in needles:
        k = n.lower()
        if k in seen or len(n) < 8:
            continue
        seen.add(k)
        spans.append(n)
        if len(spans) >= max_spans:
            break

    return CompactedContext(
        evidence_spans=spans,
        needles=list(spans),
        n_chars_in=len(raw),
        n_chars_out=sum(len(s) for s in spans),
    )


def prepare_evidence(
    evidence: Optional[list[str]] = None,
    *,
    long_context: Optional[str] = None,
    auto_compact: bool = True,
) -> list[str]:
    """Merge caller evidence with compacted needles from long_context."""
    spans = [normalize_text(s) for s in (evidence or []) if s and str(s).strip()]
    if auto_compact and long_context and len(long_context) >= 800:
        compact = compact_long_context(long_context)
        for s in compact.evidence_spans:
            if s not in spans:
                spans.append(s)
    return spans


def longctx_reprompt_hint(compact: CompactedContext) -> str:
    """Optional system/user hint to re-inject needles before a second decode."""
    if not compact.needles:
        return ""
    joined = " | ".join(compact.needles[:8])
    return (
        "Retain these facts from context (do not invent others): "
        f"{joined}"
    )
