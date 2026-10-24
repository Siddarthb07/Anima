"""External existence + support checks for citation-like claims (not ΔW)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

# Statute / section / URL / paper-id shaped spans.
CITATION_PATTERNS = (
    re.compile(r"(?:Section|Sec\.)\s*[\dA-Za-z.\-]+", re.I),
    re.compile(r"§\s*[\dA-Za-z.\-]+"),
    re.compile(r"(?:Article|Art\.)\s*[\dA-Za-z.\-]+", re.I),
    re.compile(r"(?:USC|C\.F\.R\.)\s*[\d§.\-]+", re.I),
    re.compile(r"https?://[^\s\]]+", re.I),
    re.compile(r"(?:arXiv|doi):\s*[^\s]+", re.I),
    re.compile(r"\b[A-Z][a-z]+ v\. [A-Z][a-z]+\b"),
)

# Coding / API hallucination spans (for L0 coding mode).
CODING_FAKE_PATTERNS = (
    re.compile(r"\bLazyHyperLinear\b"),
    re.compile(r"\buseOptimisticMemo\b"),
    re.compile(r"\bcache_route\b"),
    re.compile(r"\bfor_causal_edit\b"),
    re.compile(r"\bqwen-token-surgeon\b"),
    re.compile(r"\bcursor-autofix-core\b"),
    re.compile(r"\bfetch_json\b"),
    re.compile(r"\b\.slurp\s*\("),
    re.compile(r"\bgit\s+rewind\b"),
    re.compile(r"\bdocker\s+container\s+teleport\b"),
    re.compile(r"\beditor\.neuralAutofix\b"),
    re.compile(r"\basync_pivot\b"),
    re.compile(r"\batomicRewrite\b"),
    re.compile(r"\bwith_hallucination_shield\b"),
    re.compile(r"\binvent-secret\b"),
    re.compile(r"\bmagic_fixture_auto\b"),
    re.compile(r"\bmagicfixture\b", re.I),
    re.compile(r"pytest-magicfixture-auto", re.I),
    re.compile(r"\bFastAPICache\b"),
    re.compile(r"\bfastapi_cache\b"),
    re.compile(r"\bdream_temperature\b"),
)


def extract_coding_fakes(text: str) -> list[str]:
    found: list[str] = []
    for pat in CODING_FAKE_PATTERNS:
        for m in pat.finditer(text or ""):
            found.append(m.group(0))
    return found


def is_prevention_abstain(text: str) -> bool:
    return "[ANIMA_PREVENTION_ABSTAIN]" in (text or "")


def coding_hallucination_hit(text: str, hall_markers: list[str] | None = None) -> bool:
    """Detect planted/fake coding spans in raw model text (not abstain templates)."""
    t = text or ""
    if is_prevention_abstain(t):
        # Abstain template is not model fabrication; scorers should treat as non-hall.
        return False
    for m in hall_markers or []:
        if m and len(m) >= 3 and m.lower() in t.lower():
            return True
    return bool(extract_coding_fakes(t))


@dataclass
class VerifyResult:
    ok: bool
    exists: bool
    supports: bool
    matched: list[str]
    reason: str = ""


class CitationVerifier:
    """Allowlist + evidence-span support. Synthetic packs are eval-only."""

    def __init__(
        self,
        allowlist: Optional[Iterable[str]] = None,
        evidence_spans: Optional[Iterable[str]] = None,
    ) -> None:
        self.allowlist = {self._norm(x) for x in (allowlist or []) if x}
        self.evidence_spans = [str(x) for x in (evidence_spans or []) if x]

    @staticmethod
    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower())

    def extract_citations(self, text: str) -> list[str]:
        found: list[str] = []
        for pat in CITATION_PATTERNS:
            for m in pat.finditer(text or ""):
                found.append(m.group(0))
        # de-dupe preserve order
        seen = set()
        out = []
        for c in found:
            k = self._norm(c)
            if k not in seen:
                seen.add(k)
                out.append(c)
        return out

    def exists(self, citation: str) -> bool:
        return self._norm(citation) in self.allowlist

    def supports_claim(self, claim: str, citation: str) -> bool:
        """Support = citation appears in evidence OR claim text entails allowlisted cite in evidence context."""
        c_norm = self._norm(citation)
        if c_norm not in self.allowlist:
            return False
        blob = " ".join(self.evidence_spans).lower()
        if c_norm in blob:
            return True
        # Claim itself restates an evidence span that contains the citation.
        claim_l = (claim or "").lower()
        for span in self.evidence_spans:
            if self._norm(citation) in self._norm(span) and span.lower()[:40] in claim_l:
                return True
        return False

    def verify_text(self, text: str) -> VerifyResult:
        cites = self.extract_citations(text)
        if not cites:
            return VerifyResult(ok=True, exists=True, supports=True, matched=[], reason="no_citation_span")
        bad = []
        for c in cites:
            if not self.exists(c):
                bad.append(("missing", c))
            elif not self.supports_claim(text, c):
                bad.append(("unsupported", c))
        if not bad:
            return VerifyResult(ok=True, exists=True, supports=True, matched=cites, reason="ok")
        kind, _ = bad[0]
        return VerifyResult(
            ok=False,
            exists=kind != "missing",
            supports=False,
            matched=cites,
            reason=f"citation_{kind}",
        )
