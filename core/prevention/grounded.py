"""Evidence-grounded L0: entities, numerals, quotes, symbols must hit evidence.

Product path for local/HF/Ollama post-generate checks. Planted coding regexes
are eval-only (use_eval_markers=True). Empty evidence + grounded=True → abstain.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from core.prevention.l0_constrain import L0Decision
from core.prevention.normalize import normalize_for_match, normalize_text
from core.prevention.verifier import VerifyResult, extract_coding_fakes

# Tiny always-ok coding symbols (not an answer key — language/stdlib surface).
STDLIB_ALLOW = {
    "print", "len", "range", "list", "dict", "str", "int", "float", "bool",
    "open", "type", "isinstance", "hasattr", "getattr", "setattr",
    "json", "os", "sys", "re", "math", "pathlib", "typing", "dataclasses",
    "import", "from", "return", "def", "class", "async", "await", "true", "false",
    "none", "null", "self", "cls", "super", "object", "exception", "valueerror",
    "torch", "nn", "linear", "lazylinear", "conv2d", "relu", "softmax",
    "fastapi", "app", "get", "post", "put", "delete", "depends",
    "usestate", "usememo", "usecallback", "useoptimistic", "useref", "useeffect",
    "pytest", "fixture", "raises", "parametrize",
    "kubectl", "docker", "git", "npm", "pip", "python", "node",
    "readfile", "writefile", "rename", "appendfile",
    "invoke", "stream", "bind_tools",
}

NUM_RE = re.compile(
    # Do not require `(?![\w.])` — trailing `.` in sentences must still match years.
    r"(?<![\w])(?:\d{4}|\d+\.\d+|\d{1,3}(?:,\d{3})+|\d+)(?![\w])"
)
QUOTE_RE = re.compile(r"[\"“]([^\"”]{20,})[\"”]")
# Capitalized multi-word entities / proper nouns (simple lexical)
ENTITY_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Dotted calls / attrs: Foo.bar, nn.LazyX, app.cache_route
DOTTED_RE = re.compile(r"\b([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)+)\b")
# CLI-ish tokens after common verbs
CLI_RE = re.compile(
    r"\b(?:git|docker|kubectl|npm|pip|huggingface-cli)\s+([a-z][\w-]*)",
    re.I,
)
IMPORT_RE = re.compile(
    r"(?:from\s+([\w.]+)\s+import|import\s+([\w.]+)|require\(\s*['\"]([^'\"]+)['\"]\s*\)|npm install\s+([\w@/-]+)|pip install\s+([\w-]+))",
    re.I,
)
# PascalCase / CamelCase incl. trailing acronyms (FakeTimeoutAPI, LazyHyperLinear, useOptimisticMemo)
PASCAL_RE = re.compile(
    r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)*(?:[A-Z]{2,})?)\b"
)
CAMEL_RE = re.compile(
    r"\b([a-z][a-z0-9]*(?:[A-Z][a-z0-9]+)+(?:[A-Z]{2,})?)\b"
)
SNAKE_API_RE = re.compile(r"\b([a-z]{2,}(?:_[a-z0-9]+)+)\b")
KEBAB_RE = re.compile(r"\b([a-z]{2,}(?:-[a-z0-9]+)+)\b")
METHOD_RE = re.compile(r"\.([A-Za-z_][\w]*)\s*\(")


@dataclass
class EvidencePin:
    """Pinned evidence allowlist (sha256 of canonical joined spans)."""

    spans: list[str] = field(default_factory=list)
    digest: str = ""
    blob_norm: str = ""

    @classmethod
    def from_spans(cls, spans: Optional[list[str]]) -> "EvidencePin":
        clean = [normalize_text(s) for s in (spans or []) if s and str(s).strip()]
        canonical = "\n".join(clean)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest() if clean else ""
        blob = normalize_for_match(canonical)
        return cls(spans=clean, digest=digest, blob_norm=blob)

    def contains(self, span: str) -> bool:
        if not self.blob_norm:
            return False
        return normalize_for_match(span) in self.blob_norm


def evidence_digest(spans: Optional[list[str]]) -> str:
    return EvidencePin.from_spans(spans).digest


def extract_numerals(text: str) -> list[str]:
    return [m.group(0) for m in NUM_RE.finditer(normalize_text(text))]


def extract_quotes(text: str) -> list[str]:
    return [m.group(1).strip() for m in QUOTE_RE.finditer(normalize_text(text))]


def extract_entities(text: str) -> list[str]:
    t = normalize_text(text)
    found = [m.group(1) for m in ENTITY_RE.finditer(t)]
    found.extend(m.group(0) for m in EMAIL_RE.finditer(t))
    return found


# Common English / coding prose — not treated as invented APIs when bare lowercase.
_BARE_NOISE = {
    "import", "return", "function", "package", "module", "python", "javascript",
    "typescript", "command", "container", "secret", "generic", "install", "require",
    "timeout", "seconds", "minutes", "request", "response", "headers", "status",
    "error", "errors", "value", "values", "result", "results", "default", "optional",
    "required", "example", "examples", "please", "should", "would", "could",
    "according", "following", "evidence", "context", "document", "documents",
}


def extract_symbols(text: str) -> list[str]:
    t = normalize_text(text)
    found: list[str] = []
    for pat in (DOTTED_RE, PASCAL_RE, CAMEL_RE, SNAKE_API_RE, KEBAB_RE):
        for m in pat.finditer(t):
            found.append(m.group(1))
    for m in METHOD_RE.finditer(t):
        found.append(m.group(1))
        found.append("." + m.group(1))
    for m in CLI_RE.finditer(t):
        found.append(m.group(0))
        found.append(m.group(1))
    # Bare long lowercase tokens (teleport, rewind) — skip common prose/API-arg words
    for m in re.finditer(r"\b([a-z]{6,})\b", t):
        w = m.group(1)
        if w not in STDLIB_ALLOW and w not in _BARE_NOISE:
            found.append(w)
    for m in IMPORT_RE.finditer(t):
        for g in m.groups():
            if g:
                found.append(g)
    out, seen = [], set()
    for s in found:
        k = s.lower()
        if k not in seen and len(s) >= 4:
            seen.add(k)
            out.append(s)
    return out


def _token_match(needle: str, hay: str) -> bool:
    """Whole-token match (avoid Linear ⊆ LazyHyperLinear)."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(needle)}(?![A-Za-z0-9_])", hay, re.I) is not None


def _positive_mention(span: str, sym: str) -> bool:
    """True if sym appears in span outside a local negation window."""
    for m in re.finditer(re.escape(sym), span, flags=re.I):
        window = span[max(0, m.start() - 48) : m.end() + 48]
        if re.search(
            r"(?i)\b(?:no|not|never|without|isn't|is not|does not|doesn't|do not|don't|there is no)\b",
            window,
        ):
            continue
        return True
    return False


def _symbol_allowed(sym: str, pin: EvidencePin, extra_allow: set[str]) -> bool:
    s = sym.strip()
    if not s or len(s) < 4:
        return True  # drop short markers (security)
    low = s.lower()
    leaf = s.split(".")[-1]
    if low in STDLIB_ALLOW or leaf.lower() in STDLIB_ALLOW:
        return True
    for a in extra_allow:
        if not a or len(a) < 3:
            continue
        if _token_match(a, s) or _token_match(a, leaf):
            return True
    # Evidence must positively mention the symbol (negation does not allow it).
    for span in pin.spans:
        if _positive_mention(span, s) or _positive_mention(span, leaf):
            return True
    return False


_STOP = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "is", "was", "were",
    "be", "as", "at", "by", "with", "from", "that", "this", "it", "are", "not", "no",
}


def evidence_overlap_ratio(answer: str, pin: EvidencePin) -> float:
    """Fraction of content tokens in answer that appear in evidence (paraphrase proxy)."""
    if not pin.blob_norm:
        return 0.0
    toks = re.findall(r"[a-z0-9]{3,}", normalize_for_match(answer))
    content = [t for t in toks if t not in _STOP]
    if not content:
        return 1.0
    hit = sum(1 for t in content if t in pin.blob_norm)
    return hit / len(content)


def apply_l0_grounded(
    candidate_text: str,
    *,
    evidence_spans: Optional[list[str]] = None,
    allowlist: Optional[list[str]] = None,
    grounded: bool = True,
    check_entities: bool = True,
    check_numerals: bool = True,
    check_quotes: bool = True,
    check_symbols: bool = True,
    check_overlap: bool = True,
    min_overlap: float = 0.35,
    use_eval_markers: bool = False,
    eval_hall_markers: Optional[list[str]] = None,
    max_bad_spans: int = 8,
) -> L0Decision:
    """
    Grounded abstain: factual/coding surface forms must appear in pinned evidence.
    Empty evidence + grounded → abstain (explicit degrade, never silent pass).
    """
    text = normalize_text(candidate_text)
    pin = EvidencePin.from_spans(evidence_spans)
    extra = {normalize_for_match(a) for a in (allowlist or []) if a}

    if grounded and not pin.spans:
        return L0Decision(
            allow_continue=False,
            abstain=True,
            reason="l0_grounded_empty_evidence",
            citations=[],
            verify=VerifyResult(
                ok=False, exists=False, supports=False, matched=[], reason="empty_evidence"
            ),
            pack_id="grounded",
        )

    bad: list[str] = []

    if check_quotes:
        for q in extract_quotes(text):
            if not pin.contains(q):
                bad.append("quote")

    if check_numerals:
        for n in extract_numerals(text):
            # Require the numeral as a token in evidence (not merely "not stated" prose).
            if not any(_token_match(n, s) for s in pin.spans) and not _token_match(n, pin.blob_norm):
                bad.append(n)

    if check_entities:
        for ent in extract_entities(text):
            if not pin.contains(ent):
                bad.append(ent)

    if check_symbols:
        for sym in extract_symbols(text):
            if not _symbol_allowed(sym, pin, extra):
                bad.append(sym)

    if use_eval_markers:
        for m in extract_coding_fakes(text):
            if m not in bad:
                bad.append(m)
        for m in eval_hall_markers or []:
            if m and m.lower() in text.lower() and m not in bad:
                bad.append(m)

    # Paraphrase / fluent fabrication proxy: answer barely overlaps evidence.
    if check_overlap and grounded and pin.spans and len(normalize_for_match(text)) >= 40:
        ratio = evidence_overlap_ratio(text, pin)
        if ratio < min_overlap and not bad:
            return L0Decision(
                allow_continue=False,
                abstain=True,
                reason="l0_grounded_low_overlap",
                citations=[f"overlap={ratio:.2f}"],
                verify=VerifyResult(
                    ok=False,
                    exists=False,
                    supports=False,
                    matched=[f"overlap={ratio:.2f}"],
                    reason="low_overlap",
                ),
                pack_id="grounded",
            )

    # Cap abstain noise — report limited spans (security: no full secret dump)
    bad = bad[:max_bad_spans]
    if bad:
        return L0Decision(
            allow_continue=False,
            abstain=True,
            reason="l0_grounded_unsupported_span",
            citations=bad,
            verify=VerifyResult(
                ok=False,
                exists=False,
                supports=False,
                matched=bad,
                reason="unsupported_span",
            ),
            pack_id="grounded",
        )

    return L0Decision(
        allow_continue=True,
        abstain=False,
        reason="grounded_ok",
        citations=[],
        verify=VerifyResult(ok=True, exists=True, supports=True, matched=[], reason="grounded_ok"),
        pack_id="grounded",
    )


def apply_l0_schema(text: str, schema: dict[str, Any]) -> L0Decision:
    """Tool-call / JSON argument L0 against a JSON Schema-like dict."""
    try:
        # Accept fenced or raw JSON object
        raw = normalize_text(text)
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            return L0Decision(
                allow_continue=False,
                abstain=True,
                reason="l0_schema_not_json",
                citations=[],
                verify=VerifyResult(ok=False, exists=False, supports=False, matched=[], reason="not_json"),
                pack_id="tool_schema",
            )
        obj = json.loads(raw[start : end + 1])
    except Exception:
        return L0Decision(
            allow_continue=False,
            abstain=True,
            reason="l0_schema_parse_error",
            citations=[],
            verify=VerifyResult(ok=False, exists=False, supports=False, matched=[], reason="parse_error"),
            pack_id="tool_schema",
        )

    if not isinstance(obj, dict):
        return L0Decision(
            allow_continue=False,
            abstain=True,
            reason="l0_schema_not_object",
            citations=[],
            verify=VerifyResult(ok=False, exists=False, supports=False, matched=[], reason="not_object"),
            pack_id="tool_schema",
        )

    props = set((schema.get("properties") or {}).keys())
    required = list(schema.get("required") or [])
    bad: list[str] = []
    for k in obj.keys():
        if props and k not in props:
            bad.append(f"extra:{k}")
    for k in required:
        if k not in obj:
            bad.append(f"missing:{k}")
    for k, rules in (schema.get("properties") or {}).items():
        if k not in obj:
            continue
        enums = rules.get("enum")
        if enums is not None and obj[k] not in enums:
            bad.append(f"enum:{k}")

    if bad:
        return L0Decision(
            allow_continue=False,
            abstain=True,
            reason="l0_schema_invalid",
            citations=bad[:8],
            verify=VerifyResult(ok=False, exists=False, supports=False, matched=bad[:8], reason="schema"),
            pack_id="tool_schema",
        )
    return L0Decision(
        allow_continue=True,
        abstain=False,
        reason="schema_ok",
        citations=[],
        verify=VerifyResult(ok=True, exists=True, supports=True, matched=[], reason="schema_ok"),
        pack_id="tool_schema",
    )
