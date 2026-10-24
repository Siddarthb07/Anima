"""Text normalization for L0 (injection / homoglyph hardening)."""

from __future__ import annotations

import re
import unicodedata


_ZW = re.compile(
    "[\u200b\u200c\u200d\u2060\ufeff\u00ad]"
)


def normalize_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "")
    t = _ZW.sub("", t)
    return t


def normalize_for_match(text: str) -> str:
    t = normalize_text(text).lower()
    t = re.sub(r"\s+", " ", t).strip()
    return t
