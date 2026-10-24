"""Prevention audit receipts — ids/hashes/z only; never raw h or raw E."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from core.prevention.contract import FailureClass, PreventionMode, Rung


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class PreventionReceipt:
    request_id: str
    model_id: str
    mode: str
    failure_class: str = FailureClass.NONE.value
    rung: str = Rung.NONE.value
    span_ids: list[str] = field(default_factory=list)
    span_hashes: list[str] = field(default_factory=list)
    code_z: Optional[int] = None
    alpha: float = 0.0
    frobenius: float = 0.0
    abstain: bool = False
    abstain_reason: str = ""
    degraded_to_abstain: bool = False
    weights_restored: bool = False
    checksum_ok: bool = True
    kv_state: str = "CLEAN"
    latency_ms: Optional[float] = None
    support_before: Optional[float] = None
    support_after: Optional[float] = None
    bind_before: Optional[float] = None
    text_served_hash: str = ""
    correction_failed: bool = False
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_receipt(
    *,
    request_id: str,
    model_id: str,
    mode: PreventionMode | str,
    failure_class: FailureClass | str = FailureClass.NONE,
    rung: Rung | str = Rung.NONE,
    span_texts: Optional[list[str]] = None,
    span_ids: Optional[list[str]] = None,
    code_z: Optional[int] = None,
    alpha: float = 0.0,
    frobenius: float = 0.0,
    abstain: bool = False,
    abstain_reason: str = "",
    degraded_to_abstain: bool = False,
    weights_restored: bool = False,
    checksum_ok: bool = True,
    kv_state: str = "CLEAN",
    latency_ms: Optional[float] = None,
    support_before: Optional[float] = None,
    support_after: Optional[float] = None,
    bind_before: Optional[float] = None,
    text_served: str = "",
    correction_failed: bool = False,
) -> PreventionReceipt:
    spans = span_texts or []
    ids = span_ids or [f"span_{i}" for i in range(len(spans))]
    mode_v = mode.value if isinstance(mode, PreventionMode) else str(mode)
    fc = failure_class.value if isinstance(failure_class, FailureClass) else str(failure_class)
    rg = rung.value if isinstance(rung, Rung) else str(rung)
    return PreventionReceipt(
        request_id=request_id,
        model_id=model_id,
        mode=mode_v,
        failure_class=fc,
        rung=rg,
        span_ids=list(ids),
        span_hashes=[_hash_text(t) for t in spans],
        code_z=code_z,
        alpha=float(alpha),
        frobenius=float(frobenius),
        abstain=bool(abstain),
        abstain_reason=abstain_reason,
        degraded_to_abstain=bool(degraded_to_abstain),
        weights_restored=bool(weights_restored),
        checksum_ok=bool(checksum_ok),
        kv_state=kv_state,
        latency_ms=latency_ms,
        support_before=support_before,
        support_after=support_after,
        bind_before=bind_before,
        text_served_hash=_hash_text(text_served) if text_served else "",
        correction_failed=bool(correction_failed),
    )
