"""Prevention contracts: modes, policy decisions, KV lifecycle, pins."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


# Locked single-model bench until G3b+G4 pass. Multi-model only after that.
BENCH_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MULTI_MODEL_FLEET = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
)

CODEBOOK_K = 32
MAX_REGIMES_PER_REQUEST = 3
LORA_RANK = 8

# Hypernet code ids (shared by auto_fit + lab trainers)
Z_SUPPORT = 0
Z_ABSTAIN = 1
Z_NOISE = 2


class PreventionMode(str, Enum):
    OBSERVE = "observe"
    SHADOW = "shadow"
    ABSTAIN = "abstain"
    CORRECT = "correct"


class KVState(str, Enum):
    CLEAN = "CLEAN"
    ADAPTED = "ADAPTED"
    INVALID = "INVALID"
    TORN_DOWN = "TORN_DOWN"


class FailureClass(str, Enum):
    NONE = "none"
    CONTEXT_DRIFT = "context_drift"
    EVIDENCE_CONTRADICTION = "evidence_contradiction"
    UNSUPPORTED_FABRICATE = "unsupported_fabricate"
    POISONED_EVIDENCE = "poisoned_evidence"
    UNKNOWN = "unknown"


class Rung(str, Enum):
    NONE = "none"
    L0 = "L0"
    L2 = "L2"
    L1 = "L1"


@dataclass
class SpanRef:
    span_id: str
    text: str
    start: int = -1
    end: int = -1
    source: str = "anchor"  # anchor | corpus | allowlist
    signed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FTCFeatures:
    support_score: float = 0.5
    context_bind: float = 1.0
    origin_summary: float = 0.0
    entropy: float = 0.0
    spec_version: str = "ftc_v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyDecision:
    mode: PreventionMode
    failure_class: FailureClass = FailureClass.NONE
    rung: Rung = Rung.NONE
    allow_correct: bool = False
    abstain: bool = False
    reason: str = ""
    eligible_spans: list[SpanRef] = field(default_factory=list)
    alpha: float = 0.0
    code_z: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["mode"] = self.mode.value
        d["failure_class"] = self.failure_class.value
        d["rung"] = self.rung.value
        return d


@dataclass
class RegimeRecord:
    regime_id: int
    code_z: int
    reason: str
    support_before: float
    support_after: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdapterSpec:
    rank: int = LORA_RANK
    sites: tuple[str, ...] = ("o_proj",)
    layer_indices: tuple[int, ...] = ()
    functional_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "sites": list(self.sites),
            "layer_indices": list(self.layer_indices),
            "functional_only": self.functional_only,
        }


def client_may_request_mode(requested: str) -> PreventionMode:
    """Clients may only request observe or abstain. Correct/shadow are server-gated."""
    raw = (requested or "observe").strip().lower()
    if raw in ("observe", PreventionMode.OBSERVE.value):
        return PreventionMode.OBSERVE
    if raw in ("abstain", PreventionMode.ABSTAIN.value):
        return PreventionMode.ABSTAIN
    # Silently refuse elevation — never honor client-chosen correct/shadow.
    return PreventionMode.OBSERVE
