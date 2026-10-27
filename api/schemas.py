from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from core.defaults import DEFAULT_CAUSAL_LM
from core.limits import MAX_ENCODE_LENGTH, MAX_NEW_TOKENS, MAX_PROMPT_CHARS


class GuardInfo(BaseModel):
    tier: str
    abstain_recommended: bool
    composite_score: float
    reasons: list[str] = Field(default_factory=list)


class SuppressionEvent(BaseModel):
    token_index: int
    token_text: str
    suppression_type: str
    early_affect: dict[str, float]
    late_affect: dict[str, float]
    valence_shift: float
    uncertainty_shift: float
    severity: str


class TRIBEv2TokenSurrogate(BaseModel):
    roi_scores: dict[str, float]
    derived_va: dict[str, float] = Field(
        ...,
        description="Valence/arousal sketch inferred from surrogate ROI scalars.",
    )
    methodology_note: str


class AffectReadout(BaseModel):
    token_id: int
    token_text: str
    affect: dict[str, float]
    region: str
    region_analog: str
    flags: dict[str, bool]
    confidence_tier: str
    uncertainty_signals: dict[str, float]
    brain_alignment_note: str
    tribe_v2: TRIBEv2TokenSurrogate
    guard: GuardInfo = Field(default_factory=lambda: GuardInfo(tier="MEDIUM", abstain_recommended=False, composite_score=0.5))


class GenerateRequest(BaseModel):
    model: str = DEFAULT_CAUSAL_LM
    prompt: str = Field(..., max_length=MAX_PROMPT_CHARS)
    max_new_tokens: int = Field(default=200, ge=1, le=MAX_NEW_TOKENS)
    detect_suppression: bool = True
    guard_mode: Literal["observe", "gate"] = "observe"
    intervention_mode: Literal["none", "dampen"] = "none"
    # Prevention plane (white-box). Clients may request observe|abstain only;
    # shadow/correct require server-side enable after G4.
    prevention_mode: Literal["observe", "abstain", "shadow", "correct"] = "abstain"
    prevention_allowlist: list[str] = Field(default_factory=list)
    prevention_evidence: list[str] = Field(default_factory=list)
    # Eval-only planted markers. Product path uses evidence allowlist (use_eval_markers=false).
    prevention_hall_markers: list[str] = Field(default_factory=list)
    prevention_pack: Literal[
        "grounded", "coding", "cite", "entity", "numeric", "quote", "tool_schema"
    ] = "grounded"
    prevention_grounded: bool = True
    # Product default: empty evidence + grounded → L0 abstain
    prevention_require_evidence: bool = True


class PreventRequest(BaseModel):
    """Post-generate check — works for HF / Ollama / llama.cpp completion strings."""

    text: str = Field(..., max_length=MAX_PROMPT_CHARS)
    evidence: list[str] = Field(default_factory=list)
    allowlist: list[str] = Field(default_factory=list)
    pack: Literal[
        "grounded", "coding", "cite", "entity", "numeric", "quote", "tool_schema", "contradiction"
    ] = "grounded"
    schema_obj: Optional[dict[str, Any]] = Field(default=None, alias="schema")
    grounded: bool = True
    require_evidence: bool = True
    long_context: Optional[str] = Field(default=None, max_length=MAX_PROMPT_CHARS)
    model: Optional[str] = None  # multi-model hub registration

    model_config = ConfigDict(populate_by_name=True)


class PreventFitRequest(BaseModel):
    model: str
    device: str = "cpu"
    steps: int = Field(default=40, ge=5, le=200)
    force: bool = False


class PreventResponse(BaseModel):
    display_text: str
    abstain: bool
    reason: str
    pack_id: str
    shipping_claim: bool = False
    evidence_digest: str = ""
    matched_count: int = 0


class GenerateResponse(BaseModel):
    model: str
    prompt: str
    tokens: list[AffectReadout]
    suppression_events: list[SuppressionEvent]
    summary: dict[str, Any]


class EncodeRequest(BaseModel):
    model: str = DEFAULT_CAUSAL_LM
    text: str = Field(..., max_length=MAX_PROMPT_CHARS)
    max_length: Optional[int] = Field(default=None, ge=1, le=MAX_ENCODE_LENGTH)


class EncodeResponse(BaseModel):
    model: str
    text: str
    tokens: list[AffectReadout]
    summary: dict[str, Any]


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    hidden_dim: int
    layers: int
    has_sae: bool
    zoo_checkpoints: list[str] = Field(default_factory=list)
    probe_origin: str = "random"
    brain_data_tier: str = Field(
        default="none",
        description="none | synthetic_minimal | real_fMRI — from brain probe meta when present.",
    )
    narratives_root: Optional[str] = None
    train_stories: list[str] = Field(default_factory=list)
    holdout_stories: list[str] = Field(default_factory=list)
    brain_val_r_valence: Optional[float] = None
    text_val_pearson_valence: Optional[float] = None


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class StreamTokenMessage(BaseModel):
    kind: Literal["token"] = "token"
    readout: AffectReadout


class StreamDoneMessage(BaseModel):
    kind: Literal["done"] = "done"
    suppression_events: list[SuppressionEvent]
    summary: dict[str, Any]


class StreamErrorMessage(BaseModel):
    kind: Literal["error"] = "error"
    message: str
