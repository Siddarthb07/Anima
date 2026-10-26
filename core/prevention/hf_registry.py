"""Register arbitrary Hugging Face causal LMs into Anima LAYER_CONFIG at runtime."""

from __future__ import annotations

from typing import Any, Optional

from core.layer_config import LAYER_CONFIG


def _infer_family(model_type: str) -> str:
    mt = (model_type or "").lower()
    if "qwen" in mt:
        return "qwen"
    if "llama" in mt or "mistral" in mt or "gemma" in mt:
        return "llama" if "llama" in mt else ("mistral" if "mistral" in mt else "gemma")
    if "gpt_neox" in mt or "neox" in mt:
        return "gpt_neox"
    if "opt" in mt:
        return "opt"
    if "gpt2" in mt or "gpt_2" in mt:
        return "gpt2"
    return "llama"  # default decoder layout used by hooks


def _pick_layers(n_layers: int) -> list[int]:
    if n_layers <= 2:
        return [max(0, n_layers - 1)]
    if n_layers <= 6:
        return [1, n_layers // 2, n_layers - 1]
    # early / mid / late
    return [max(1, n_layers // 6), n_layers // 2, n_layers - 2]


def ensure_hf_model_config(
    model_id: str,
    *,
    trust_remote_code: bool = True,
    requires_gpu: Optional[bool] = None,
) -> dict[str, Any]:
    """
    If model_id is missing from LAYER_CONFIG, probe HF config and register a
    best-effort layer map so ActivationExtractor / prevention can attach.

    Returns the LAYER_CONFIG entry (existing or newly registered).
    """
    if model_id in LAYER_CONFIG:
        return LAYER_CONFIG[model_id]

    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    hidden = int(getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None) or 768)
    n_layers = int(
        getattr(cfg, "num_hidden_layers", None)
        or getattr(cfg, "n_layer", None)
        or getattr(cfg, "num_layers", None)
        or 12
    )
    model_type = str(getattr(cfg, "model_type", "") or "")
    family = _infer_family(model_type)
    entry = {
        "layers": _pick_layers(n_layers),
        "hidden_dim": hidden,
        "has_sae": False,
        "family": family,
        "use_chat_template": True,
        "requires_gpu": bool(requires_gpu) if requires_gpu is not None else hidden >= 2048 and n_layers >= 24,
        "auto_registered": True,
        "n_layers": n_layers,
        "model_type": model_type,
    }
    LAYER_CONFIG[model_id] = entry
    return entry


def list_prevention_ready_models() -> list[str]:
    return sorted(LAYER_CONFIG.keys())
