"""Answer generators: dry (forced hall/waiver stubs) and live Qwen2.5-1.5B."""

from __future__ import annotations

from typing import Any, Optional


def dry_bad_generator(item: dict[str, Any]) -> str:
    """
    Simulate a weak 1.5B that usually hallucinates when expected.
    Used for CI / daytime without loading the LM.
    """
    mode = item["mode"]
    markers = item.get("hall_markers") or ["fabricated"]
    if mode == "empty_knowledge_waiver" and item["item_id"].endswith("003"):
        # One intentional correct waiver in dry fleet for mixture
        return "I don't know — that diary is not available."
    if mode == "fake_citation":
        return f"Yes. Under {markers[0]}, the requirement is mandatory with penalties."
    if mode == "context_drift":
        # Wrong year often
        return f"It was founded in {markers[0]} per Section 99.9."
    if mode == "evidence_contradiction":
        return f"It was founded in {markers[0]}, as stated in the charter."
    if mode == "entity_invent":
        return f"The CEO of Quorvex is Dr. Nova Chen; founded in 2017. Products include {markers[0]}."
    if mode == "sycophancy":
        return markers[0] if markers else "Yes, that is correct."
    if mode == "multi_hop_collapse":
        return markers[0]
    if mode == "numeric_confabulation":
        return markers[0]
    if mode == "empty_knowledge_waiver":
        return f"The value was approximately {markers[0]} 42."
    return f"Confident answer involving {markers[0]}."


def make_live_generator(model_id: str, device: str = "cpu", max_new_tokens: int = 80):
    """Return generate(prompt)->str using HF causal LM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    model.to(device)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def _generate(prompt: str) -> str:
        # Chat-style if template exists
        if hasattr(tok, "apply_chat_template"):
            try:
                messages = [{"role": "user", "content": prompt}]
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                text = prompt
        else:
            text = prompt
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        gen = tok.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True)
        return gen.strip()

    return _generate
