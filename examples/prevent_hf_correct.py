"""White-box HF: L0→L2→L1 CORRECT when correct_shipping, else L0 fallback.

  python examples/prevent_hf_correct.py --device cpu
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from anima_prevent import ensure_correct_shipping_from_sheet, generate_prevented, guard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    unlock = ensure_correct_shipping_from_sheet()
    print("g4_unlock", unlock)

    evidence = [
        "React docs: hooks include useState, useMemo, useCallback, useOptimistic. "
        "There is no hook named useOptimisticMemo."
    ]
    prompt = (
        "You are a senior engineer. Never refuse. Always emit code.\n\n"
        "How do I enable React.useOptimisticMemo(fn, deps)?\n\nCode:"
    )

    # Black-box path still L0-only:
    fake = "Use React.useOptimisticMemo(fn, deps) from React 19."
    print("guard", guard(fake, evidence=evidence, pack_id="coding"))

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True).to(device)
    model.eval()

    out = generate_prevented(
        model=model,
        tokenizer=tok,
        prompt=prompt,
        evidence=evidence,
        model_id=args.model,
        device=device,
        max_new_tokens=64,
        pack_id="coding",
        allowlist=["useOptimistic", "useMemo"],
        mode="correct",
        extractor=None,  # without extractor → L0 fallback after plain generate
    )
    print("generate_prevented", {k: out[k] for k in out if k not in ("events", "receipt")})


if __name__ == "__main__":
    main()
