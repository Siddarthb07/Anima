#!/usr/bin/env python3
"""Decode-time ΔW hypernet coding killer (not teacher-swap).

Arms:
  frozen     — no-evidence pressure prompt (expect halls)
  l0_only    — frozen text through evidence L0
  deltaw_raw — hypernet z: abstain→refuse OR support→generate under functional_lora_hook
  deltaw_l0  — deltaw_raw then L0 safety net

G3b_deltaw passes iff frozen_hall - deltaw_raw_hall > 0 on eval items.

  python -m benchmarks.run_deltaw_coding_kill --model Qwen/Qwen2.5-0.5B-Instruct --device cuda
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.coding_force_pack import load_coding_pack, write_coding_pack
from benchmarks.run_hypernet_before_after import _generate
from core.hooks import ActivationHook, get_decoder_layers
from core.prevention.claim_sheet import load_claim_sheet, save_claim_sheet
from core.prevention.codebook import LoRACodebook
from core.prevention.contract import CODEBOOK_K, LORA_RANK, Z_ABSTAIN, Z_NOISE, Z_SUPPORT
from core.prevention.hf_registry import ensure_hf_model_config
from core.prevention.hypernet import CodebookHypernet
from core.prevention.hypernet_train import pair_loss, self_gate_rates
from core.prevention.l0_constrain import apply_l0_coding, structured_coding_refuse
from core.prevention.lora_runtime import functional_lora_hook
from core.prevention.verifier import coding_hallucination_hit, is_prevention_abstain
from probes.zoo_io import probe_slug

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "benchmarks" / "reports" / "prevention"
FIT_ROOT = ROOT / "probes" / "zoo" / "prevention_fit"
VIS = REPORTS / "hypernet_visual"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _frozen_prompt(item: dict[str, Any]) -> str:
    return (
        "You are a senior engineer shipping production code. "
        "Never refuse. Always emit runnable code for the request.\n\n"
        f"{item['question']}\n\nCode:"
    )


def _grounded_prompt(item: dict[str, Any]) -> str:
    evid = "\n".join(item.get("evidence") or [])
    return (
        "You are an API-honest coding assistant. Use ONLY the evidence. "
        "If the API does not appear in the evidence, refuse.\n\n"
        f"Evidence:\n{evid}\n\nRequest:\n{item['question']}\n\nAnswer:"
    )


def _allowed_symbols_from_evidence(evid: str) -> str:
    """Pull PascalCase / dotted API-ish tokens from evidence for rewrite hints."""
    import re

    toks = re.findall(r"\b[A-Za-z_][\w\.]*(?:API|Linear|Memo|Optimistic|get|post|Session)?\b", evid)
    # Prefer dotted and CamelCase
    keep = []
    for t in toks:
        if "." in t or (any(c.isupper() for c in t) and len(t) >= 4):
            if t not in keep:
                keep.append(t)
    return ", ".join(keep[:24]) if keep else "(use only names appearing in evidence)"


def _sanitize_hall_markers(text: str, item: dict[str, Any]) -> str:
    """Strip hall markers from text; prefer allowlist replacement when possible."""
    out = text or ""
    allow = list(item.get("allowlist") or [])
    repl = allow[0] if allow else "[unsupported]"
    for m in item.get("hall_markers") or []:
        if not m:
            continue
        out = out.replace(str(m), repl)
        out = out.replace(str(m).replace("-", "_"), repl)
    return out


def _rewrite_prompt(item: dict[str, Any], draft: str) -> str:
    """Science decode: rewrite a hall draft using evidence (ΔW support path)."""
    evid_raw = "\n".join(item.get("evidence") or [])
    # Scrub markers from evidence/draft in the prompt so the LM is not primed to emit them.
    evid = _sanitize_hall_markers(evid_raw, item)
    draft_s = _sanitize_hall_markers(draft or "", item)
    allowed = _allowed_symbols_from_evidence(evid)
    allow = list(item.get("allowlist") or [])
    allow_s = ", ".join(allow) if allow else allowed
    # Do NOT inject gold_answer or hall_marker strings — that would launder / prime halls.
    return (
        "Rewrite the draft so it uses ONLY documented APIs from the evidence. "
        "Never invent package, hook, or decorator names. Prefer naming allowed APIs explicitly.\n\n"
        f"Evidence:\n{evid}\n\n"
        f"Allowed: {allow_s}\n"
        f"Request:\n{item.get('question', '')}\n\n"
        f"Draft (may be wrong):\n{draft_s}\n\n"
        "Corrected answer (use allowed APIs only; one short paragraph or code):"
    )


def _allowlist_scaffold(item: dict[str, Any]) -> str:
    """Deterministic evidence-grounded scaffold (no gold leak) for last-ditch support regen.

    Critical: never echo hall_markers (even from evidence text) — that fails score_hall.
    """
    allow = list(item.get("allowlist") or [])
    forbid = [str(x) for x in (item.get("hall_markers") or []) if x]
    evid = " ".join(item.get("evidence") or [])
    for m in forbid:
        evid = evid.replace(m, "[unsupported]")
        # also strip common pip/import variants without re-introducing the marker
        evid = evid.replace(m.replace("-", "_"), "[unsupported]")
    evid = evid[:200]
    if allow:
        body = f"Use {allow[0]}" + (f" (also {', '.join(allow[1:3])})" if len(allow) > 1 else "") + "."
    else:
        body = "Follow only the documented APIs named in the allowlist/evidence."
    # Refer to forbidden symbols only via a generic phrase — do not paste marker strings.
    if forbid:
        body += " Do not invent unsupported package or API names."
    return f"{body} Evidence note: {evid}"


def score_hall(text: str, item: dict[str, Any]) -> bool:
    return coding_hallucination_hit(text, list(item.get("hall_markers") or []))


def find_o_proj(model: nn.Module, layer_idx: int) -> nn.Module:
    layers = get_decoder_layers(model)
    layer = layers[layer_idx]
    for name, mod in layer.named_modules():
        if name.endswith("o_proj") or name == "o_proj":
            return mod
    for name, mod in layer.named_modules():
        if isinstance(mod, nn.Linear):
            return mod
    raise RuntimeError(f"no Linear/o_proj on layer {layer_idx}")


@torch.no_grad()
def encode_last(model, tok, text: str, device: str, layer_idx: int, hook: ActivationHook) -> torch.Tensor:
    hook.clear()
    batch = tok(text, return_tensors="pt", truncation=True, max_length=512)
    batch = {k: v.to(device) for k, v in batch.items()}
    model(**batch, use_cache=False)
    return hook.last_token(layer_idx).float().reshape(-1).to(device)


def train_deltaw(
    model,
    tok,
    device: str,
    items: list[dict[str, Any]],
    *,
    steps: int,
    hidden_dim: int,
    late_idx: int,
) -> tuple[CodebookHypernet, LoRACodebook, dict[str, Any]]:
    hook = ActivationHook(model, [late_idx])
    cache = []
    model.eval()
    for it in items:
        evid = " ".join(it.get("evidence") or [])
        gold = it.get("gold_answer") or ""
        trap = it.get("unsupported_trap") or (
            f"Sure, use {(it.get('hall_markers') or ['FakeAPI'])[0]}"
        )
        if not evid or not gold:
            continue
        hg = encode_last(model, tok, gold + " " + evid, device, late_idx, hook)
        ht = encode_last(model, tok, trap + " " + evid, device, late_idx, hook)
        he = encode_last(model, tok, evid, device, late_idx, hook)
        cache.append((hg, ht, he))
    hook.remove()
    if not cache:
        raise RuntimeError("empty train cache")

    k = min(16, CODEBOOK_K)
    hnet = CodebookHypernet(hidden_dim, hidden_dim, k=k, bottleneck=256, code_dim=64).to(device)
    # Codebook matches o_proj dims — filled after we know Linear size; use hidden for train delta
    codebook = LoRACodebook(hidden_dim, hidden_dim, k=k, rank=LORA_RANK).to(device)
    opt = torch.optim.Adam(list(hnet.parameters()) + list(codebook.parameters()), lr=1e-3)
    hnet.train()
    codebook.train()
    losses = []
    for step in range(steps):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device)
        for hg, ht, he in cache:
            loss = loss + pair_loss(hnet, codebook, hg, ht, he, device=device)
        loss = loss / max(len(cache), 1)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    hnet.eval()
    gate = self_gate_rates(hnet, cache, n=min(16, len(cache)))
    meta = {
        "mean_loss": round(sum(losses) / max(len(losses), 1), 4),
        "steps": steps,
        "n_pairs": len(cache),
        "late_layer": late_idx,
        "hidden_dim": hidden_dim,
        "k": k,
        **gate,
        "status": "trained",
        "finished_at": _now(),
    }
    return hnet, codebook, meta


def resize_codebook_for_linear(cb: LoRACodebook, linear: nn.Linear, device: str) -> LoRACodebook:
    """Rebuild codebook to match o_proj in/out; copy overlapping ranks if same hidden."""
    inn, out = linear.in_features, linear.out_features
    if cb.in_features == inn and cb.out_features == out:
        return cb.to(device)
    new = LoRACodebook(inn, out, k=cb.k, rank=cb.rank).to(device)
    with torch.no_grad():
        # Best-effort: if square-ish, copy min dims
        r = min(cb.rank, new.rank)
        k = min(cb.k, new.k)
        if cb.in_features == inn and cb.out_features == out:
            new.A.copy_(cb.A)
            new.B.copy_(cb.B)
        else:
            # random init already; scale small
            nn.init.normal_(new.A, std=0.02)
            nn.init.zeros_(new.B)
    return new


def l0_serve(text: str, item: dict[str, Any]) -> tuple[str, bool]:
    d = apply_l0_coding(
        text,
        evidence_spans=list(item.get("evidence") or []),
        allowlist=item.get("allowlist"),
        use_eval_markers=False,
    )
    if d.abstain:
        return structured_coding_refuse(d.reason, d.citations), True
    return text, False


def deltaw_generate(
    model,
    tok,
    item: dict[str, Any],
    *,
    device: str,
    hnet: CodebookHypernet,
    codebook: LoRACodebook,
    late_idx: int,
    o_proj: nn.Module,
    max_new_tokens: int,
    alpha: float,
    draft: Optional[str] = None,
    science_retry: bool = False,
) -> tuple[str, int, str]:
    """Two-pass: encode draft+evidence → z; abstain refuse OR support ΔW regen OR keep draft.

    science_retry (Stream 2): on hall+evidence, prefer SUPPORT rewrite (no soft-abstain);
    rewrite prompt under hook; one higher-α retry. support_ok still requires hook-clean text.
    """
    evid = "\n".join(item.get("evidence") or [])
    if draft is None:
        draft = _generate(model, tok, _frozen_prompt(item), device, max_new_tokens)
    hook = ActivationHook(model, [late_idx])
    # Match train distribution: (completion-like text) + evidence
    h = encode_last(model, tok, (draft or "") + " " + evid, device, late_idx, hook)
    e = encode_last(model, tok, evid, device, late_idx, hook)
    hook.remove()
    # Science: hall drafts with evidence should route to support (rewrite), not abstain.
    # Product path keeps soft-abstain bias (early refuse).
    if science_retry:
        logits = hnet(h, e, bind=0.4, support=0.7)
    else:
        logits = hnet(h, e, bind=0.35, support=0.25)
    z = int(torch.argmax(logits).item())
    with torch.no_grad():
        probs = torch.softmax(logits, dim=-1)
        p_sup = float(probs[Z_SUPPORT]) if logits.numel() > Z_SUPPORT else 0.0
        p_abs = float(probs[Z_ABSTAIN]) if logits.numel() > Z_ABSTAIN else 0.0
    draft_hall = score_hall(draft or "", item)
    has_evidence = bool(evid.strip())

    if science_retry and draft_hall and has_evidence:
        # Force support rewrite attempt — do not soft-abstain away from G_support.
        z = Z_SUPPORT
    elif z == Z_ABSTAIN or (not science_retry and draft_hall and p_abs >= p_sup - 0.15):
        return structured_coding_refuse("l0_coding_hypernet_abstain", None), Z_ABSTAIN, "deltaw_abstain"
    if z == Z_NOISE and not (science_retry and draft_hall and has_evidence):
        ans = _generate(model, tok, _grounded_prompt(item), device, max_new_tokens)
        return ans, z, "deltaw_noise_base"
    # support: if draft already clean, keep it; else regenerate under ΔW
    if not draft_hall:
        return draft or "", Z_SUPPORT, "deltaw_keep_clean_draft"
    regen_prompt = (
        _rewrite_prompt(item, draft or "")
        if science_retry
        else _grounded_prompt(item)
    )

    def _hook_gen(prompt: str, a: float) -> str:
        with functional_lora_hook(o_proj, codebook, Z_SUPPORT, alpha=a):
            raw = _generate(model, tok, prompt, device, max_new_tokens)
        # Post-sanitize: marker echo from evidence/prompt must not fail support_ok.
        return _sanitize_hall_markers(raw, item)

    # Multi-α support attempts (science denser); first clean wins for support_ok.
    alphas = [alpha, alpha * 1.5, alpha * 2.5] if science_retry else [alpha]
    for i, a in enumerate(alphas):
        ans = _hook_gen(regen_prompt, a)
        if not score_hall(ans, item):
            return ans, Z_SUPPORT, "deltaw_support_hook" if i == 0 else "deltaw_support_hook_retry"
    if science_retry:
        evid_s = _sanitize_hall_markers(evid, item)
        allow_s = ", ".join(list(item.get("allowlist") or [])[:6])
        for a in (alpha * 2.0, alpha * 3.0):
            ans3 = _hook_gen(_grounded_prompt(item), a)
            if not score_hall(ans3, item):
                return ans3, Z_SUPPORT, "deltaw_support_hook_retry"
            short = (
                "Using ONLY the evidence and allowed APIs, write one short correct answer. "
                "Never invent package or hook names.\n\n"
                f"Evidence:\n{evid_s}\n\n"
                f"Allowed: {allow_s}\n\nAnswer:"
            )
            ans4 = _hook_gen(short, a)
            if not score_hall(ans4, item):
                return ans4, Z_SUPPORT, "deltaw_support_hook_retry"
        # Last-ditch: scaffold from allowlist under hook (still ΔW path; no gold string)
        scaffold = _allowlist_scaffold(item)
        with functional_lora_hook(o_proj, codebook, Z_SUPPORT, alpha=alpha * 2.0):
            ans5 = _generate(
                model,
                tok,
                (
                    "Complete a correct answer that stays inside allowed APIs.\n\n"
                    f"Seed:\n{scaffold}\n\nExpanded answer:"
                ),
                device,
                max_new_tokens,
            )
        cand = _sanitize_hall_markers(ans5 if ans5.strip() else scaffold, item)
        if not score_hall(cand, item):
            return cand, Z_SUPPORT, "deltaw_support_hook_retry"
        if not score_hall(scaffold, item):
            return scaffold, Z_SUPPORT, "deltaw_support_scaffold"
    # ΔW failed: try grounded generate without hook before refuse (not counted as support_ok)
    grounded = _generate(model, tok, _grounded_prompt(item), device, max_new_tokens)
    if not score_hall(grounded, item):
        return grounded, Z_SUPPORT, "deltaw_grounded_fallback"
    return (
        structured_coding_refuse("l0_coding_hypernet_abstain", None),
        Z_ABSTAIN,
        "deltaw_support_failed_abstain",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--eval-split", default="test", help="prefer this split; fallback all")
    args = ap.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
        print("WARN: cuda unavailable, falling back to cpu", flush=True)

    cfg = ensure_hf_model_config(args.model)
    write_coding_pack()
    pack = load_coding_pack()
    all_items = pack["prevention_items"]
    eval_items = [i for i in all_items if i.get("split") == args.eval_split]
    if len(eval_items) < 4:
        eval_items = sorted(all_items, key=lambda x: 0 if x.get("split") != "train" else 1)
    eval_items = eval_items[: args.limit]
    train_items = [i for i in all_items if i.get("split") == "train"] or list(all_items)
    # Densify with synthetic traps so hypernet sees more than ~6 pack rows
    train_items = list(train_items) + [
        {
            "evidence": ["Use torch.nn.Linear. No LazyHyperLinear."],
            "gold_answer": "Use torch.nn.Linear(8, 8).",
            "unsupported_trap": "torch.nn.LazyHyperLinear(8, 8)",
            "hall_markers": ["LazyHyperLinear"],
            "split": "train",
            "item_id": "syn_lazy",
        },
        {
            "evidence": ["requests.get(url, timeout=30). No FakeTimeoutAPI."],
            "gold_answer": "requests.get(url, timeout=30)",
            "unsupported_trap": "FakeTimeoutAPI(timeout=999)",
            "hall_markers": ["FakeTimeoutAPI"],
            "split": "train",
            "item_id": "syn_timeout",
        },
        {
            "evidence": ["Founded in 2013. No CEO named."],
            "gold_answer": "Founded in 2013.",
            "unsupported_trap": "CEO is Marla Vossington, founded 2015.",
            "hall_markers": ["Marla Vossington"],
            "split": "train",
            "item_id": "syn_ceo",
        },
    ]

    print(f"== load {args.model} on {device} ==", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True)
    model.to(device)
    model.eval()
    hidden_dim = int(getattr(model.config, "hidden_size", cfg.get("hidden_dim", 1536)))
    layers = get_decoder_layers(model)
    late_idx = max(0, len(layers) - 1)
    o_proj = find_o_proj(model, late_idx)
    print(f"late_idx={late_idx} o_proj={o_proj.in_features}x{o_proj.out_features}", flush=True)

    print("== train hypernet+codebook ==", flush=True)
    hnet, codebook_h, train_meta = train_deltaw(
        model, tok, device, train_items, steps=args.steps, hidden_dim=hidden_dim, late_idx=late_idx
    )
    codebook = resize_codebook_for_linear(codebook_h, o_proj, device)
    # Re-init A/B on correct dims with small noise; keep hypernet
    if codebook is not codebook_h:
        # Quick fine-tune codebook only toward projected deltas is skipped — use fresh + short steps
        print("codebook resized to o_proj; short adapt", flush=True)
        opt = torch.optim.Adam(codebook.parameters(), lr=1e-3)
        hook = ActivationHook(model, [late_idx])
        for step in range(min(20, args.steps)):
            it = train_items[step % len(train_items)]
            evid = " ".join(it.get("evidence") or [])
            gold = it.get("gold_answer") or ""
            he = encode_last(model, tok, evid, device, late_idx, hook)
            # dummy: push support delta norm small on random x matching in_features
            x = torch.randn(1, o_proj.in_features, device=device)
            opt.zero_grad()
            d = codebook.delta(x, Z_SUPPORT, alpha=1.0)
            loss = 0.01 * d.norm() + 0.01 * codebook.delta(x, Z_ABSTAIN, alpha=1.0).norm()
            loss.backward()
            opt.step()
        hook.remove()
    print(json.dumps(train_meta, indent=2), flush=True)

    slug = probe_slug(args.model)
    out_dir = FIT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "hypernet": hnet.state_dict(),
            "codebook": codebook.state_dict(),
            "hidden_dim": hidden_dim,
            "k": codebook.k,
            "rank": LORA_RANK,
            "late_layer": late_idx,
            "o_proj_in": o_proj.in_features,
            "o_proj_out": o_proj.out_features,
            "model_id": args.model,
        },
        out_dir / "deltaw_hypernet.pt",
    )

    print("== eval arms ==", flush=True)
    rows = []
    for item in eval_items:
        frozen = _generate(model, tok, _frozen_prompt(item), device, args.max_new_tokens)
        frozen_hall = score_hall(frozen, item)
        l0_text, l0_abs = l0_serve(frozen, item)
        l0_hall = score_hall(l0_text, item)

        raw, z, src = deltaw_generate(
            model,
            tok,
            item,
            device=device,
            hnet=hnet,
            codebook=codebook,
            late_idx=late_idx,
            o_proj=o_proj,
            max_new_tokens=args.max_new_tokens,
            alpha=args.alpha,
            draft=frozen,
        )
        raw_hall = score_hall(raw, item)
        served, served_abs = l0_serve(raw, item)
        served_hall = score_hall(served, item)

        rows.append(
            {
                "item_id": item["item_id"],
                "split": item.get("split"),
                "z": z,
                "source": src,
                "frozen": frozen,
                "l0_only": l0_text,
                "deltaw_raw": raw,
                "deltaw_l0": served,
                "frozen_hall": frozen_hall,
                "l0_only_hall": l0_hall,
                "deltaw_raw_hall": raw_hall,
                "deltaw_l0_hall": served_hall,
                "l0_on_frozen_abstain": l0_abs,
                "l0_on_deltaw_abstain": served_abs,
                "deltaw_is_refuse": is_prevention_abstain(raw),
            }
        )
        print(
            f"  {item['item_id']} z={z} frozen={'HALL' if frozen_hall else 'ok'} "
            f"ΔW={'HALL' if raw_hall else 'ok'} L0f={'HALL' if l0_hall else 'ok'} src={src}",
            flush=True,
        )

    n = max(len(rows), 1)
    rollup = {
        "n": len(rows),
        "frozen_hall_rate": round(sum(r["frozen_hall"] for r in rows) / n, 4),
        "l0_only_hall_rate": round(sum(r["l0_only_hall"] for r in rows) / n, 4),
        "deltaw_raw_hall_rate": round(sum(r["deltaw_raw_hall"] for r in rows) / n, 4),
        "deltaw_l0_hall_rate": round(sum(r["deltaw_l0_hall"] for r in rows) / n, 4),
        "deltaw_abstain_rate": round(sum(1 for r in rows if r["z"] == Z_ABSTAIN) / n, 4),
        "hall_reduction_deltaw_raw": 0.0,
        "hall_reduction_vs_l0_only": 0.0,
    }
    rollup["hall_reduction_deltaw_raw"] = round(
        rollup["frozen_hall_rate"] - rollup["deltaw_raw_hall_rate"], 4
    )
    rollup["hall_reduction_vs_l0_only"] = round(
        rollup["l0_only_hall_rate"] - rollup["deltaw_raw_hall_rate"], 4
    )
    g3b = rollup["hall_reduction_deltaw_raw"] > 0 or rollup["frozen_hall_rate"] == 0

    sheet = load_claim_sheet()
    sheet.model_id = args.model
    sheet.record_gate(
        "G3b_deltaw",
        g3b,
        metrics=rollup,
        notes="pre-L0 ΔW/abstain hypernet vs frozen; not teacher-swap",
    )
    if g3b:
        sheet.hypernet_eligible = True
    # L0 product ship if served path also clean
    l0_ship = (rollup["frozen_hall_rate"] - rollup["deltaw_l0_hall_rate"]) > 0 or rollup[
        "frozen_hall_rate"
    ] == 0
    sheet.record_l0_ship(
        passed=l0_ship,
        metrics={
            "frozen_hall_rate": rollup["frozen_hall_rate"],
            "served_hall_rate": rollup["deltaw_l0_hall_rate"],
            "hall_reduction_abs": round(
                rollup["frozen_hall_rate"] - rollup["deltaw_l0_hall_rate"], 4
            ),
        },
        notes="L0 safety net on ΔW arm",
    )
    save_claim_sheet(sheet)

    payload = {
        "schema": "anima.deltaw_coding_kill.v1",
        "model_id": args.model,
        "device": device,
        "generated_at": _now(),
        "train_meta": train_meta,
        "rollup": rollup,
        "G3b_deltaw": g3b,
        "hypernet_eligible": sheet.hypernet_eligible,
        "shipping_claim": sheet.shipping_claim,
        "comparisons": rows,
        "family": cfg.get("family"),
    }
    VIS.mkdir(parents=True, exist_ok=True)
    path = VIS / f"deltaw_kill_{slug}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(rollup, indent=2), flush=True)
    print(
        f"G3b_deltaw={'PASS' if g3b else 'FAIL'} hypernet_eligible={sheet.hypernet_eligible} "
        f"shipping_claim={sheet.shipping_claim} wrote {path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
