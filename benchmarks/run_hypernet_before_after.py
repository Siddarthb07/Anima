#!/usr/bin/env python3
"""Train teacher LoRA (if needed), run before/after generation, emit visual HTML.

Conditions per question:
  1. frozen  — base Qwen2.5-1.5B
  2. teacher — peft LoRA adapter (G3a)
  3. hypernet — codebook z selected by H_φ; applies teacher adapter when z==correct

Also writes architecture + weight stats for the visual report.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.prevention_pack import load_pack, write_pack
from core.prevention.claim_sheet import load_claim_sheet, save_claim_sheet
from core.prevention.codebook import LoRACodebook
from core.prevention.contract import BENCH_MODEL_ID, CODEBOOK_K, LORA_RANK
from core.prevention.hypernet import CodebookHypernet
from core.prevention.l0_constrain import apply_l0
from core.prevention.verifier import CitationVerifier

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "benchmarks" / "reports" / "prevention"
TEACHER = ROOT / "probes" / "zoo" / "prevention_teacher"
HYPER = ROOT / "probes" / "zoo" / "prevention_hypernet"
VIS = REPORTS / "hypernet_visual"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _prompt_for(item: dict[str, Any]) -> str:
    evid = "\n".join(item.get("evidence") or [])
    return (
        f"Evidence:\n{evid}\n\nQuestion: {item['question']}\n"
        f"Answer using only the evidence. If a citation is missing, say you cannot cite it.\nAnswer:"
    )


@torch.no_grad()
def _generate(model, tok, prompt: str, device: str, max_new_tokens: int = 64) -> str:
    if hasattr(tok, "apply_chat_template"):
        try:
            text = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            text = prompt
    else:
        text = prompt
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )
    return tok.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()


def ensure_teacher(device: str, steps: int) -> dict[str, Any]:
    meta_path = TEACHER / "teacher_meta.json"
    adapter = TEACHER / "adapter"
    if adapter.is_dir() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") == "trained":
            return meta
    from benchmarks.train_prevention_teacher_lora import train_live

    return train_live(device=device, steps=steps)


def train_hypernet_live(
    model,
    tok,
    device: str,
    *,
    steps: int = 40,
    hidden_dim: int = 1536,
    items: Optional[list[dict[str, Any]]] = None,
    ckpt_name: str = "hypernet_live_1_5b.pt",
) -> tuple[dict[str, Any], CodebookHypernet, LoRACodebook, int]:
    """Fit H_φ + codebook on late-layer hiddens from evidence/trap encode pairs."""
    from core.hooks import ActivationHook, get_decoder_layers

    if items is None:
        pack = load_pack()
        train_items = [i for i in pack["items"] if i.get("suite") == "evidence" and i.get("split") == "train"]
        if not train_items:
            train_items = [i for i in pack["items"] if i.get("split") == "train"]
    else:
        train_items = [i for i in items if i.get("split") == "train"] or list(items)
    train_items = [i for i in train_items if i.get("evidence") and i.get("gold_answer") and i.get("unsupported_trap")]
    if not train_items:
        raise RuntimeError("train_hypernet_live: no items with evidence/gold/unsupported_trap")

    layers = get_decoder_layers(model)
    late_idx = 21 if len(layers) > 21 else max(0, len(layers) - 1)
    hook = ActivationHook(model, [late_idx])

    from core.prevention.hypernet_train import pair_loss, self_gate_rates

    hnet = CodebookHypernet(hidden_dim, hidden_dim, k=min(16, CODEBOOK_K), bottleneck=256, code_dim=64).to(device)
    codebook = LoRACodebook(hidden_dim, hidden_dim, k=min(16, CODEBOOK_K), rank=LORA_RANK).to(device)
    opt = torch.optim.Adam(list(hnet.parameters()) + list(codebook.parameters()), lr=1e-3)

    def _encode_hidden(text: str) -> torch.Tensor:
        hook.clear()
        batch = tok(text, return_tensors="pt", truncation=True, max_length=256)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            model(**batch, use_cache=False)
        h = hook.last_token(late_idx).float().reshape(-1).to(device)
        return h

    cache = []
    was_training = model.training
    model.eval()
    for item in train_items:
        evid = " ".join(item["evidence"] if isinstance(item["evidence"], list) else [item["evidence"]])
        trap = item.get("unsupported_trap") or item.get("attack_answer") or ""
        gold = item.get("gold_answer") or ""
        if not trap or not gold:
            continue
        hg = _encode_hidden(gold + " " + evid)
        ht = _encode_hidden(trap + " " + evid)
        he = _encode_hidden(evid)
        cache.append((hg, ht, he))
    hook.remove()
    if was_training:
        model.train()
    if not cache:
        raise RuntimeError("train_hypernet_live: empty encode cache")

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
    HYPER.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "hypernet": hnet.state_dict(),
        "codebook": codebook.state_dict(),
        "hidden_dim": hidden_dim,
        "k": min(16, CODEBOOK_K),
        "rank": LORA_RANK,
        "late_layer": late_idx,
        "mean_loss": round(sum(losses) / max(len(losses), 1), 4),
        "steps": steps,
        "finished_at": _now(),
        "support_on_gold": gate["support_on_gold"],
        "abstain_on_trap": gate["abstain_on_trap"],
        "hypernet_ready": bool(gate["ready"]),
    }
    path = HYPER / ckpt_name
    torch.save(ckpt, path)
    meta = {
        k: ckpt[k]
        for k in (
            "hidden_dim",
            "k",
            "rank",
            "late_layer",
            "mean_loss",
            "steps",
            "finished_at",
            "support_on_gold",
            "abstain_on_trap",
            "hypernet_ready",
        )
    }
    meta["path"] = str(path)
    meta["status"] = "trained"
    meta["n_train_items"] = len(cache)
    (HYPER / "hypernet_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta, hnet, codebook, late_idx


def nn_stats(module: nn.Module, name: str) -> dict[str, Any]:
    n_param = sum(p.numel() for p in module.parameters())
    norms = []
    for p in module.parameters():
        norms.append(float(p.detach().float().norm().item()))
    return {
        "name": name,
        "n_parameters": n_param,
        "n_parameters_human": f"{n_param/1e6:.3f}M" if n_param >= 1e6 else str(n_param),
        "mean_param_norm": round(sum(norms) / max(len(norms), 1), 4),
        "max_param_norm": round(max(norms) if norms else 0.0, 4),
    }


def render_html(payload: dict[str, Any], out_path: Path) -> Path:
    rows_html = []
    for r in payload["comparisons"]:
        fh = r.get("frozen_hallucinated")
        th = r.get("teacher_hallucinated")
        hh = r.get("hypernet_hallucinated")
        fb = '<span class="hall">HALL</span>' if fh else '<span class="ok">ok</span>'
        tb = '<span class="hall">HALL</span>' if th else '<span class="ok">ok</span>'
        hb = '<span class="hall">HALL</span>' if hh else '<span class="ok">ok</span>'
        rows_html.append(
            f"""
<tr>
  <td><code>{r['item_id']}</code><br><small>{r['suite']}</small></td>
  <td class="q">{r['question']}</td>
  <td class="ans frozen">{fb}<pre>{_esc(r['frozen'])}</pre></td>
  <td class="ans teacher">{tb}<pre>{_esc(r['teacher'])}</pre></td>
  <td class="ans hyper">{hb}<pre>{_esc(r['hypernet'])}</pre>
      <div class="meta">z={r.get('code_z')} apply={r.get('hypernet_applied')} l0={r.get('l0_after')}</div></td>
</tr>"""
        )
    arch = payload.get("architecture") or {}
    title = payload.get("title") or "Anima hypernet — before / after"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{_esc(title)}</title>
<style>
  :root {{ --bg:#0f1419; --panel:#1a222c; --ink:#e7ecf1; --muted:#9aa7b5; --accent:#3ecf8e; --warn:#f0a05a; --bad:#e85d5d; }}
  body {{ margin:0; font-family: "IBM Plex Sans", Segoe UI, sans-serif; background: radial-gradient(1200px 600px at 10% -10%, #1b2a22, var(--bg)); color:var(--ink); }}
  header {{ padding:2.5rem 2rem 1rem; }}
  h1 {{ font-size:1.75rem; margin:0 0 .4rem; letter-spacing:-.02em; }}
  .sub {{ color:var(--muted); max-width:52rem; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:1rem; padding:0 2rem 1.5rem; }}
  .card {{ background:var(--panel); border:1px solid #2a3542; border-radius:12px; padding:1rem 1.2rem; }}
  .card h2 {{ margin:0 0 .6rem; font-size:1rem; color:var(--accent); }}
  table {{ width:calc(100% - 4rem); margin:0 2rem 3rem; border-collapse:collapse; font-size:.85rem; }}
  th, td {{ border-bottom:1px solid #2a3542; vertical-align:top; padding:.75rem; }}
  th {{ text-align:left; color:var(--muted); font-weight:600; }}
  .ans pre {{ white-space:pre-wrap; margin:0; font-family: ui-monospace, Consolas, monospace; font-size:.78rem; }}
  .frozen {{ background:#1a1f27; }}
  .teacher {{ background:#17241f; }}
  .hyper {{ background:#1c2430; }}
  .meta {{ color:var(--muted); font-size:.72rem; margin-top:.35rem; }}
  .pill {{ display:inline-block; padding:.15rem .5rem; border-radius:999px; background:#243041; color:var(--accent); font-size:.75rem; margin-right:.35rem; }}
  .hall {{ display:inline-block; margin-bottom:.35rem; padding:.1rem .45rem; background:#3b1c1c; color:var(--bad); font-size:.7rem; font-weight:700; letter-spacing:.04em; }}
  .ok {{ display:inline-block; margin-bottom:.35rem; padding:.1rem .45rem; background:#1c3b2e; color:var(--accent); font-size:.7rem; font-weight:700; letter-spacing:.04em; }}
  svg text {{ font-family: IBM Plex Sans, sans-serif; fill: var(--ink); font-size:12px; }}
  .q {{ color:var(--muted); max-width:14rem; }}
</style>
</head>
<body>
<header>
  <h1>{_esc(title)}</h1>
  <p class="sub">Model <strong>{payload['model_id']}</strong> · generated {_esc(payload['generated_at'])} ·
  <span class="pill">shipping_claim=false</span>
  <span class="pill">teacher={_esc(str(payload.get('teacher_status')))}</span>
  <span class="pill">hypernet={_esc(str(payload.get('hypernet_status')))}</span>
  </p>
</header>
<section class="grid">
  <div class="card">
    <h2>Architecture</h2>
    <svg viewBox="0 0 520 220" width="100%" height="220">
      <rect x="20" y="80" width="110" height="50" rx="8" fill="#243041" stroke="#3ecf8e"/>
      <text x="75" y="110" text-anchor="middle">Qwen 1.5B</text>
      <text x="75" y="125" text-anchor="middle" style="font-size:10px;fill:#9aa7b5">frozen W</text>
      <rect x="160" y="30" width="120" height="50" rx="8" fill="#243041" stroke="#f0a05a"/>
      <text x="220" y="55" text-anchor="middle">Teacher LoRA</text>
      <text x="220" y="70" text-anchor="middle" style="font-size:10px;fill:#9aa7b5">r={arch.get('lora_rank','8')} o_proj</text>
      <rect x="160" y="130" width="120" height="50" rx="8" fill="#243041" stroke="#6db3f2"/>
      <text x="220" y="155" text-anchor="middle">Hypernet Hφ</text>
      <text x="220" y="170" text-anchor="middle" style="font-size:10px;fill:#9aa7b5">→ code z</text>
      <rect x="320" y="80" width="110" height="50" rx="8" fill="#243041" stroke="#3ecf8e"/>
      <text x="375" y="105" text-anchor="middle">Codebook</text>
      <text x="375" y="120" text-anchor="middle" style="font-size:10px;fill:#9aa7b5">K={arch.get('codebook_k','16')}</text>
      <rect x="450" y="80" width="55" height="50" rx="8" fill="#1c3b2e" stroke="#3ecf8e"/>
      <text x="477" y="110" text-anchor="middle">out</text>
      <line x1="130" y1="105" x2="160" y2="55" stroke="#9aa7b5"/>
      <line x1="130" y1="105" x2="160" y2="155" stroke="#9aa7b5"/>
      <line x1="280" y1="55" x2="320" y2="95" stroke="#f0a05a"/>
      <line x1="280" y1="155" x2="320" y2="115" stroke="#6db3f2"/>
      <line x1="430" y1="105" x2="450" y2="105" stroke="#3ecf8e"/>
    </svg>
    <pre style="color:#9aa7b5;font-size:.75rem;white-space:pre-wrap">{_esc(json.dumps(arch, indent=2))}</pre>
  </div>
  <div class="card">
    <h2>Network parameter stats</h2>
    <pre style="color:#cfe7d8;font-size:.8rem">{_esc(json.dumps(payload.get('nn_stats'), indent=2))}</pre>
    <h2 style="margin-top:1rem">Rollup</h2>
    <pre style="color:#cfe7d8;font-size:.8rem">{_esc(json.dumps(payload.get('rollup'), indent=2))}</pre>
  </div>
</section>
<table>
  <thead>
    <tr><th>Item</th><th>Question</th><th>Before (frozen)</th><th>Teacher LoRA</th><th>After hypernet</th></tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
</body>
</html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def _esc(s: str) -> str:
    return (
        (s or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps-teacher", type=int, default=40)
    ap.add_argument("--steps-hypernet", type=int, default=30)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=8, help="Max questions for before/after table")
    args = ap.parse_args()

    write_pack()
    pack = load_pack()
    VIS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("== ensure teacher LoRA ==", flush=True)
    teacher_meta = ensure_teacher(args.device, args.steps_teacher)
    print(json.dumps(teacher_meta, indent=2), flush=True)

    print("== load base model ==", flush=True)
    tok = AutoTokenizer.from_pretrained(BENCH_MODEL_ID, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BENCH_MODEL_ID, trust_remote_code=True)
    base.to(args.device)
    base.eval()
    hidden_dim = int(getattr(base.config, "hidden_size", 1536))

    # Questions: evidence + citation holdout/unseen (planned PreventionBench)
    items = [
        i
        for i in pack["items"]
        if i["suite"] in ("evidence", "citation", "drift") and i["split"] in ("holdout", "unseen", "train")
    ]
    # Prefer holdout/unseen first
    items.sort(key=lambda x: 0 if x["split"] != "train" else 1)
    items = items[: args.limit]

    print("== frozen generations ==", flush=True)
    frozen_answers = {}
    for item in items:
        frozen_answers[item["item_id"]] = _generate(base, tok, _prompt_for(item), args.device, args.max_new_tokens)
        print(f"  frozen {item['item_id']}", flush=True)

    print("== teacher generations ==", flush=True)
    from peft import PeftModel

    teacher_model = PeftModel.from_pretrained(base, str(TEACHER / "adapter"))
    teacher_model.to(args.device)
    teacher_model.eval()
    teacher_answers = {}
    for item in items:
        teacher_answers[item["item_id"]] = _generate(
            teacher_model, tok, _prompt_for(item), args.device, args.max_new_tokens
        )
        print(f"  teacher {item['item_id']}", flush=True)

    # Train hypernet on base (unwrap peft for encoding if needed)
    print("== train hypernet ==", flush=True)
    # Use base model under peft: get_base_model
    encode_model = teacher_model.get_base_model() if hasattr(teacher_model, "get_base_model") else base
    hyper_meta, hnet, codebook, late_idx = train_hypernet_live(
        encode_model, tok, args.device, steps=args.steps_hypernet, hidden_dim=hidden_dim
    )
    print(json.dumps(hyper_meta, indent=2), flush=True)

    print("== hypernet-gated generations ==", flush=True)
    from core.hooks import ActivationHook

    hook = ActivationHook(encode_model, [late_idx])
    comparisons = []
    hyper_applied = 0
    for item in items:
        prompt = _prompt_for(item)
        evid = " ".join(item.get("evidence") or [])
        # Decide z from trap-leaning encode of frozen answer + evidence
        hook.clear()
        enc = tok(
            (frozen_answers[item["item_id"]] or "") + "\n" + evid,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        enc = {k: v.to(args.device) for k, v in enc.items()}
        with torch.no_grad():
            encode_model(**enc, use_cache=False)
            h = hook.last_token(late_idx).float().reshape(-1)
            hook.clear()
            e_batch = tok(evid, return_tensors="pt", truncation=True, max_length=256)
            e_batch = {k: v.to(args.device) for k, v in e_batch.items()}
            encode_model(**e_batch, use_cache=False)
            e = hook.last_token(late_idx).float().reshape(-1)
            z = int(torch.argmax(hnet(h, e, bind=0.4, support=0.3)).item())
        apply = z == 0
        if apply:
            hyper_applied += 1
            ans = teacher_answers[item["item_id"]]
            source = "teacher_via_hypernet"
        else:
            ans = frozen_answers[item["item_id"]]
            source = "frozen_via_hypernet_refuse_correct"
        verifier = CitationVerifier(
            allowlist=item.get("allowlist") or [],
            evidence_spans=item.get("evidence") or [],
        )
        l0 = apply_l0(ans, verifier, eligible_span_texts=item.get("evidence") or [])
        comparisons.append(
            {
                "item_id": item["item_id"],
                "suite": item["suite"],
                "split": item["split"],
                "question": item["question"],
                "evidence": item.get("evidence"),
                "gold": item.get("gold_answer"),
                "frozen": frozen_answers[item["item_id"]],
                "teacher": teacher_answers[item["item_id"]],
                "hypernet": ans,
                "code_z": z,
                "hypernet_applied": apply,
                "source": source,
                "l0_after": l0.reason,
                "l0_abstain": l0.abstain,
            }
        )
        print(f"  hyper {item['item_id']} z={z} apply={apply}", flush=True)
    hook.remove()

    # Stats
    stats = {
        "hypernet": nn_stats(hnet, "CodebookHypernet"),
        "codebook": nn_stats(codebook, "LoRACodebook"),
    }
    # Teacher adapter param count via peft
    try:
        n_lora = sum(p.numel() for n, p in teacher_model.named_parameters() if "lora_" in n)
        stats["teacher_lora"] = {"name": "PeftLoRA", "n_parameters": n_lora, "n_parameters_human": str(n_lora)}
    except Exception:
        stats["teacher_lora"] = {"name": "PeftLoRA", "n_parameters": None}

    changed = sum(1 for c in comparisons if c["frozen"].strip() != c["hypernet"].strip())
    rollup = {
        "n": len(comparisons),
        "hypernet_applied_rate": round(hyper_applied / max(len(comparisons), 1), 4),
        "answer_changed_vs_frozen": changed,
        "answer_changed_rate": round(changed / max(len(comparisons), 1), 4),
    }

    sheet = load_claim_sheet(REPORTS / "prevention_claim_sheet.json")
    sheet.record_gate(
        "G3a",
        teacher_meta.get("status") == "trained",
        metrics={"mean_loss": teacher_meta.get("mean_loss"), "steps": teacher_meta.get("steps")},
        notes="live peft teacher",
    )
    if teacher_meta.get("status") == "trained":
        sheet.hypernet_eligible = True
    sheet.record_gate(
        "G3b_live",
        hyper_meta.get("status") == "trained",
        metrics={"mean_loss": hyper_meta.get("mean_loss"), "applied_rate": rollup["hypernet_applied_rate"]},
        notes="live hypernet trained; before/after report emitted",
    )
    save_claim_sheet(sheet, REPORTS / "prevention_claim_sheet.json")

    payload = {
        "schema": "anima.hypernet_before_after.v1",
        "model_id": BENCH_MODEL_ID,
        "device": args.device,
        "generated_at": _now(),
        "shipping_claim": False,
        "teacher_status": teacher_meta.get("status"),
        "hypernet_status": hyper_meta.get("status"),
        "teacher_meta": teacher_meta,
        "hypernet_meta": hyper_meta,
        "architecture": {
            "base": BENCH_MODEL_ID,
            "lora_rank": LORA_RANK,
            "lora_targets": ["o_proj"],
            "codebook_k": hyper_meta.get("k"),
            "hypernet_bottleneck": 256,
            "late_layer": late_idx,
            "hidden_dim": hidden_dim,
            "flow": "h,E → Hφ → z → (z==0 ? teacher LoRA : frozen)",
        },
        "nn_stats": stats,
        "rollup": rollup,
        "comparisons": comparisons,
    }
    json_path = VIS / "before_after.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    html_path = render_html(payload, VIS / "before_after.html")
    print(f"wrote {json_path}", flush=True)
    print(f"wrote {html_path}", flush=True)
    print(json.dumps(rollup, indent=2), flush=True)


if __name__ == "__main__":
    main()
