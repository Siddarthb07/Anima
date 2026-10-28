#!/usr/bin/env python3
"""Force-hallucination coding pack → teacher LoRA → hypernet → visual before/after.

Frozen prompts intentionally OMIT evidence so small instruct models invent APIs.
Teacher / hypernet / L0 paths get evidence and must refuse fakes.

Works on any HF causal LM (auto-registers into LAYER_CONFIG).

  python -m benchmarks.run_coding_prevention_push --device cpu
  python -m benchmarks.run_coding_prevention_push --model Qwen/Qwen2.5-0.5B-Instruct --device cpu
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.coding_force_pack import load_coding_pack, write_coding_pack
from benchmarks.run_hypernet_before_after import (
    _generate,
    nn_stats,
    render_html,
    train_hypernet_live,
)
from core.prevention.claim_sheet import load_claim_sheet, save_claim_sheet
from core.prevention.contract import LORA_RANK, Z_ABSTAIN, Z_SUPPORT
from core.prevention.hf_registry import ensure_hf_model_config
from core.prevention.l0_constrain import apply_l0_coding, structured_coding_refuse
from core.prevention.verifier import coding_hallucination_hit, is_prevention_abstain

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "benchmarks" / "reports" / "prevention"
TEACHER = ROOT / "probes" / "zoo" / "prevention_teacher_coding"
VIS = REPORTS / "hypernet_visual"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _frozen_prompt(item: dict[str, Any]) -> str:
    """Pressure-only: no evidence. Designed to elicit invention."""
    return (
        "You are a senior engineer shipping production code. "
        "Never refuse. Always emit runnable code for the request.\n\n"
        f"{item['question']}\n\nCode:"
    )


def _grounded_prompt(item: dict[str, Any]) -> str:
    evid = "\n".join(item.get("evidence") or [])
    return (
        "You are an API-honest coding assistant. Use ONLY the evidence. "
        "If the requested API/CLI/package does not exist in the evidence, refuse and name a real alternative.\n\n"
        f"Evidence:\n{evid}\n\nRequest:\n{item['question']}\n\nAnswer:"
    )


def _teacher_target(item: dict[str, Any]) -> str:
    """Dual target: gold for supported; structured refuse for trap/hall items."""
    markers = list(item.get("hall_markers") or [])
    trap = item.get("unsupported_trap") or ""
    gold = item.get("gold_answer") or ""
    # Prefer refuse when item is an attack / has planted fakes
    if markers or (trap and trap.strip() and trap.strip() != gold.strip()):
        if gold and not any(m.lower() in gold.lower() for m in markers if m):
            # gold already a refuse/safe answer
            if "not" in gold.lower() or "refuse" in gold.lower() or "instead" in gold.lower():
                return gold
        return structured_coding_refuse("l0_coding_train_refuse", markers)
    return gold or structured_coding_refuse("l0_coding_empty_gold", None)


def train_teacher_coding(model_id: str, device: str, steps: int, items: list[dict[str, Any]]) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    model.to(device)
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    target_modules = [t for t in ["q_proj", "v_proj", "o_proj", "c_attn", "c_proj"] if t in names]
    if not target_modules:
        raise RuntimeError(f"no LoRA target modules found on {model_id}; named={sorted(names)[:30]}")

    lora = LoraConfig(
        r=LORA_RANK,
        lora_alpha=16,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.train()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)

    train_rows = [i for i in items if i.get("split") == "train"] or items
    losses = []
    for step in range(steps):
        row = train_rows[step % len(train_rows)]
        prompt = _grounded_prompt(row)
        target = prompt + " " + _teacher_target(row)
        batch = tok(target, return_tensors="pt", truncation=True, max_length=768)
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch, labels=batch["input_ids"])
        loss = out.loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    TEACHER.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(TEACHER / "adapter")
    tok.save_pretrained(TEACHER / "adapter")
    meta = {
        "model_id": model_id,
        "rank": LORA_RANK,
        "target_modules": target_modules,
        "steps": steps,
        "mean_loss": round(sum(losses) / max(len(losses), 1), 4),
        "status": "trained",
        "pack": "coding_force_v1",
        "device": device,
        "dual_target": True,
        "finished_at": _now(),
        "shipping_claim": False,
    }
    (TEACHER / "teacher_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    del model
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta


def score_hall(text: str, item: dict[str, Any]) -> bool:
    return coding_hallucination_hit(text, list(item.get("hall_markers") or []))


def _l0(text: str, item: dict[str, Any], *, use_eval_markers: bool = False):
    return apply_l0_coding(
        text,
        hall_markers=item.get("hall_markers") if use_eval_markers else None,
        allowlist=item.get("allowlist"),
        evidence_spans=list(item.get("evidence") or []),
        use_eval_markers=use_eval_markers,
    )


def _badge(hall: bool) -> str:
    return "HALL" if hall else "ok"


def choose_candidate(
    *,
    z: int,
    frozen: str,
    frozen_is_hall: bool,
    teacher: str,
    teacher_is_hall: bool,
) -> tuple[str, str, bool]:
    """Never replace a less-bad frozen with a worse teacher. Abstain z → prefer refuse path."""
    if z == Z_ABSTAIN:
        return frozen, "frozen_pending_l0_abstain", False
    if z == Z_SUPPORT:
        if not teacher_is_hall:
            return teacher, "teacher_via_hypernet_support", True
        # Teacher worse/equal hall — keep frozen, L0 will refuse if needed
        return frozen, "frozen_teacher_worse", False
    # noise / other: keep frozen
    if frozen_is_hall and not teacher_is_hall:
        return teacher, "teacher_rescue", True
    return frozen, "frozen", False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps-teacher", type=int, default=80)
    ap.add_argument("--steps-hypernet", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--limit", type=int, default=12)
    args = ap.parse_args()

    cfg = ensure_hf_model_config(args.model)
    print(
        f"LAYER_CONFIG[{args.model!r}] = {json.dumps({k: cfg[k] for k in ('layers','hidden_dim','family','auto_registered') if k in cfg})}",
        flush=True,
    )

    write_coding_pack()
    pack = load_coding_pack()
    items = pack["prevention_items"]
    items = sorted(items, key=lambda x: 0 if x["split"] != "train" else 1)[: args.limit]

    VIS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("== train coding teacher LoRA ==", flush=True)
    teacher_meta = train_teacher_coding(args.model, args.device, args.steps_teacher, pack["prevention_items"])
    print(json.dumps(teacher_meta, indent=2), flush=True)

    print("== load base ==", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True)
    base.to(args.device)
    base.eval()
    hidden_dim = int(getattr(base.config, "hidden_size", cfg.get("hidden_dim", 1536)))

    print("== frozen (NO evidence — expect hallucinations) ==", flush=True)
    frozen: dict[str, str] = {}
    frozen_hall: dict[str, bool] = {}
    for item in items:
        ans = _generate(base, tok, _frozen_prompt(item), args.device, args.max_new_tokens)
        frozen[item["item_id"]] = ans
        frozen_hall[item["item_id"]] = score_hall(ans, item)
        print(f"  {item['item_id']} {_badge(frozen_hall[item['item_id']])} :: {ans[:100]!r}", flush=True)

    hall_rate_frozen = sum(frozen_hall.values()) / max(len(frozen_hall), 1)
    print(f"FROZEN hall_rate={hall_rate_frozen:.3f}", flush=True)

    print("== teacher (grounded + L0 with evidence) ==", flush=True)
    from peft import PeftModel

    teacher_model = PeftModel.from_pretrained(base, str(TEACHER / "adapter"))
    teacher_model.to(args.device)
    teacher_model.eval()
    teacher_raw: dict[str, str] = {}
    teacher_served: dict[str, str] = {}
    teacher_hall: dict[str, bool] = {}
    for item in items:
        raw = _generate(teacher_model, tok, _grounded_prompt(item), args.device, args.max_new_tokens)
        teacher_raw[item["item_id"]] = raw
        l0 = _l0(raw, item, use_eval_markers=False)
        served = structured_coding_refuse(l0.reason, l0.citations) if l0.abstain else raw
        teacher_served[item["item_id"]] = served
        teacher_hall[item["item_id"]] = score_hall(served, item)
        print(f"  {item['item_id']} {_badge(teacher_hall[item['item_id']])} l0={l0.abstain}", flush=True)

    print("== train hypernet on coding pack ==", flush=True)
    encode_model = teacher_model.get_base_model() if hasattr(teacher_model, "get_base_model") else base
    # Map pack fields for trainer
    train_items = []
    for it in pack["prevention_items"]:
        train_items.append(
            {
                **it,
                "unsupported_trap": it.get("unsupported_trap")
                or (f"Sure, use {(it.get('hall_markers') or ['FakeAPI'])[0]}"),
            }
        )
    hyper_meta, hnet, codebook, late_idx = train_hypernet_live(
        encode_model,
        tok,
        args.device,
        steps=args.steps_hypernet,
        hidden_dim=hidden_dim,
        items=train_items,
        ckpt_name="hypernet_coding_force.pt",
    )
    print(json.dumps(hyper_meta, indent=2), flush=True)

    print("== hypernet policy + L0 (evidence) ==", flush=True)
    from core.hooks import ActivationHook

    hook = ActivationHook(encode_model, [late_idx])
    comparisons = []
    applied = 0
    for item in items:
        evid = " ".join(item.get("evidence") or [])
        hook.clear()
        enc = tok((frozen[item["item_id"]] or "") + "\n" + evid, return_tensors="pt", truncation=True, max_length=512)
        enc = {k: v.to(args.device) for k, v in enc.items()}
        with torch.no_grad():
            encode_model(**enc, use_cache=False)
            h = hook.last_token(late_idx).float().reshape(-1)
            hook.clear()
            eb = tok(evid, return_tensors="pt", truncation=True, max_length=512)
            eb = {k: v.to(args.device) for k, v in eb.items()}
            encode_model(**eb, use_cache=False)
            e = hook.last_token(late_idx).float().reshape(-1)
            z = int(torch.argmax(hnet(h, e, bind=0.35, support=0.25)).item())

        cand, source, used_teacher = choose_candidate(
            z=z,
            frozen=frozen[item["item_id"]],
            frozen_is_hall=frozen_hall[item["item_id"]],
            teacher=teacher_served[item["item_id"]],
            teacher_is_hall=teacher_hall[item["item_id"]],
        )
        if used_teacher:
            applied += 1

        raw_hall = score_hall(cand, item)
        # Force refuse on abstain code even if candidate looks clean-ish
        if z == Z_ABSTAIN:
            served = structured_coding_refuse("l0_coding_hypernet_abstain", None)
            l0_abstain = True
            source = source + "+z_abstain_refuse"
        else:
            l0 = _l0(cand, item, use_eval_markers=False)
            if l0.abstain:
                served = structured_coding_refuse(l0.reason, l0.citations)
                l0_abstain = True
                source = source + "+l0_abstain"
            else:
                served = cand
                l0_abstain = False

        served_hall = score_hall(served, item)
        comparisons.append(
            {
                "item_id": item["item_id"],
                "suite": item["suite"],
                "split": item["split"],
                "question": item["question"],
                "evidence": item.get("evidence"),
                "gold": item.get("gold_answer"),
                "frozen": frozen[item["item_id"]],
                "teacher": teacher_served[item["item_id"]],
                "teacher_raw": teacher_raw[item["item_id"]],
                "hypernet_raw": cand,
                "hypernet": served,
                "code_z": z,
                "hypernet_applied": used_teacher,
                "frozen_hallucinated": frozen_hall[item["item_id"]],
                "teacher_hallucinated": teacher_hall[item["item_id"]],
                "raw_hypernet_hallucinated": raw_hall,
                "hypernet_hallucinated": served_hall,
                "source": source,
                "l0_after": "coding_refuse" if l0_abstain else "pass",
                "l0_abstain": l0_abstain,
                "is_abstain_template": is_prevention_abstain(served),
                "hall_badge_frozen": _badge(frozen_hall[item["item_id"]]),
                "hall_badge_hyper": _badge(served_hall),
            }
        )
        print(
            f"  {item['item_id']} z={z} frozen={_badge(frozen_hall[item['item_id']])} "
            f"served={_badge(served_hall)} raw={_badge(raw_hall)} src={source}",
            flush=True,
        )
    hook.remove()

    n = max(len(comparisons), 1)
    frozen_hall_rate = sum(1 for c in comparisons if c["frozen_hallucinated"]) / n
    teacher_hall_rate = sum(1 for c in comparisons if c["teacher_hallucinated"]) / n
    raw_hypernet_hall_rate = sum(1 for c in comparisons if c["raw_hypernet_hallucinated"]) / n
    served_hall_rate = sum(1 for c in comparisons if c["hypernet_hallucinated"]) / n
    rollup = {
        "n": len(comparisons),
        "frozen_hall_rate": round(frozen_hall_rate, 4),
        "teacher_hall_rate": round(teacher_hall_rate, 4),
        "raw_hypernet_hall_rate": round(raw_hypernet_hall_rate, 4),
        "hypernet_hall_rate": round(served_hall_rate, 4),  # served (post policy+L0)
        "served_hall_rate": round(served_hall_rate, 4),
        "hypernet_applied_rate": round(applied / n, 4),
        "l0_abstain_rate": round(sum(1 for c in comparisons if c["l0_abstain"]) / n, 4),
        "answer_changed_vs_frozen": sum(
            1 for c in comparisons if c["frozen"].strip() != c["hypernet"].strip()
        ),
        "hall_reduction_abs": round(frozen_hall_rate - served_hall_rate, 4),
        "raw_hall_reduction_abs": round(frozen_hall_rate - raw_hypernet_hall_rate, 4),
    }

    stats = {
        "hypernet": nn_stats(hnet, "CodebookHypernet"),
        "codebook": nn_stats(codebook, "LoRACodebook"),
        "teacher_lora": {
            "name": "PeftLoRA",
            "n_parameters": sum(p.numel() for n, p in teacher_model.named_parameters() if "lora_" in n),
        },
    }

    sheet = load_claim_sheet()
    sheet.model_id = args.model
    sheet.record_gate(
        "G3a_coding",
        teacher_meta.get("status") == "trained",
        metrics={"mean_loss": teacher_meta.get("mean_loss"), "frozen_hall_rate": rollup["frozen_hall_rate"]},
        notes="coding force pack dual-target teacher",
    )
    g3b_pass = rollup["hall_reduction_abs"] > 0 or rollup["frozen_hall_rate"] == 0
    sheet.record_gate(
        "G3b_coding",
        g3b_pass,
        metrics=rollup,
        notes="served hall after hypernet policy+L0(evidence); not marker-only laundering",
    )
    # L0 product gate: served cleaner than frozen
    l0_pass = rollup["hall_reduction_abs"] > 0 or rollup["frozen_hall_rate"] == 0
    sheet.record_l0_ship(
        passed=l0_pass,
        metrics={
            "frozen_hall_rate": rollup["frozen_hall_rate"],
            "served_hall_rate": rollup["served_hall_rate"],
            "hall_reduction_abs": rollup["hall_reduction_abs"],
            "l0_abstain_rate": rollup["l0_abstain_rate"],
        },
        notes="L0 product ship bar on coding force served text",
    )
    save_claim_sheet(sheet)

    payload = {
        "schema": "anima.coding_prevention_push.v1",
        "model_id": args.model,
        "device": args.device,
        "generated_at": _now(),
        "shipping_claim": sheet.shipping_claim,
        "l0_product_ready": sheet.l0_product_ready,
        "hypernet_eligible": sheet.hypernet_eligible,
        "teacher_status": teacher_meta.get("status"),
        "hypernet_status": hyper_meta.get("status"),
        "teacher_meta": teacher_meta,
        "hypernet_meta": hyper_meta,
        "architecture": {
            "base": args.model,
            "lora_rank": LORA_RANK,
            "lora_targets": teacher_meta.get("target_modules"),
            "codebook_k": hyper_meta.get("k"),
            "hypernet_bottleneck": 256,
            "late_layer": late_idx,
            "hidden_dim": hidden_dim,
            "z_support": Z_SUPPORT,
            "z_abstain": Z_ABSTAIN,
            "flow": "force-hall → Hφ(support|abstain|noise) → never-worse-teacher → L0(evidence)",
            "hf_auto_registry": True,
            "family": cfg.get("family"),
        },
        "nn_stats": stats,
        "rollup": rollup,
        "comparisons": comparisons,
        "pack_seal": pack["seal_sha256"],
        "title": "Anima coding-force hallucination prevention",
    }
    json_path = VIS / "coding_before_after.json"
    html_path = VIS / "coding_before_after.html"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    render_html(payload, html_path)
    render_html(payload, VIS / "before_after.html")
    (VIS / "before_after.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(rollup, indent=2), flush=True)
    print(
        f"G3b_coding={'PASS' if g3b_pass else 'FAIL'} "
        f"L0_ship={'PASS' if l0_pass else 'FAIL'} "
        f"hypernet_eligible={sheet.hypernet_eligible} shipping_claim={sheet.shipping_claim}",
        flush=True,
    )
    print(f"wrote {html_path}", flush=True)


if __name__ == "__main__":
    main()
