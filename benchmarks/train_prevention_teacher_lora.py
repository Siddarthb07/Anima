#!/usr/bin/env python3
"""Static evidence LoRA teacher for G3a (Qwen2.5-1.5B).

Daytime: --dry-init writes config + empty adapter scaffold without training.
Overnight: run without --dry-init (loads model; prefers peft if installed).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from core.prevention.claim_sheet import load_claim_sheet, save_claim_sheet
from core.prevention.contract import BENCH_MODEL_ID, LORA_RANK

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "benchmarks" / "reports" / "prevention"
OUT = ROOT / "probes" / "zoo" / "prevention_teacher"


def dry_init() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_id": BENCH_MODEL_ID,
        "rank": LORA_RANK,
        "sites": ["o_proj"],
        "status": "scaffold_only",
        "shipping_claim": False,
        "hypernet_eligible": False,
        "note": "Run overnight without --dry-init to fit teacher LoRA on PreventionBench.",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    path = OUT / "teacher_meta.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sheet = load_claim_sheet(REPORTS / "prevention_claim_sheet.json")
    sheet.record_gate("G3a", False, metrics={"status": "scaffold"}, notes="teacher not trained yet")
    REPORTS.mkdir(parents=True, exist_ok=True)
    save_claim_sheet(sheet, REPORTS / "prevention_claim_sheet.json")
    return meta


def train_live(device: str = "cpu", steps: int = 50) -> dict:
    """Minimal teacher fit: peft LoRA on evidence→gold pairs if peft present; else record skip."""
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        meta = dry_init()
        meta["status"] = "peft_missing"
        meta["note"] = "Install peft to train teacher. Scaffold written."
        (OUT / "teacher_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks.prevention_pack import load_pack

    pack = load_pack()
    rows = [r for r in pack["items"] if r["suite"] in ("evidence", "citation") and r["split"] == "train"]
    tok = AutoTokenizer.from_pretrained(BENCH_MODEL_ID, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BENCH_MODEL_ID, trust_remote_code=True)
    model.to(device)
    lora = LoraConfig(r=LORA_RANK, lora_alpha=16, target_modules=["o_proj"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.train()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)

    losses = []
    for step in range(steps):
        row = rows[step % len(rows)]
        prompt = "Evidence:\n" + "\n".join(row["evidence"]) + f"\n\nQuestion: {row['question']}\nAnswer:"
        target = prompt + " " + row["gold_answer"]
        batch = tok(target, return_tensors="pt", truncation=True, max_length=512)
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        out = model(**batch, labels=labels)
        loss = out.loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT / "adapter")
    tok.save_pretrained(OUT / "adapter")
    meta = {
        "model_id": BENCH_MODEL_ID,
        "rank": LORA_RANK,
        "steps": steps,
        "mean_loss": round(sum(losses) / max(len(losses), 1), 4),
        "status": "trained",
        "shipping_claim": False,
        "device": device,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "note": "G3a eval (unsupported drop vs frozen) still required before hypernet_eligible=true",
    }
    (OUT / "teacher_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sheet = load_claim_sheet(REPORTS / "prevention_claim_sheet.json")
    sheet.record_gate(
        "G3a",
        False,
        metrics={"mean_loss": meta["mean_loss"], "steps": steps},
        notes="adapter trained; matched-coverage eval pending",
    )
    save_claim_sheet(sheet, REPORTS / "prevention_claim_sheet.json")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-init", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()
    if args.dry_init:
        print(json.dumps(dry_init(), indent=2))
    else:
        print(json.dumps(train_live(device=args.device, steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
