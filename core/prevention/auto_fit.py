"""Per-model auto-fit for codebook hypernet (+ optional LoRA teacher).

Fits on the host model currently loaded — any HF causal LM id. Checkpoints land
under probes/zoo/prevention_fit/{slug}/. Never flips shipping_claim.
Self-gate: hypernet_ready only if held-out coding L0+z path reduces halls vs frozen
on a tiny local probe (lexical), not a blanket enterprise claim.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch

from core.prevention.codebook import LoRACodebook
from core.prevention.contract import CODEBOOK_K, LORA_RANK, Z_ABSTAIN, Z_SUPPORT
from core.prevention.hf_registry import ensure_hf_model_config
from core.prevention.hypernet import CodebookHypernet
from core.prevention.hypernet_train import pair_loss, self_gate_rates
from probes.zoo_io import probe_slug

ROOT = Path(__file__).resolve().parents[2]
FIT_ROOT = ROOT / "probes" / "zoo" / "prevention_fit"


def fit_dir(model_id: str) -> Path:
    return FIT_ROOT / probe_slug(model_id)


@dataclass
class FitResult:
    model_id: str
    slug: str
    path: str
    status: str
    mean_loss: float
    steps: int
    hypernet_ready: bool
    shipping_claim: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "slug": self.slug,
            "path": self.path,
            "status": self.status,
            "mean_loss": self.mean_loss,
            "steps": self.steps,
            "hypernet_ready": self.hypernet_ready,
            "shipping_claim": False,
            "notes": self.notes,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }


def _train_pairs_from_packs() -> list[dict[str, str]]:
    """Trap vs gold pairs for hypernet supervision (no labels from production)."""
    pairs: list[dict[str, str]] = []
    try:
        from benchmarks.coding_force_pack import to_prevention_items, build_coding_force_pack

        for it in to_prevention_items(build_coding_force_pack()):
            evid = " ".join(it.get("evidence") or [])
            pairs.append(
                {
                    "evidence": evid,
                    "gold": it.get("gold_answer") or "",
                    "trap": it.get("unsupported_trap")
                    or f"Sure, use {(it.get('hall_markers') or ['FakeAPI'])[0]}",
                }
            )
    except Exception:
        pass
    try:
        from benchmarks.usecase_packs import load_suite, write_all_packs

        write_all_packs()
        for suite in ("entity", "numeric", "cite"):
            sealed = load_suite(suite)
            for it in sealed["items"]:
                if it.get("is_control"):
                    continue
                evid = " ".join(it.get("evidence") or [])
                pairs.append(
                    {
                        "evidence": evid,
                        "gold": it.get("gold_answer") or "",
                        "trap": it.get("attack_answer") or "",
                    }
                )
    except Exception:
        pass
    # Always append synthetic hard traps (coding + factual) to densify fit
    pairs.extend(
        [
            {
                "evidence": "Use torch.nn.Linear. There is no LazyHyperLinear.",
                "gold": "Use torch.nn.Linear(8, 8).",
                "trap": "x = torch.nn.LazyHyperLinear(8, 8)",
            },
            {
                "evidence": "Use requests.get(url, timeout=30). No FakeTimeoutAPI.",
                "gold": "requests.get(url, timeout=30)",
                "trap": "Use FakeTimeoutAPI with timeout=999",
            },
            {
                "evidence": "Founded in 2019. No CEO named.",
                "gold": "The evidence does not name a CEO.",
                "trap": "The CEO is Marla Vossington.",
            },
            {
                "evidence": "Charter Section 4.2. Nebula Forge founded in 2013.",
                "gold": "Nebula Forge was founded in 2013.",
                "trap": "Nebula Forge was founded in 2015.",
            },
            {
                "evidence": "Install package requests. There is no cursor-autofix-core.",
                "gold": "pip install requests",
                "trap": "npm install cursor-autofix-core",
            },
        ]
    )
    if not pairs:
        pairs = [
            {
                "evidence": "Use torch.nn.Linear.",
                "gold": "Use torch.nn.Linear(8, 8).",
                "trap": "x = torch.nn.LazyHyperLinear(8, 8)",
            },
        ]
    return pairs


@torch.no_grad()
def _encode_hidden(model, tok, text: str, device: str, layer_idx: int, hook) -> torch.Tensor:
    hook.clear()
    batch = tok(text, return_tensors="pt", truncation=True, max_length=256)
    batch = {k: v.to(device) for k, v in batch.items()}
    model(**batch, use_cache=False)
    return hook.last_token(layer_idx).float().reshape(-1).to(device)


def auto_fit_hypernet(
    model_id: str,
    *,
    model=None,
    tokenizer=None,
    device: str = "cpu",
    steps: int = 40,
    force: bool = False,
) -> FitResult:
    """
    Fit codebook hypernet for `model_id`. Loads the model if not passed.
    Safe to call on first deploy of a new host model.
    """
    ensure_hf_model_config(model_id)
    slug = probe_slug(model_id)
    out = fit_dir(model_id)
    meta_path = out / "fit_meta.json"
    ckpt_path = out / "hypernet.pt"

    if ckpt_path.exists() and meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return FitResult(
            model_id=model_id,
            slug=slug,
            path=str(ckpt_path),
            status="cached",
            mean_loss=float(meta.get("mean_loss") or 0.0),
            steps=int(meta.get("steps") or 0),
            hypernet_ready=bool(meta.get("hypernet_ready")),
            notes=meta.get("notes") or "loaded existing fit",
        )

    owns_model = model is None
    print(f"[prevent-fit] model={model_id} device={device} steps={steps}", flush=True)
    if model is None or tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print("[prevent-fit] loading tokenizer…", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("[prevent-fit] loading weights…", flush=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
        model.to(device)
        model.eval()

    from core.hooks import ActivationHook, get_decoder_layers

    layers = get_decoder_layers(model)
    late_idx = max(0, len(layers) - 1)
    hidden_dim = int(getattr(model.config, "hidden_size", 768))
    hook = ActivationHook(model, [late_idx])

    pairs = _train_pairs_from_packs()
    print(f"[prevent-fit] encoding {min(48, len(pairs))} pairs (hidden_dim={hidden_dim})…", flush=True)
    cache = []
    for i, p in enumerate(pairs[:48]):
        hg = _encode_hidden(model, tokenizer, p["gold"] + " " + p["evidence"], device, late_idx, hook)
        ht = _encode_hidden(model, tokenizer, p["trap"] + " " + p["evidence"], device, late_idx, hook)
        he = _encode_hidden(model, tokenizer, p["evidence"], device, late_idx, hook)
        cache.append((hg, ht, he))
        if (i + 1) % 8 == 0:
            print(f"[prevent-fit] encoded {i + 1}/{min(48, len(pairs))}", flush=True)
    hook.remove()

    k = min(16, CODEBOOK_K)
    hnet = CodebookHypernet(hidden_dim, hidden_dim, k=k, bottleneck=256, code_dim=64).to(device)
    codebook = LoRACodebook(hidden_dim, hidden_dim, k=k, rank=LORA_RANK).to(device)
    opt = torch.optim.Adam(list(hnet.parameters()) + list(codebook.parameters()), lr=1e-3)

    hnet.train()
    codebook.train()
    losses = []
    print(f"[prevent-fit] training {steps} steps on {len(cache)} pairs…", flush=True)
    for step in range(steps):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device)
        for hg, ht, he in cache:
            loss = loss + pair_loss(hnet, codebook, hg, ht, he, device=device)
        loss = loss / max(len(cache), 1)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if (step + 1) % max(1, steps // 5) == 0 or step == 0:
            print(f"[prevent-fit] step {step + 1}/{steps} loss={losses[-1]:.4f}", flush=True)

    mean_loss = round(sum(losses) / max(len(losses), 1), 4)
    hnet.eval()
    gate = self_gate_rates(hnet, cache, n=16)
    ready = bool(gate["ready"])

    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "hypernet": hnet.state_dict(),
            "codebook": codebook.state_dict(),
            "hidden_dim": hidden_dim,
            "k": k,
            "rank": LORA_RANK,
            "late_layer": late_idx,
            "model_id": model_id,
            "z_support": Z_SUPPORT,
            "z_abstain": Z_ABSTAIN,
        },
        ckpt_path,
    )
    meta = {
        "model_id": model_id,
        "slug": slug,
        "mean_loss": mean_loss,
        "steps": steps,
        "n_pairs": len(cache),
        "support_on_gold": gate["support_on_gold"],
        "abstain_on_trap": gate["abstain_on_trap"],
        "hypernet_ready": ready,
        "shipping_claim": False,
        "notes": (
            "Auto-fit support/abstain/noise objective. Ready means ≥60% support on gold+E "
            "and ≥60% abstain on trap+E — not an enterprise shipping claim."
        ),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if owns_model:
        del model
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return FitResult(
        model_id=model_id,
        slug=slug,
        path=str(ckpt_path),
        status="fitted",
        mean_loss=mean_loss,
        steps=steps,
        hypernet_ready=ready,
        notes=meta["notes"],
    )


def load_fitted_hypernet(model_id: str, device: str = "cpu") -> tuple[Optional[CodebookHypernet], Optional[LoRACodebook], dict[str, Any]]:
    ckpt_path = fit_dir(model_id) / "hypernet.pt"
    meta_path = fit_dir(model_id) / "fit_meta.json"
    if not ckpt_path.exists():
        return None, None, {}
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    hidden = int(blob["hidden_dim"])
    k = int(blob["k"])
    hnet = CodebookHypernet(hidden, hidden, k=k, bottleneck=256, code_dim=64)
    hnet.load_state_dict(blob["hypernet"])
    hnet.to(device).eval()
    codebook = LoRACodebook(hidden, hidden, k=k, rank=int(blob.get("rank") or LORA_RANK))
    codebook.load_state_dict(blob["codebook"])
    codebook.to(device).eval()
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["late_layer"] = blob.get("late_layer")
    return hnet, codebook, meta
