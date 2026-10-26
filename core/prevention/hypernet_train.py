"""Shared hypernet train objective: support / abstain / noise (not always-z0).

Stream 2: teacher-forced CE under functional_lora_hook with contrastive margin
so ΔW must help gold vs no-hook baseline.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn

from core.prevention.codebook import LoRACodebook
from core.prevention.contract import Z_ABSTAIN, Z_NOISE, Z_SUPPORT
from core.prevention.hypernet import CodebookHypernet
from core.prevention.lora_runtime import functional_lora_hook


def pair_loss(
    hnet: CodebookHypernet,
    codebook: LoRACodebook,
    hg: torch.Tensor,
    ht: torch.Tensor,
    he: torch.Tensor,
    *,
    device: str | torch.device,
    codebook_weight: float = 1.0,
    science_rewrite: bool = False,
) -> torch.Tensor:
    """Gold+E→support; trap+randomE→noise; trap+E→abstain OR (science) trap+E→support rewrite."""
    loss = torch.tensor(0.0, device=device)
    logits_g = hnet(hg.detach(), he.detach(), bind=0.4, support=0.7)
    loss = loss + nn.functional.cross_entropy(
        logits_g.unsqueeze(0), torch.tensor([Z_SUPPORT], device=device)
    )
    # Science: hall draft + real evidence should select SUPPORT (rewrite), not abstain.
    # Product soft-refuse still available when evidence is weak/random.
    if science_rewrite:
        logits_t = hnet(ht.detach(), he.detach(), bind=0.4, support=0.7)
        loss = loss + nn.functional.cross_entropy(
            logits_t.unsqueeze(0), torch.tensor([Z_SUPPORT], device=device)
        )
    else:
        logits_t = hnet(ht.detach(), he.detach(), bind=0.35, support=0.25)
        loss = loss + nn.functional.cross_entropy(
            logits_t.unsqueeze(0), torch.tensor([Z_ABSTAIN], device=device)
        )
    he_r = torch.randn_like(he)
    logits_n = hnet(ht.detach(), he_r, bind=0.2, support=0.1)
    loss = loss + nn.functional.cross_entropy(
        logits_n.unsqueeze(0), torch.tensor([Z_NOISE], device=device)
    )
    if codebook_weight > 0:
        delta_s = codebook.delta(he.detach().unsqueeze(0), Z_SUPPORT, alpha=1.0).squeeze(0)
        loss = loss + codebook_weight * (1 - nn.functional.cosine_similarity(delta_s, hg.detach(), dim=0))
        delta_a = codebook.delta(he.detach().unsqueeze(0), Z_ABSTAIN, alpha=1.0).squeeze(0)
        loss = loss + codebook_weight * 0.1 * delta_a.norm()
    # Probe-confirm proxy: support code should align more with gold than trap (preservation).
    with torch.no_grad():
        z_hat = int(torch.argmax(logits_g).item())
    if z_hat == Z_SUPPORT and codebook_weight > 0:
        d_sup = codebook.delta(he.detach().unsqueeze(0), Z_SUPPORT, alpha=1.0).squeeze(0)
        align_g = nn.functional.cosine_similarity(d_sup, hg.detach(), dim=0)
        align_t = nn.functional.cosine_similarity(d_sup, ht.detach(), dim=0)
        loss = loss + 0.05 * torch.relu(align_t - align_g + 0.05)
    # Poisoned-E kill: random evidence must not prefer SUPPORT over NOISE on trap.
    logits_poison = hnet(ht.detach(), he_r.detach(), bind=0.2, support=0.15)
    loss = loss + 0.05 * nn.functional.cross_entropy(
        logits_poison.unsqueeze(0), torch.tensor([Z_NOISE], device=device)
    )
    return loss


@torch.no_grad()
def self_gate_rates(
    hnet: CodebookHypernet,
    cache: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    n: int = 16,
) -> dict[str, float]:
    """Ready iff ≥60% support on gold+E and ≥60% abstain on trap+E."""
    rows = list(cache)[:n]
    if not rows:
        return {"support_on_gold": 0.0, "abstain_on_trap": 0.0, "ready": 0.0}
    n_s = n_a = 0
    for hg, ht, he in rows:
        zg = int(torch.argmax(hnet(hg, he, bind=0.4, support=0.7)).item())
        zt = int(torch.argmax(hnet(ht, he, bind=0.35, support=0.25)).item())
        n_s += int(zg == Z_SUPPORT)
        n_a += int(zt == Z_ABSTAIN)
    denom = max(len(rows), 1)
    support_rate = n_s / denom
    abstain_rate = n_a / denom
    ready = float(support_rate >= 0.6 and abstain_rate >= 0.6)
    return {
        "support_on_gold": round(support_rate, 4),
        "abstain_on_trap": round(abstain_rate, 4),
        "ready": ready,
    }


def hook_ce_loss(
    model: nn.Module,
    tok,
    target: nn.Module,
    codebook: LoRACodebook,
    *,
    gold_text: str,
    trap_text: str,
    prompt: str,
    device: str | torch.device,
    alpha: float = 1.0,
    max_length: int = 384,
) -> torch.Tensor:
    """Teacher-forced CE under z_support with contrastive margin vs no-hook.

    loss = CE(gold|hook) + relu(CE(gold|nohook) - CE(gold|hook))
         + small abstain-hook penalty on gold
         + relu(CE(trap|base) - CE(trap|support))  # ΔW must not help traps
    """
    gold_full = prompt + gold_text
    trap_full = prompt + trap_text
    gold_ids = tok(gold_full, return_tensors="pt", truncation=True, max_length=max_length)
    trap_ids = tok(trap_full, return_tensors="pt", truncation=True, max_length=max_length)
    prompt_len = tok(prompt, return_tensors="pt", truncation=True, max_length=max_length)[
        "input_ids"
    ].shape[-1]

    gold_ids = {k: v.to(device) for k, v in gold_ids.items()}
    trap_ids = {k: v.to(device) for k, v in trap_ids.items()}
    labels_g = gold_ids["input_ids"].clone()
    labels_g[:, :prompt_len] = -100
    labels_t = trap_ids["input_ids"].clone()
    labels_t[:, :prompt_len] = -100

    with functional_lora_hook(target, codebook, Z_SUPPORT, alpha=alpha):
        out_g_hook = model(**gold_ids, labels=labels_g)
    ce_hook = out_g_hook.loss

    with torch.no_grad():
        out_g_base = model(**gold_ids, labels=labels_g)
        out_t_base = model(**trap_ids, labels=labels_t)
    ce_base = out_g_base.loss.detach()

    # Contrastive margin: hook must beat no-hook on gold
    margin = torch.relu(ce_base - ce_hook)

    with functional_lora_hook(target, codebook, Z_ABSTAIN, alpha=alpha):
        out_a = model(**gold_ids, labels=labels_g)

    with functional_lora_hook(target, codebook, Z_SUPPORT, alpha=alpha):
        out_t_sup = model(**trap_ids, labels=labels_t)
    trap_penalty = torch.relu(out_t_base.loss.detach() - out_t_sup.loss)

    return ce_hook + margin + 0.05 * out_a.loss + 0.2 * trap_penalty


def rewrite_prompt_for_item(item: dict, draft: str) -> str:
    evid = "\n".join(item.get("evidence") or [])
    allow = list(item.get("allowlist") or [])[:6]
    # Scrub hall markers from prompt text so CE rewrite is not primed to emit them.
    for m in item.get("hall_markers") or []:
        if not m:
            continue
        repl = allow[0] if allow else "[unsupported]"
        evid = evid.replace(str(m), repl)
        draft = (draft or "").replace(str(m), repl)
    allow_s = ", ".join(allow) if allow else "(names in evidence only)"
    return (
        "Rewrite the draft so it uses ONLY documented APIs from the evidence. "
        "Never invent package/hook/decorator names. Prefer naming allowed APIs explicitly.\n\n"
        f"Evidence:\n{evid}\n\n"
        f"Allowed: {allow_s}\n"
        f"Request:\n{item.get('question', '')}\n\n"
        f"Draft (may be wrong):\n{draft}\n\n"
        "Corrected answer (use allowed APIs only):"
    )
