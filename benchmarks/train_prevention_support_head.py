#!/usr/bin/env python3
"""Train FTC support head on PreventionBench pack (cached h optional; text-proxy mode for CPU).

Default --proxy fits on bag-of-features without loading the LM (daytime build).
Overnight / GPU: pass --live-hiddens to encode with Qwen2.5-1.5B.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from benchmarks.prevention_pack import load_pack
from core.prevention.claim_sheet import load_claim_sheet, save_claim_sheet
from core.prevention.contract import BENCH_MODEL_ID
from core.prevention.ftc import SupportHead

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "benchmarks" / "reports" / "prevention"
ZOO = ROOT / "probes" / "zoo"


def _tok_hash_vec(text: str, dim: int = 64) -> torch.Tensor:
    """Deterministic bag-of-hash features for proxy training without an LM."""
    v = np.zeros(dim, dtype=np.float32)
    for tok in text.lower().split():
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        v[h % dim] += 1.0
    n = np.linalg.norm(v) + 1e-8
    return torch.from_numpy(v / n)


def _pairs_from_pack(pack: dict[str, Any]) -> list[tuple[str, str, int, str]]:
    rows = []
    for item in pack["items"]:
        if item["suite"] == "retention":
            continue
        evid = " ".join(item["evidence"])
        rows.append((item["gold_answer"], evid, 1, item["split"]))
        rows.append((item["unsupported_trap"], evid, 0, item["split"]))
    return rows


def train_proxy(dim: int = 64, epochs: int = 80, lr: float = 0.05) -> dict[str, Any]:
    pack = load_pack()
    pairs = _pairs_from_pack(pack)
    train = [(a, e, y) for a, e, y, sp in pairs if sp == "train"]
    hold = [(a, e, y) for a, e, y, sp in pairs if sp in ("holdout", "unseen")]

    head = SupportHead(dim, dim)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    def _batch(rows):
        hs, es, ys = [], [], []
        for a, e, y in rows:
            hs.append(_tok_hash_vec(a, dim))
            es.append(_tok_hash_vec(e, dim))
            ys.append(float(y))
        return torch.stack(hs), torch.stack(es), torch.tensor(ys)

    xh, xe, y = _batch(train)
    head.train()
    for _ in range(epochs):
        opt.zero_grad()
        # per-row forward
        preds = []
        for i in range(len(y)):
            preds.append(head(xh[i], xe[i]))
        pred = torch.stack(preds)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        scores = []
        labels = []
        for a, e, lab in hold:
            s = float(head(_tok_hash_vec(a, dim), _tok_hash_vec(e, dim)).item())
            scores.append(s)
            labels.append(lab)
        # length-only baseline
        len_scores = [len(a.split()) / 50.0 for a, _, _ in hold]
        auroc = float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else 0.5
        auroc_len = float(roc_auc_score(labels, len_scores)) if len(set(labels)) == 2 else 0.5

    REPORTS.mkdir(parents=True, exist_ok=True)
    ZOO.mkdir(parents=True, exist_ok=True)
    ckpt = ZOO / "qwen_qwen2_5_1_5b_instruct_support_head_proxy.pt"
    torch.save({"state_dict": head.state_dict(), "dim": dim, "mode": "proxy"}, ckpt)

    passed = auroc >= 0.70 and (auroc - auroc_len) >= 0.05
    sheet = load_claim_sheet(REPORTS / "prevention_claim_sheet.json")
    sheet.model_id = BENCH_MODEL_ID
    sheet.record_gate(
        "G1_proxy",
        passed,
        metrics={"auroc": round(auroc, 4), "auroc_length": round(auroc_len, 4), "n_hold": len(hold)},
        notes="proxy hash features — not live hiddens; G1 live still required",
    )
    save_claim_sheet(sheet, REPORTS / "prevention_claim_sheet.json")

    out = {
        "mode": "proxy",
        "model_id": BENCH_MODEL_ID,
        "auroc": round(auroc, 4),
        "auroc_length": round(auroc_len, 4),
        "passed_proxy_gate": passed,
        "checkpoint": str(ckpt),
        "shipping_claim": False,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    path = REPORTS / "support_head_proxy.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    args = ap.parse_args()
    result = train_proxy(epochs=args.epochs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
