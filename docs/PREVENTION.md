# Anima Prevention (Qwen2.5-1.5B locked)

White-box hallucination **prevention** plane. Measurement (affect/guard) stays read-only.

## Precedence (product law)

1. **L0** — citation / API copy-or-abstain (existence + support verifier) — every path
2. **L2** — context anchor / bind rebind before any weight edit
3. **L1** — codebook hypernetwork CORRECT (selects `z`, functional LoRA; does not emit raw BA)

Then **L0 again** on the served string.

Black-box (Ollama / llama.cpp / post-hoc): **L0 `guard` only**.

White-box HF: `generate_prevented` / `POST /generate` with `prevention_mode=correct` when `correct_shipping` + fitted φ.

## Multi-model

Science G5 unlocked multi-model on sealed packs (0.5B / 1.5B / Smol). CORRECT still requires per-model `hypernet_ready` zoo fit.

## Honesty

- `shipping_claim` = L0 refuse product (never means universal killer)
- `correct_shipping` = G4 CORRECT product (white-box only); cannot launder from L0-only metrics
- Clients cannot elevate to CORRECT without server `enable_server_correct` after G4
- Never steer from AffectProbe composite / fused uncertainty

## Commands

```bash
# Write sealed pack + dry G0/L0 harness (no LM)
python -m benchmarks.run_prevention_bench

# Run gates G0 → G4 (dry protocol; no LM)
python -m benchmarks.run_prevention_gates --through G4 --mode dry

# Overnight live 1.5B (run when RAM is free / while asleep)
python scripts/run_overnight_prevention_1_5b.py --device cpu
# or, if CUDA available:
python scripts/run_overnight_prevention_1_5b.py --device cuda
```

Reports land in `benchmarks/reports/prevention/`.

## Waiver / hallucination provocation fleet

Prompts built so **Qwen2.5-1.5B** will often invent cites, drift, or waffle:

```bash
python -m benchmarks.waiver_fleet.run_fleet              # dry stub
python -m benchmarks.waiver_fleet.run_fleet --live --device cpu
python scripts/run_waiver_suite.py fake_citation --live
```

See [`benchmarks/waiver_fleet/README.md`](../benchmarks/waiver_fleet/README.md). Reports: `benchmarks/reports/waiver_fleet/`.

## Live teacher + hypernet before/after

```bash
pip install peft
python -m benchmarks.run_hypernet_before_after --device cpu --limit 8
```

Opens a visual report at:
`benchmarks/reports/prevention/hypernet_visual/before_after.html`

(JSON twin: `before_after.json`)

## Use-case surface (local / HF / Ollama / llama.cpp)

**Product paths:** (1) evidence-bound L0 refuse (`shipping_claim`); (2) white-box HF CORRECT ladder when `correct_shipping` (`python -m cli.run prevent unlock-g4` / `generate`).

Threats this plane does **not** claim to solve as an injection boundary: false-abstain DoS,
unsigned allowlists, homoglyph bypass, refuse-secret echo (mitigated to reason codes),
prompt-steered weight edits on black-box hosts.

```bash
# Dry packs (no LM) — cite/entity/numeric/contradiction/quote/symbol/tool_schema
python -m benchmarks.run_usecase_prevention --dry

# Live one-pass on Qwen2.5-1.5B (CPU OK)
python -m benchmarks.run_usecase_prevention --live --device cpu

# Intense multi-axis stress (pressure + grounded + long-context + decoys) — long CPU run
python -m benchmarks.run_intense_prevention_stress --device cpu --grounded-limit 0 --longctx-n 16
# Report: benchmarks/reports/prevention/intense_stress/

# CLI — what the UI should render
python -m cli.run prevent check --text "CEO is Marla Vossington" --evidence "No CEO named." --pack entity

# Python (Ollama/llama.cpp/HF post-generate) — L0 only
from anima_prevent import guard
print(guard(completion, evidence=["Founded in 2019."], pack_id="grounded"))

# White-box HF CORRECT (gated)
python -m cli.run prevent unlock-g4
python -m cli.run prevent generate --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "..." --evidence "..." --pack coding --mode correct --device cuda
```

API: `POST /prevent` → L0 check. `POST /generate` with `prevention_mode=correct` + evidence runs L0→L2→L1 when `correct_shipping`, else L0 post-guard.

Product CORRECT eval: `python -m benchmarks.run_product_correct_ship --device cuda --fit`.

## Coding / force-hallucination push (lab)

```bash
python -m benchmarks.run_coding_prevention_push --device cpu
```

`hall_markers` are **eval-only**. Product `CodingGuard` uses evidence/allowlist (`use_eval_markers=False`).

## Package layout

`core/prevention/` — contract, FTC, L0, L2, grounded, facade, codebook, hypernet, runtime, receipts, claim sheet, verifier, hf_registry, coding_guard.
`benchmarks/usecase_packs.py` — sealed use-case fixtures.
`benchmarks/coding_force_pack.py` — sealed force-hall coding/dev items.
`benchmarks/waiver_fleet/` — provocation pack + suite runners.
`probes/zoo/prevention_teacher/` — peft LoRA adapter (research)
`probes/zoo/prevention_hypernet/` — live Hφ + codebook checkpoint (research)
