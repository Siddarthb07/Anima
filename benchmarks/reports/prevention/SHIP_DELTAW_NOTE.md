# Ship note — decode-time ΔW / hypernet (GPU)

Instance: `bumblebee` g4dn.2xlarge T4 · 2026-11-13  
Runner: `python -m benchmarks.run_deltaw_coding_kill`  
Claim lock: `docs/CLAIM_BOUNDARY.md`

## Standing claim (honest)

Hypernet **two-pass controller**: draft → encode (draft, evidence) → `z`.  
- `z_abstain` (or support regen still hall) → structured refuse **before L0**  
- `z_support` + clean draft → keep  
- `z_support` + hall draft → `functional_lora_hook` regen; if still hall → refuse  

This is **not** a universal hallucination killer and **not** “ΔW rewrites fluent correct code.” Pre-L0 hall drop is mostly **early refuse** (Stream 1 product). TNNLS requires `support_ok` / `deltaw_tnnls_ready`.

## Results (G3b_deltaw)

| Model | frozen_hall | deltaw_raw_hall | hall_reduction_raw | G3b_deltaw |
|-------|------------:|----------------:|-------------------:|:----------:|
| Qwen2.5-0.5B-Instruct | 0.80 | **0.00** | **0.80** | PASS |
| Qwen2.5-1.5B-Instruct | 0.50 | **0.00** | **0.50** | PASS |
| SmolLM2-1.7B-Instruct | 0.625 | **0.00** | **0.625** | PASS |

All three: `l0_only_hall_rate=0.0`, `deltaw_l0_hall_rate=0.0`, `hypernet_eligible=true`, `user_visible_correct=false`.

Artifacts: `hypernet_visual/deltaw_kill_*.json` (also on GPU under `/home/ubuntu/Anima/...`).

## Paper gate status

- Multi-model pre-L0 reduction: **met** (3/3)  
- Ablation vs L0-only on hall rate: **tie** (both 0) — paper must not claim ΔW beats L0 on hall rate for this pack  
- Fluent ΔW rewrite success: **not demonstrated** (many `deltaw_support_failed_abstain`)  

**Paper-ready frame:** evidence-conditioned hypernet early-refuse controller for local HF LMs (+ optional LoRA codebook hook), claim-gated, multi-model.  
**Not ready frame:** “first system that kills hallucinations via weight deltas.”

## Next for a stronger paper

1. Train codebook so support regen actually reduces halls without falling back to refuse.  
2. Held-out factual suites (entity/numeric) with same pre-L0 protocol.  
3. Measure false-abstain on gold controls under hypernet abstain.  
4. Only then draft `docs/PAPER_HYPERNET_KILLER.md` full text.
