# Dual-stream status

**Streams stay separate.** Stream 1 product ≠ Stream 2 TNNLS.

## Stream 1 (product)

| Artefact | Path |
|----------|------|
| SDK | `anima_prevent.guard` |
| 5-min docs | `docs/PREVENTION_QUICKSTART.md` |
| Deploy / middleware | `docs/PREVENTION_DEPLOY.md`, `examples/prevent_*.py` |
| Dry FA+latency | `benchmarks/reports/prevention/product_scenario_rollup_dry.json` |
| Live ≥3 models | `benchmarks/reports/prevention/product_scenario_rollup_live.json` |

Standing claim: evidence-bound refuse. Empty evidence fail-closed. Not TNNLS.

## Stream 2 (TNNLS science)

| Artefact | Path |
|----------|------|
| Runner | `benchmarks/run_deltaw_tnnls.py` (hook-CE + four arms + FA/CIs + baselines + gates) |
| Hook CE | `core/prevention/hypernet_train.py::hook_ce_loss` |
| Claim unlock | `PreventionClaimSheet.record_tnnls` → `deltaw_tnnls_ready` |
| Paper gate | `docs/PAPER_HYPERNET_KILLER.md` expands only if ready |
| GPU matrix | `benchmarks/reports/prevention/tnnls/` |

Hard gates: G_support (≥0.3 `support_ok_rate`), G_preL0, G_vs_L0, G_xfer, G_base. Refuse-only never unlocks.

## GPU cadence

```bash
bash scripts/run_dual_stream_gpu.sh   # S1 live then S2 matrix
# or separately:
bash scripts/run_s1_scenario_gpu.sh
bash scripts/run_ieee_unlock_gpu.sh   # denser hook-CE + 3 site pivots
```

## IEEE unlock cycle (2026-11-13)

Phase-split hook-CE + sites `o_proj_late` → `o_proj_mid` → `mlp_down_mid` (3/3).  
**Result:** coding `support_ok_rate=0.0` all iters → `deltaw_tnnls_ready=false`.  
**Action:** Stream 2 **frozen** this cycle (`tnnls/S2_FREEZE_NOTE.md`). Ship Stream 1 evidence-bound refuse only. See `docs/CLAIM_BOUNDARY.md`.
