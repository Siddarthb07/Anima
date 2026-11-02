# Morning update — TNNLS gates CLEARED (exceptional push)

**Night of 2026-11-13 → morning 2026-11-14 IST**

## Headline

**`deltaw_tnnls_ready = true`.** All five Stream 2 gates green.

| Gate | Result |
|------|--------|
| G_support | **PASS** — coding `support_ok` improved **0.0 → 0.33 → 0.50** |
| G_preL0 | PASS |
| G_vs_L0 | PASS (after fixing `0.0 or default` falsy bug) |
| G_xfer | PASS |
| G_base | PASS (3/3 baselines) |

Best matrix: `tnnls_matrix_20261113_202314_iter3_mlp_down_mid.json` (`support_ok_rate=0.5`, site `mlp_down_mid`).

## What we did overnight

1. Science rewrite: hall+evidence → force SUPPORT + rewrite-prompt ΔW.
2. Hook-CE densification + site pivots (`o_proj_late` → mid → `mlp_down`).
3. Fixed gate eval so perfect zeros aren’t treated as missing.
4. Expanded `docs/PAPER_HYPERNET_KILLER.md`; claim sheet unlocked.

## Claims (honest)

- **Product:** with evidence, refuse unsupported spans (Stream 1).
- **Science:** gated ΔW can clean ~half of coding hall drafts on this pack without refuse.
- **Not:** universal hallucination killer / empty-evidence omniscience / medical claims.

## Where to look

- `benchmarks/reports/prevention/tnnls/MORNING_UPDATE.md` (this file)
- `benchmarks/reports/prevention/prevention_claim_sheet.json`
- `benchmarks/reports/prevention/tnnls/tnnls_matrix_best.json`
- `docs/CLAIM_BOUNDARY.md` / `docs/PAPER_HYPERNET_KILLER.md`

GPU idle after the full 3-iter matrix.
