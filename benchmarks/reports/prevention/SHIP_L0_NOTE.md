# Ship note — L0 unsupported-claim killer (+ hypernet G3b fix)

Generated after plan execution. Honest product bar — not “eliminates all hallucinations.”

## Standing claim

> When evidence is provided, Anima refuses unsupported entities/numbers/APIs/quotes instead of serving them. Does not eliminate hallucinations with empty or wrong evidence.

## Unit / surface

- `tests/test_longctx_hub.py` + `test_prevent_check.py` + `test_l0_grounded.py`: **31 passed**
- Claim sheet `DEFAULT_PATH` → `benchmarks/reports/prevention/prevention_claim_sheet.json`
- `record_l0_ship()` is the only unlock for `shipping_claim`
- Product `/generate` + `/prevent` default `require_evidence` / fail-closed on empty evidence
- Hub exposes `hypernet_eligible` from claim sheet (not only zoo `hypernet_ready`)
- Shadow ΔW: `shadow_hypernet_z` logs only; CORRECT still blocked until G4 + `enable_server_correct`
- Deploy: `docs/PREVENTION_DEPLOY.md`, `docker-compose.prevent.yml`

## Coding force — Qwen2.5-0.5B-Instruct (CPU)

| metric | value |
|--------|------:|
| frozen_hall_rate | 0.75 |
| teacher_hall_rate | 0.00 |
| raw_hypernet_hall_rate | 0.125 |
| served_hall_rate (hypernet_hall_rate) | **0.00** |
| hall_reduction_abs | **0.75** |
| l0_abstain_rate | 0.875 |
| G3b_coding | **PASS** |
| L0_ship / shipping_claim | **PASS / true** |
| hypernet_eligible | **true** |
| user_visible_correct | false |

Hypernet self-gate: `support_on_gold=1.0`, `abstain_on_trap=1.0`.

## What fixed G3b

1. L0 always gets `evidence_spans` (product path, no sealed markers).
2. Dual-target teacher (gold + refuse).
3. support / abstain / noise objective (no always-z0).
4. Never-worse-teacher apply policy; `z_abstain` → structured refuse.

## Limits

- Lab still uses teacher-swap + L0 for the coding push arm; production ΔW apply is shadow-only until G4.
- `shipping_claim=true` means the **L0 refuse product** met the coding served-text bar — not that models never hallucinate.
- Re-run `run_coding_prevention_push` on `Qwen/Qwen2.5-1.5B-Instruct` to refresh the bench-model sheet after each train change.
