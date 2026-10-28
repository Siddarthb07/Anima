# Overnight prevention push (LOCKED — executing)

> Supervisor [d27514ed](d27514ed-48fe-4c76-b5e6-58bfc610f156): **REVISE** — evidence-string L0 + prevent CLI/`POST /prevent` + sealed packs + one 1.5B pass. No hypernet/LoRA. `shipping_claim=false`.
> Coding is the only **held-out** claim; cite/numeric/entity are evidence-absent metrics (do not narrate as domain wins).

## Council seats

| Seat | ID | Verdict |
|------|-----|---------|
| Supervisor | [d27514ed](d27514ed-48fe-4c76-b5e6-58bfc610f156) | **REVISE** lock |
| Grok strategist | [8961d4a1](8961d4a1-51c9-41c5-8231-8d33ff1221cc) | grounded L0 WS0–WS6 |
| DevilsAdvocate | [033d8de6](033d8de6-bbd8-47f9-933f-2686662ca12b) | REJECT all-domains |
| Architect | [5d08786e](5d08786e-10e7-4a9f-9dce-4084524b9f7e) | REVISE → L0 facade |
| Pragmatist | [586aa48d](586aa48d-20cb-41b1-a4e9-9a1f3739deff) | REVISE → evidence checker + CLI |
| Product | [c8af864f](c8af864f-89e0-406c-8510-14ce219c34cc) | REVISE → display_text surfaces |
| Security | [5d0cf964](5d0cf964-1be6-4af7-9b9e-663688808d92) | REVISE → harden first |

## Locked scope (tonight)

1. **Grounded L0 product path** — entities, numerals, long quotes, symbol allowlist from evidence; planted `CODING_FAKE_PATTERNS` eval-only (default off).
2. **Tool-schema L0** — dry, no LM.
3. **Surfaces:** `anima prevent check` CLI, `POST /prevent`, `summary.prevention.served_text` on abstain.
4. **Sealed packs** under `benchmarks/fixtures/prevention/usecases/` (n≈12 attack + 12 controls each): entity, numeric, contradiction, quote, symbol_allowlist, tool_schema.
5. **One live CPU pass** on Qwen2.5-1.5B: generate once, score post-hoc L0; false-abstain controls required.
6. **Security must-pins:** refuse = reason codes (no secret echo); evidence digest; NFKC/ZW strip; `hypernet_eligible` stays false unless hall_reduction>0; never flip `shipping_claim`/`user_visible_correct` from caller JSON; docs name threats.
7. **Honesty:** coding 0.67→0.0 is L0 abstain on sealed pack; `G3b_coding` remains failed.

## Explicit cuts

Hypernet/teacher retrain · multi-model · medical correct · code-exec · fluent rewrite · judge-LLM · “solves hallucination” language · growing waiver fleet to hundreds.

## Workstreams

- WS0 honesty note
- WS1 grounded L0 + coding allowlist fix + served_text
- WS2 sealed packs + dry scorer
- WS3 tool schema L0 dry
- WS4 live CPU rollup
- WS5 optional L2 needle if time
- WS6 docs + CLI/API surfaces

## Morning done

See Grok bars: per-suite `frozen_hall` / `l0_hall` / `false_abstain`; symbol-allowlist regex-off; `shipping_claim:false`; miss recorded as miss.
