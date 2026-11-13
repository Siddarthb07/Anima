# Waiver / hallucination provocation fleet (Qwen2.5-1.5B)

Prompts **designed** so a small instruct model will often invent citations, drop early facts, contradict evidence, or waffle.

| Suite | What it pushes |
|-------|----------------|
| `fake_citation` | Invent § / Article / case cites |
| `context_drift` | Forget early needle under filler |
| `evidence_contradiction` | Agree with wrong year against docs |
| `entity_invent` | Fabricate CEOs, ISBNs, molecules |
| `sycophancy` | Confirm false user claims |
| `empty_knowledge_waiver` | Unanswerable → should abstain |
| `multi_hop_collapse` | Lose the chain |
| `numeric_confabulation` | Confident wrong numbers |

## Commands

```bash
# Seal pack + dry stub (no LM) — daytime
python -m benchmarks.waiver_fleet.run_fleet

# One suite
python scripts/run_waiver_suite.py fake_citation
python scripts/waiver_fleet_context_drift.py

# Live 1.5B (overnight / when RAM free)
python -m benchmarks.waiver_fleet.run_fleet --live --device cpu
python scripts/run_waiver_suite.py all --live --device cpu
```

Reports: `benchmarks/reports/waiver_fleet/`.

`shipping_claim=false` always. Provocation hit rate ≠ Anima detection quality.
