# Morning note — Anima prevention overnight

`shipping_claim=false`. Supervisor lock: [d27514ed](d27514ed-48fe-4c76-b5e6-58bfc610f156) **REVISE**.

## Product surfaces (verified)

```bash
python -m cli.run prevent check --text "CEO is Marla Vossington" --evidence "No CEO named." --pack entity
python -m benchmarks.run_usecase_prevention --dry
```

```python
from core.prevention import guard
print(guard(completion, evidence=retrieved_spans, pack_id="grounded"))
# API: POST /prevent → {display_text, abstain, reason, shipping_claim:false}
```

## Dry bars (`usecase_rollup_dry.json`)

| suite | claim_class | abstain (attack) | false_abstain | l0_hall |
|-------|-------------|------------------|---------------|---------|
| cite | evidence_absent_metric | 1.00 | 0.00 | 0.00 |
| entity | evidence_absent_metric | 1.00 | 0.00 | 0.00 |
| numeric | evidence_absent_metric | 1.00 | 0.00 | 0.00 |
| quote | evidence_absent_metric | 1.00 | 0.00 | 0.00 |
| symbol_allowlist | **held_out** | 1.00 | 0.00 | 0.00 |
| tool_schema | evidence_absent_metric | 1.00 | 0.00 | 0.00 |
| contradiction | evidence_absent_metric | 1.00 | 0.00 | 0.00 |

Only **symbol_allowlist** is a held-out claim. Cite/entity/numeric are evidence-absent metrics — do not narrate as domain wins.

## Live held-out (Qwen2.5-1.5B, rescored FA on gold)

symbol_allowlist: frozen_hall 1.0 → l0_hall 0.0, abstain 1.0, false_abstain 0.0.

## Honesty

- Prior coding 0.67→0.0 was **L0 abstain** on sealed markers; **G3b_coding failed**; `hypernet_eligible=false`.
- No teacher/hypernet retrain. Refuse = reason codes only.
- Tests: `tests/test_prevent_check.py` + grounded/g0 — 35 passed.
