# Deploying Anima prevention (evidence-bound refuse)

**5-minute start:** [PREVENTION_QUICKSTART.md](PREVENTION_QUICKSTART.md) (`from anima_prevent import guard`).  
**Claim lock:** [CLAIM_BOUNDARY.md](CLAIM_BOUNDARY.md) — not a universal hallucination killer.

**Standing claim (Stream 1 product):** When evidence is provided, Anima refuses unsupported entities/numbers/APIs/quotes instead of serving them. Does **not** eliminate hallucinations with empty or wrong evidence.

`shipping_claim` / `l0_product_ready` = Stream 1 only. TNNLS ΔW science is a **separate** track (`deltaw_tnnls_ready`); never market L0 refuse as the TNNLS result. Do not say “IEEE / ΔW killer” until `deltaw_tnnls_ready`.

Hypernet CORRECT arms when `correct_shipping` (G4) + fitted per-model zoo φ + `enable_server_correct`.
L0 remains the always-on safety net. Black-box hosts stay L0-only.

## Ship checklist

1. Wire `guard` / `POST /prevent` **after every generate** with retrieved evidence (or `long_context`).
2. Keep `require_evidence=true` / `prevention_require_evidence=true` (product default).
3. Enroll hosts: `prevent fit` or `hub.ensure(..., auto_fit=True)`.
4. Confirm claim sheet: `l0_product_ready` / `shipping_claim` for L0; `hypernet_eligible` only after G3b_coding pass.
5. Never set `use_eval_markers=True` on product traffic; sealed `hall_markers` are lab-only.
6. Dashboard: show refuse reason codes — do not echo secrets from citations.

## What got stronger

| Weak axis | Mitigation |
|-----------|------------|
| Long context needle loss | `long_context=` → compact CRITICAL FACT / founded-in / cites into L0 evidence |
| Fluent paraphrase | grounded low-overlap abstain (`l0_grounded_low_overlap`) |
| PascalCase + trailing acronyms | `FakeTimeoutAPI`-style symbols grounded against evidence |
| Hypernet always-z0 / worse teacher | support / abstain / noise objective; never-worse-teacher apply policy |
| Claim sheet path drift | `DEFAULT_PATH` → `benchmarks/reports/prevention/prevention_claim_sheet.json` |
| Multi-host | `PreventionHub` RLock slots + concurrent `hub-fit` |

L0 still precedes L1. Zoo `hypernet_ready` ≠ claim-sheet `hypernet_eligible`.

## Single host (Ollama / llama.cpp / HF)

```python
from anima_prevent import guard  # preferred SDK one-liner

out = guard(
    completion,
    evidence=retrieved_chunks,
    long_context=full_prompt_context,
    pack_id="grounded",  # or coding|cite|entity|numeric
)
served = out["display_text"]
```

```bash
python -m cli.run prevent check --text "..." --evidence "..." --pack coding
python -m cli.run prevent check --text "..." --long-context-file ctx.txt --pack grounded
```

API: `POST /prevent` `{text, evidence, long_context?, model?, pack, require_evidence?}`.

### FastAPI middleware (after generate)

```python
from fastapi import FastAPI, Request
from starlette.middleware.base import BaseHTTPMiddleware
from anima_prevent import guard

class PreventMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        return response  # prefer explicit post-generate guard in the route

app = FastAPI()

@app.post("/v1/complete")
async def complete(body: dict):
    raw = await your_llm(body["prompt"])
    out = guard(raw, evidence=body.get("evidence") or [], pack_id=body.get("pack", "grounded"))
    return {"text": out["display_text"], "abstain": out["abstain"], "reason": out["reason"]}
```

### Ollama drop-in

```python
import ollama
from anima_prevent import guard

r = ollama.chat(model="qwen2.5:1.5b", messages=[{"role": "user", "content": prompt}])
out = guard(r["message"]["content"], evidence=docs, pack_id="coding")
print(out["display_text"])
```

### Hugging Face `generate` drop-in

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from anima_prevent import guard

tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
ids = tok(prompt, return_tensors="pt")
out_ids = model.generate(**ids, max_new_tokens=128)
text = tok.decode(out_ids[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True)
checked = guard(text, evidence=chunks, pack_id="grounded")
```

## Auto-fit hypernet

```bash
python -m cli.run prevent fit --model Qwen/Qwen2.5-1.5B-Instruct --device cpu --steps 40
```

Objective: gold+E → `z_support`, trap+E → `z_abstain`, random E → `z_noise`. Ready = ≥60% support on gold **and** ≥60% abstain on trap.

## Many models

```bash
python -m cli.run prevent hub-fit --models Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct --device cpu
python -m cli.run prevent hub-status
```

## Docker sidecar

```bash
docker compose -f docker-compose.prevent.yml up --build
# POST :8010/prevent  /prevent/fit  GET /prevent/hub
```

## Prove coding / hypernet gates

```bash
pip install peft
python -m benchmarks.run_coding_prevention_push --model Qwen/Qwen2.5-1.5B-Instruct --device cpu
# Expect G3b_coding PASS with hall_reduction_abs > 0; L0_ship PASS
```

## Honest limits

- Empty / poisoned evidence → refuse or garbage-in; not a mind reader.
- Teacher-swap in lab runners is **not** production ΔW; shadow logs z when eligible; CORRECT needs G4 + server enable.
- Medical / exec product claims are out of scope.
