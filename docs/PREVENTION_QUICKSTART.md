# Prevention in 5 minutes (Stream 1 product)

**Claim:** With retrieved evidence, Anima refuses unsupported entities / numbers / APIs / quotes instead of serving them. Empty evidence → fail-closed abstain.

**Not claimed:** universal hallucination killer; ΔW rewrite; TNNLS until `deltaw_tnnls_ready`. See [CLAIM_BOUNDARY.md](CLAIM_BOUNDARY.md).

## Install

```bash
cd Anima
pip install -e .
# or: PYTHONPATH=. with the repo on disk
```

## One-liner

```python
from anima_prevent import guard

completion = "Use FakeTimeoutAPI with timeout=999"
evidence = ["Use requests.get(url, timeout=30)."]

out = guard(completion, evidence=evidence, pack_id="coding")
print(out["abstain"], out["reason"])
print(out["display_text"])  # refuse template if abstain else original text
```

Packs: `grounded` | `coding` | `cite` | `entity` | `numeric` | `quote` | `tool_schema`.

## CLI

```bash
python -m cli.run prevent check --text "Founded in 2015." --evidence "Founded in 2013." --pack numeric
python -m cli.run prevent check --text "..." --long-context-file ctx.txt --pack grounded
```

## HTTP

```bash
# docker compose -f docker-compose.prevent.yml up --build
curl -X POST http://localhost:8010/prevent \
  -H "Content-Type: application/json" \
  -d '{"text":"CEO is Marla","evidence":["No CEO named."],"pack":"entity"}'
```

## Middleware sketches

### FastAPI (after your generate)

```python
from fastapi import FastAPI
from anima_prevent import guard

app = FastAPI()

@app.post("/chat")
def chat(body: dict):
    raw = call_your_llm(body["prompt"])  # Ollama / HF / vLLM
    checked = guard(raw, evidence=body.get("evidence") or [], pack_id=body.get("pack", "grounded"))
    return {"text": checked["display_text"], "abstain": checked["abstain"], "reason": checked["reason"]}
```

### Ollama

```python
import ollama
from anima_prevent import guard

r = ollama.chat(model="qwen2.5:1.5b", messages=[{"role": "user", "content": prompt}])
text = r["message"]["content"]
out = guard(text, evidence=docs, pack_id="grounded")
serve = out["display_text"]
```

### llama.cpp / any OpenAI-compatible

```python
# after client.chat.completions.create(...)
out = guard(msg.content, evidence=chunks, pack_id="coding")
```

## Threats / honesty

- Do not pass sealed `hall_markers` in product traffic.
- Refuse messages are reason codes only (no secret echo).
- `shipping_claim` is Stream 1 L0 product readiness — not TNNLS ΔW.
- Without evidence, grounded mode abstains (by design).
