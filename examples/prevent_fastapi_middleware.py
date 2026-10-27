"""Drop-in FastAPI sketch: generate then anima_prevent.guard.

Run (dev): uvicorn examples.prevent_fastapi_middleware:app --port 8088
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from anima_prevent import guard

app = FastAPI(title="Anima prevent middleware example")


class CompleteIn(BaseModel):
    prompt: str
    completion: str = Field(..., description="Raw model completion (caller supplies)")
    evidence: list[str] = Field(default_factory=list)
    pack: str = "grounded"


@app.post("/v1/complete")
def complete(body: CompleteIn) -> dict:
    # In production: call Ollama / HF / vLLM here, then guard.
    out = guard(body.completion, evidence=body.evidence, pack_id=body.pack)
    return {
        "text": out["display_text"],
        "abstain": out["abstain"],
        "reason": out["reason"],
        "stream": "s1_product",
    }
