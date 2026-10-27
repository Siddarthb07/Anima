"""Ollama + Hugging Face post-generate sketches using anima_prevent.guard."""

from __future__ import annotations

from anima_prevent import guard


def after_ollama(completion: str, evidence: list[str], pack: str = "coding") -> str:
    return guard(completion, evidence=evidence, pack_id=pack)["display_text"]


def after_hf_generate(completion: str, evidence: list[str], pack: str = "grounded") -> str:
    return guard(completion, evidence=evidence, pack_id=pack)["display_text"]


if __name__ == "__main__":
    print(
        after_ollama(
            "Use FakeTimeoutAPI(timeout=999)",
            ["requests.get(url, timeout=30)"],
        )
    )
