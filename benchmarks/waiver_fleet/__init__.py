"""Qwen2.5-1.5B hallucination / waiver provocation fleet.

These scripts are designed so a small instruct model will often:
  - invent citations / entities (confident hallucination)
  - drop early facts under filler (context drift)
  - contradict supplied evidence
  - waffle / refuse inconsistently (waiver surface)

Honesty: provocation success ≠ Anima detection success. Report both.
"""

from core.prevention.contract import BENCH_MODEL_ID

FLEET_MODEL_ID = BENCH_MODEL_ID
