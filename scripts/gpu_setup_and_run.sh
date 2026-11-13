#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/Anima
python3.12 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -U pip setuptools wheel
pip install -q torch --index-url https://download.pytorch.org/whl/cu124
pip install -q transformers accelerate peft safetensors sentencepiece protobuf \
  "numpy>=1.24,<2" typer rich pyyaml psutil fastapi uvicorn
export PYTHONPATH=/home/ubuntu/Anima
python - <<'PY'
import torch
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
PY

LOG=/home/ubuntu/Anima/benchmarks/reports/prevention/gpu_deltaw.log
mkdir -p "$(dirname "$LOG")"
echo "=== START $(date -u -Iseconds) ===" | tee "$LOG"

run_one () {
  local model="$1"
  local limit="$2"
  echo "=== MODEL $model ===" | tee -a "$LOG"
  python -m benchmarks.run_deltaw_coding_kill \
    --model "$model" \
    --device cuda \
    --steps 80 \
    --limit "$limit" \
    --max-new-tokens 96 \
    2>&1 | tee -a "$LOG"
}

run_one "Qwen/Qwen2.5-0.5B-Instruct" 10
run_one "Qwen/Qwen2.5-1.5B-Instruct" 10
run_one "HuggingFaceTB/SmolLM2-1.7B-Instruct" 8

echo "=== DONE $(date -u -Iseconds) ===" | tee -a "$LOG"
