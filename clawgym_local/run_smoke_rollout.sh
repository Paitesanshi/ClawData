#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENCLAW_BIN="${ROOT}/openclaw-runtime/node_modules/.bin/openclaw"
PYTHON_BIN="${ROOT}/.venvs/clawgym311/bin/python"
OPENCLAW_HOME_DIR="${ROOT}/.openclaw-home"
OUT_DIR="${ROOT}/clawgym_runs/smoke_$(date +%Y%m%d_%H%M%S)"

export OPENCLAW_HOME="${OPENCLAW_HOME_DIR}"
export OPENCLAW_PATH="${OPENCLAW_BIN}"

"${OPENCLAW_BIN}" config patch --file "${ROOT}/clawgym_local/openclaw.local-model.json5" >/dev/null

"${PYTHON_BIN}" -m internalbench \
  --dataset "${ROOT}/ClawGym-Bench/data/benchmark_data.jsonl" \
  --output-folder "${OUT_DIR}" \
  --model "localmock/smoke-model" \
  --score-mode code \
  --score-full-set \
  --rollouts 1 \
  --indices 1 \
  --timeout-sec 90 \
  --reward-timeout-sec 60 \
  --log-style compact \
  --no-stream-log

echo "${OUT_DIR}"
