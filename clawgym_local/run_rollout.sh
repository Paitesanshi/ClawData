#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENCLAW_BIN="${ROOT}/openclaw-runtime/node_modules/.bin/openclaw"
PYTHON_BIN="${ROOT}/.venvs/clawgym311/bin/python"

DATASET="${DATASET:-${ROOT}/ClawGym-Bench/data/benchmark_data.jsonl}"
OUTPUT_FOLDER="${OUTPUT_FOLDER:-${ROOT}/clawgym_runs/rollout_$(date +%Y%m%d_%H%M%S)}"
MODEL="${MODEL:-localmock/smoke-model}"
INDICES="${INDICES:-1}"
ROLLOUTS="${ROLLOUTS:-1}"
SCORE_MODE="${SCORE_MODE:-code}"
TIMEOUT_SEC="${TIMEOUT_SEC:-3000}"
REWARD_TIMEOUT_SEC="${REWARD_TIMEOUT_SEC:-120}"
LOG_STYLE="${LOG_STYLE:-compact}"

export OPENCLAW_HOME="${OPENCLAW_HOME:-${ROOT}/.openclaw-home}"
export OPENCLAW_PATH="${OPENCLAW_PATH:-${OPENCLAW_BIN}}"

if [[ "${MODEL}" == "localmock/smoke-model" ]]; then
  "${OPENCLAW_BIN}" config patch --file "${ROOT}/clawgym_local/openclaw.local-model.json5" >/dev/null
fi

ARGS=(
  --dataset "${DATASET}"
  --output-folder "${OUTPUT_FOLDER}"
  --model "${MODEL}"
  --score-mode "${SCORE_MODE}"
  --rollouts "${ROLLOUTS}"
  --indices "${INDICES}"
  --timeout-sec "${TIMEOUT_SEC}"
  --reward-timeout-sec "${REWARD_TIMEOUT_SEC}"
  --log-style "${LOG_STYLE}"
)

if [[ "${SCORE_FULL_SET:-1}" == "1" ]]; then
  ARGS+=(--score-full-set)
fi
if [[ "${STREAM_LOG:-0}" != "1" ]]; then
  ARGS+=(--no-stream-log)
fi

"${PYTHON_BIN}" -m internalbench "${ARGS[@]}" "$@"

echo "${OUTPUT_FOLDER}"
