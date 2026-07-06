#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPENCLAW_BIN="${ROOT}/openclaw-runtime/node_modules/.bin/openclaw"
PYTHON_BIN="${ROOT}/.venvs/clawgym311/bin/python"
OUT_DIR="${OUTPUT_FOLDER:-${ROOT}/clawgym_runs/deepseek_$(date +%Y%m%d_%H%M%S)}"

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "DEEPSEEK_API_KEY is required" >&2
  exit 2
fi

export OPENCLAW_HOME="${OPENCLAW_HOME:-${ROOT}/.openclaw-home}"
export OPENCLAW_PATH="${OPENCLAW_PATH:-${OPENCLAW_BIN}}"

"${OPENCLAW_BIN}" config patch --file "${ROOT}/clawgym_local/openclaw.deepseek.json5" >/dev/null

MODEL="deepseek/deepseek-v4-flash" \
DATASET="${DATASET:-${ROOT}/ClawGym-Bench/data/benchmark_data.jsonl}" \
OUTPUT_FOLDER="${OUT_DIR}" \
INDICES="${INDICES:-1,2,3}" \
ROLLOUTS="${ROLLOUTS:-1}" \
SCORE_MODE="${SCORE_MODE:-code}" \
TIMEOUT_SEC="${TIMEOUT_SEC:-1800}" \
REWARD_TIMEOUT_SEC="${REWARD_TIMEOUT_SEC:-120}" \
LOG_STYLE="${LOG_STYLE:-compact}" \
"${ROOT}/clawgym_local/run_rollout.sh"

"${PYTHON_BIN}" "${ROOT}/clawgym_local/convert_trajectory_to_chatml.py" "${OUT_DIR}"
