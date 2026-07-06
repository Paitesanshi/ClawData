#!/usr/bin/env bash
set -euo pipefail


OUTPUT_FOLDER="path/to/output_folder"
DATASET="path/to/bench_data"

env -u OPENROUTER_API_KEY python3 -m internalbench \
  --dataset "$DATASET" \
  --output-folder "$OUTPUT_FOLDER" \
  --model '' \
  --score-mode hybrid \
  --code-weight 0.7 \
  --rubric-weight 0.3 \
  --judge-model '' \
  --judge-base-url '' \
  --judge-api-key '' \
  --timeout-sec 3000 \
  --log-style 'compact' \
  --start "0" \
  --end "200" \
  "$@"

# =========================
# Parameter Notes
# =========================
#
# --dataset:
# Passes the benchmark JSONL path into internalbench.
#
# --output-folder:
# Passes the output directory into internalbench.
#
# --model:
# Specifies model name in OpenClaw to use for solving each task like "sglang/ClawGym-4B"
#
# --score-mode:
# Controls how scoring is computed.
# Available options:
# - hybrid: use both code reward and rubric reward when available; combine them
#   with the configured weights.
# - code: use only code-based reward.
#
# --code-weight:
# Weight assigned to the code reward in hybrid scoring.
#
# --rubric-weight:
# Weight assigned to the rubric reward in hybrid scoring.
#
# --judge-model:
# Name of the LLM judge used for rubric scoring.
#
# --judge-base-url:
# Base URL of the OpenAI-compatible judge service.
#
# --judge-api-key:
# API key used to access the judge service.
#
# --timeout-sec:
# Maximum allowed rollout time per task, in seconds.
# 3000 means each task can run for up to 50 minutes before timing out.
#
# --log-style:
# Logging format during evaluation.
# Available options:
# - compact: print concise progress and score summaries.
# - detailed: print more verbose rollout and reward details.
#
# --start:
# Lower bound for task selection.
#
# --end:
# Upper bound for task selection.
