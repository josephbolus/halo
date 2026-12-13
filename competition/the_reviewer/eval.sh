#!/usr/bin/env bash
# The Reviewer — one-command eval on the three frozen eval sets.
#
#   bash competition/the_reviewer/eval.sh [MODEL] [ADAPTER]
#
# MODEL defaults to the submitted checkpoint; pass the base model id to score
# the baseline. ADAPTER is an optional LoRA repo/path applied on top of MODEL.
# Runs inside the Halo 1.3.1 image (1 GPU, Hopper or Blackwell). Writes
# preds/report files and summary.json under competition/the_reviewer/results/.
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${1:-HALO_HF_NAMESPACE/the-reviewer-glimmer-30b-lora}"
ADAPTER="${2:-}"
ARGS=(--model "$MODEL" --eval-dir eval_data --out-dir results --seed "${SEED:-17}")
if [ -n "$ADAPTER" ]; then ARGS+=(--adapter "$ADAPTER"); fi
python3 run_eval.py "${ARGS[@]}"
