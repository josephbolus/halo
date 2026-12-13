#!/usr/bin/env bash
# The Reviewer — one-command eval on the three frozen eval sets.
#
#   bash competition/the_reviewer/eval.sh [BASE_MODEL] [ADAPTER]
#
# The submitted checkpoint is a LoRA adapter, so the contract is always
# base model + adapter: MODEL defaults to base Muse Glimmer 30B and ADAPTER
# to the submitted adapter repo. Score the bare baseline with:
#   bash competition/the_reviewer/eval.sh meta-models/Muse-Glimmer-30B none
# Runs inside the Halo 1.3.1 image (1 GPU, Hopper or Blackwell). Writes
# preds/report files and summary.json outside the repo tree (see OUT_DIR).
set -euo pipefail
cd "$(dirname "$0")"
MODEL="${1:-meta-models/Muse-Glimmer-30B}"
ADAPTER="${2:-xedeon/the-reviewer-glimmer-30b-lora}"
if [ "$ADAPTER" = "none" ]; then ADAPTER=""; fi
# Outputs go OUTSIDE the repository tree (reproduce rules); override with OUT_DIR.
ARGS=(--model "$MODEL" --eval-dir eval_data --out-dir "${OUT_DIR:-/tmp/the_reviewer_results}" --seed "${SEED:-17}")
if [ -n "$ADAPTER" ]; then ARGS+=(--adapter "$ADAPTER"); fi
if [ -n "${SETS:-}" ]; then ARGS+=(--sets "$SETS"); fi
python3 run_eval.py "${ARGS[@]}"
