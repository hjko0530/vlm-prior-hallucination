#!/bin/bash
set -euo pipefail
OUT="$ROOT"/unclear_experiments_qwen2.5/visual_counterfact_degrade_minus_gauss
SUBSET="$ROOT"/unclear_experiments_qwen2.5/visual_counterfact_blur_pad_steer25
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export TRANSFORMERS_VERBOSITY=error
export PYTHONUNBUFFERED=1
echo "=== $(date -Is) RESUME size on GPU1 ===" | tee -a "$OUT/run.log"
${PYTHON:-python} run_visual_counterfact_degrade_minus_gauss_qwen25.py \
  --device 0 --frac 0.25 --splits size \
  --subset_dir "$SUBSET" \
  --layers 27 --gammas 5.0 \
  --blur_radii 0 4 8 16 24 32 \
  --pad_ns 1 2 4 6 8 \
  --crop_keeps 1.0 0.75 0.5 0.35 0.25 \
  --out_dir "$OUT" \
  2>&1 | tee -a "$OUT/run.log"
echo EXIT=$? | tee -a "$OUT/run.log"
