#!/usr/bin/env bash
# Download the public datasets and (optionally) model weights used by this repo.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data"
MODELS="$ROOT/models"
mkdir -p "$DATA" "$MODELS"

if ! command -v huggingface-cli >/dev/null 2>&1 && ! command -v hf >/dev/null 2>&1; then
  echo "Install huggingface_hub first: pip install -U huggingface_hub"
  exit 1
fi

HF_DL=(huggingface-cli download)
if command -v hf >/dev/null 2>&1; then
  HF_DL=(hf download)
fi

echo "==> CDH-Bench"
"${HF_DL[@]}" cks19999/CDH-Bench --repo-type dataset --local-dir "$DATA/CDH-Bench"

echo "==> Visual-Counterfact"
"${HF_DL[@]}" mgolov/Visual-Counterfact --repo-type dataset --local-dir "$DATA/Visual-Counterfact"
mkdir -p "$ROOT/experiments/Visual-Counterfact"
ln -sfn "$DATA/Visual-Counterfact/data" "$ROOT/experiments/Visual-Counterfact/data"

if [[ "${DOWNLOAD_MODELS:-0}" == "1" ]]; then
  echo "==> Qwen2.5-VL-7B-Instruct"
  "${HF_DL[@]}" Qwen/Qwen2.5-VL-7B-Instruct --local-dir "$MODELS/Qwen2.5-VL-7B-Instruct"
  echo "==> Qwen3-VL-8B-Instruct"
  "${HF_DL[@]}" Qwen/Qwen3-VL-8B-Instruct --local-dir "$MODELS/Qwen3-VL-8B-Instruct"
else
  echo "Skip model download. Re-run with DOWNLOAD_MODELS=1 to fetch Qwen weights."
fi

echo "Done."
echo "CDH-Bench:          $DATA/CDH-Bench"
echo "Visual-Counterfact: $DATA/Visual-Counterfact"
