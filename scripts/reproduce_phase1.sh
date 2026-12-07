#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on a CUDA GPU.
# These configs are a reproducible reimplementation of Phase 1, not a claim
# of bitwise/historical replay (the original scripts/checkpoints were not kept).
CONFIGS=(
  configs/phase1/xlmr_base.yaml
  configs/phase1/xlmr_seed_123.yaml
  configs/phase1/xlmr_seed_2024.yaml
  configs/phase1/mbert.yaml
  configs/phase1/xlmr_no_weights.yaml
  configs/phase1/mdeberta.yaml
)

for config in "${CONFIGS[@]}"; do
  echo "===== Training ${config} ====="
  python scripts/train_phase1.py --config "${config}"
done

# Only after every candidate and ensemble choice is frozen on validation,
# evaluate the official test once and create canonical aligned prediction files.
python scripts/evaluate_phase1_checkpoints.py --configs "${CONFIGS[@]}"
