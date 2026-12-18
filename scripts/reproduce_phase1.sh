#!/usr/bin/env bash
set -euo pipefail
for name in base seed_123 seed_2024 mbert no_weights mdeberta; do
  python scripts/train_phase1.py --config "configs/phase1/${name}.yaml" "$@"
done
