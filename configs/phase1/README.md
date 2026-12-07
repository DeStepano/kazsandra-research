# Phase 1 training configurations

The six YAML files define a reproducible GPU reimplementation of the Phase 1
model pool. They record model identifiers, seeds, sequence length, batch sizes,
epoch limits, optimizer settings, class-weight mode, early stopping, and AMP.

Important provenance note: the original Phase 1 training notebooks/scripts and
fine-tuned checkpoints were not retained in the public repository. Therefore,
these configs make the training pipeline executable and repeatable, but they
must not be described as an exact replay of the historical runs. Each new run
writes its full config, software versions, CUDA/GPU metadata, epoch history,
best epoch, validation metrics/logits/labels, and checkpoint under
`runs/phase1/<model>/`. The post-freeze evaluator writes official test
logits/labels and per-model metrics under `results/`.

Run from the repository root on a CUDA GPU:

```bash
pip install -e .
pip install -r requirements-train.txt
python scripts/download_data.py
bash scripts/reproduce_phase1.sh
```

Run one model:

```bash
python scripts/train_phase1.py --config configs/phase1/xlmr_base.yaml
```

The training script evaluates validation only by default and saves the selected
checkpoint. The one-command runner then calls
`scripts/evaluate_phase1_checkpoints.py` after all six runs have finished.
This performs the official test inference once, after the candidate runs have
been trained, and writes aligned validation/test logits and labels to
`results/logits/` with the canonical prefixes expected by
`src/kazsandra/ensemble.py`. Do not use `--evaluate-test` on each individual
training run when preserving a locked-test protocol; that flag is only for
explicit one-off diagnostics after model selection has been frozen.
