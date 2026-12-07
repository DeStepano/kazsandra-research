# Phase 1 training configurations

The six YAML files define a reproducible GPU reimplementation of the Phase 1
model pool. They record model identifiers, seeds, sequence length, batch sizes,
epoch limits, optimizer settings, class-weight mode, early stopping, and AMP.

Important provenance note: the original Phase 1 training notebooks/scripts and
fine-tuned checkpoints were not retained in the public repository. Therefore,
these configs make the training pipeline executable and repeatable, but they
must not be described as an exact replay of the historical runs. Each new run
writes its full config, software versions, CUDA/GPU metadata, epoch history,
best epoch, validation/test metrics, logits, labels, and (optionally) checkpoint
under `runs/phase1/<model>/`.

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

After all six runs finish, copy each run's `valid_logits.npy`, `valid_labels.npy`,
`test_logits.npy`, and `test_labels.npy` to `results/logits/` using the prefixes
expected by `src/kazsandra/ensemble.py` (`base`, `seed_123`, `seed_2024`,
`mbert`, `no_weights`, `mdeberta_base_ce`). Do not overwrite the frozen
historical logits when performing a fresh rerun; archive new outputs separately
and compare them first.
