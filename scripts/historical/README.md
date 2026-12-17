# Historical Phase 1 training scripts

These three scripts are the historical training scripts recovered from the
original local `review/scripts/` archive. They are kept for provenance of the
Phase 1 model logits and metrics; the public `scripts/train_phase1.py` is the
cleaned, configuration-driven training path.

- `kazsandra_base.py`: XLM-R-base, seed 42, with inverse class weights.
- `kazsandra_seeds_mbert.py`: adds XLM-R seed 123 (`run("seed_123", ..., 123)`,
  five epochs), XLM-R seed 2024, mBERT (seed 42), and XLM-R no-weights (seed 42,
  three epochs).
- `kazsandra_ce_medium.py`: mDeBERTa-v3-base cross-entropy run.

The historical protocol differs from the current configurable runner:

| Setting | Historical scripts | `scripts/train_phase1.py` |
|---|---|---|
| Learning rate | constant AdamW at `2e-5` | linear decay after optional warmup |
| Epochs | fixed five (three for no-weight XLM-R) | up to five (three for no-weight XLM-R), with early stopping patience 3 by default |
| Test evaluation | in the same script | separate `scripts/evaluate_phase1_checkpoints.py` command |

The historical scripts use a constant learning rate, select the best validation
macro-F1 checkpoint, and evaluate test in the same run. To reproduce that
schedule with the public runner, set `lr_schedule: constant` and
`early_stopping_patience: 0` in a config; keep test evaluation separate.
The historical scripts reference original working-directory paths and are not
the recommended entry point for new training runs.
