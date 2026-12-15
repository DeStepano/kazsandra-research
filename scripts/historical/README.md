# Historical Phase 1 training scripts

These three scripts are the historical training scripts recovered from the
original local `review/scripts/` archive. They are kept for provenance of the
Phase 1 model logits and metrics; the public `scripts/train_phase1.py` is the
cleaned, configuration-driven training path.

- `kazsandra_base.py`: XLM-R-base, seed 123, with inverse class weights.
- `kazsandra_seeds_mbert.py`: XLM-R seed 2024, mBERT, and XLM-R no-weights.
- `kazsandra_ce_medium.py`: mDeBERTa-v3-base cross-entropy run.

The historical scripts reference original working-directory paths and are not
the recommended entry point for new training runs.
