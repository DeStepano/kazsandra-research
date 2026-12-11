# Phase 3 Protocol: Kazakh-specific representation and OOF selection

## Objective

Attempt a statistically defensible improvement over the frozen all6 baseline
(0.41630) and, if possible, over the reproduced official XLM-R (0.40861).
A candidate must improve group-aware out-of-fold validation first; the official
test is evaluated once after freezing.

## Frozen benchmark

- KazSAnDRA score classification, CC-BY-4.0.
- Official splits: 140,126 train / 17,516 valid / 17,516 test.
- Five classes, `class_id` 0–4 mapped to ratings 1–5.
- Primary metric: macro-F1 on the official 17,516-row test.
- Secondary: accuracy, weighted-F1, per-class F1, confusion, MAE, QWK.
- Published five-class reference: 0.39 (rounded).

## Frozen baseline

| Result | Test macro-F1 |
|---|---:|
| Primary best-by-valid | 0.41250 |
| all6 | 0.41630 |
| Weighted Phase 2 (exploratory) | 0.42043 |
| Official XLM-R reproduction | 0.40861 |

## Folds

- `results/folds/group_folds.csv`: 5-fold `StratifiedGroupKFold`
  (`group_id` = factorized normalized text). Identical normalized reviews never
  cross train/validation folds.
- `results/folds/random_folds.csv`: 5-fold stratified random split for
  comparison with the official benchmark distribution.
- `results/folds/fold_summary.json`: row counts and label counts.
- Both use seed 42.
- Group-aware results are an internal generalization check, not a replacement
  for the official test.

## Candidate models

### RemBERT (control)

- Model: `google/rembert`, sequence-classification head.
- Goal: reproduce the direct competitor from the original paper and measure
  error overlap with all6.
- Start with the official spirit (no class weights, lr 1e-5), but cap the run
  at the available GPU budget; any reduction must be documented.
- If the full run is infeasible, report a reduced run as a control, not as a
  new SOTA.

### Qwen3.5-4B Kazakh Base (primary attempt)

- Model: `issai/Qwen3.5-4B-Base-Kazakh-OptimizedTokenizer`.
- Classification head over the last non-padding token.
- LoRA adapters plus the classification head; ordinary cross-entropy first.
- One predetermined class-balance variant only after the vanilla run.
- 4-bit loading/LoRA is allowed; smoke-test VRAM and the available Transformers
  version before any long run.
- Prompt-only generation is not the primary method.

## Training and selection

1. Train only on train folds; never read held-out fold labels.
2. Compare on the same group-aware folds and the same random folds.
3. Finalists run three seeds; report mean and spread; do not select a lucky
   seed.
4. Bias calibration and ensemble weights use validation/OOF predictions only.
5. Freeze model, calibration, and ensemble before the official test.
6. Evaluate test once; no post-test configuration changes.
7. Compare against all6 with a paired bootstrap (10,000 resamples, seed 42).

## Ensemble utility

For each candidate report:

- standalone macro-F1;
- error overlap with all6;
- corrected vs broken examples;
- OOF ensemble gain over all6.

A model that is weaker standalone can still be useful only if it corrects a
meaningful number of all6 errors without breaking many correct predictions.

## Acceptance criterion

A candidate is accepted only if:

1. group-aware/OOF validation improves over the comparable XLM-R baseline;
2. the gain is stable across seeds/folds;
3. the official test exceeds 0.41630;
4. the paired 95% interval against all6 excludes zero;
5. scripts/configs/logits are reproducible.

Otherwise it remains exploratory and the frozen result stays all6 0.41630.

## Current status

| Item | Status |
|---|---|
| Group/random folds | complete |
| RemBERT control | not started |
| Qwen smoke test | not started |
| Qwen full run | conditional on smoke and budget |
| Final frozen evaluation | not started |
