# Model Card: Phase 1 reference models

## XLM-R-base

- Backbone: `FacebookAI/xlm-roberta-base`.
- Five-class sequence classification head.
- Training: AdamW, max_len 128, class weights for the main base run.
- Primary metric: macro-F1 on the official 17,516-row test split.
- Test raw macro-F1: 0.39075.
- Test tuned macro-F1 (class bias selected on validation only): 0.40191.

## mDeBERTa-v3-base CE

- Backbone: `microsoft/mdeberta-v3-base`.
- Cross-entropy with class weights; no focal loss.
- Test raw macro-F1: 0.39922; test tuned (class bias selected on validation): 0.40416.

## Softmax ensemble all6

- Members: XLM-R-base, XLM-R seed 123, XLM-R seed 2024, mBERT,
  XLM-R without class weights, mDeBERTa-v3-base CE.
- No learned weights; equal softmax averaging.
- Class bias selected on validation only.
- Official test macro-F1: 0.41630; 95% bootstrap CI [0.40608, 0.42649] (n=10,000).
- Group bootstrap by normalized text: [0.40626, 0.42624] (n=10,000).
- `best_by_valid` variant without mBERT: 0.41250.

## Selection protocol and caveat

Bias calibration was performed on validation only. The composition of `all6`
was compared after test results had already been inspected in earlier
experiments, so it is **not** a clean pre-registered selection. The primary
conservative result is therefore `best_by_valid` at **0.41250**, selected on
validation. `all6` at **0.41630** is reported as an additional all-model
sensitivity result, not as the primary method. The raw all6 result before
bias calibration is **0.40347**. All three views should appear in the report so
the selection history is explicit.

## Negative results

XLM-R-large collapsed to predicting only majority class 4 (test macro-F1
0.1678, equal to the always-class-4 baseline). Focal loss combined with class
weights over-corrected mDeBERTa-v3-base toward the minority classes (validation
accuracy 0.13, macro-F1 0.19). Both are documented as negative ablations, not
final models; see `docs/EXPERIMENT_LOG.md` sections 6 and 15.6.
