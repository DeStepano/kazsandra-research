# Model Card: reference and Phase 2 models

## XLM-R-base

- Backbone: `FacebookAI/xlm-roberta-base`.
- Five-class sequence classification head.
- Training: AdamW, max_len 128, class weights for the main base run.
- Primary metric: macro-F1 on the official 17,516-row test split.
- Test raw macro-F1: 0.39075.
- Test tuned macro-F1 (class bias selected on validation only): 0.40348.

## mDeBERTa-v3-base CE

- Backbone: `microsoft/mdeberta-v3-base`.
- Cross-entropy with class weights; no focal loss.
- Test raw macro-F1: 0.39922; test tuned (class bias selected on validation): 0.40418.

## Softmax ensemble all6

- Members: XLM-R-base, XLM-R seed 123, XLM-R seed 2024, mBERT,
  XLM-R without class weights, mDeBERTa-v3-base CE.
- No learned weights; equal softmax averaging.
- Class bias selected on validation only.
- Official test macro-F1: 0.41630; 95% bootstrap CI [0.40608, 0.42649] (n=10,000).
- Group bootstrap by normalized text: [0.40626, 0.42624] (n=10,000).
- `best_by_valid` variant without mBERT: 0.41250.

## Selection protocol and caveat

Bias calibration for all reported ensembles was performed on validation only.
On 9 December an auxiliary ensemble-weight experiment fitted biases to test
labels after selecting weights on validation; its tuned scores are withdrawn
and its corrected validation-only values are recorded in
`results/metrics/ensemble_optimization.json`, not in the main tables. The
composition of `all6` was compared after test results had already been
inspected in earlier experiments, so it is **not** a clean pre-registered
selection. The primary
conservative result is therefore `best_by_valid` at **0.41250**, selected on
validation. `all6` at **0.41630** is reported as an additional all-model
sensitivity result, not as the primary method. The raw all6 result before
bias calibration is **0.40347**. All three views should appear in the report so
the selection history is explicit.

## Primary ensemble versus XLM-R

Under the same validation-only bias procedure, the primary ensemble is
+0.00903 macro-F1 above Phase~1 XLM-R-base (paired group-bootstrap 95% CI
[0.00106, 0.01703]), +0.00251 above XLM-R without class weights (paired
group-bootstrap 95% CI [-0.00606, 0.01115], which includes zero), and +0.00390
above the local official-recipe XLM-R reproduction (paired group-bootstrap 95% CI
[-0.00642, 0.01439], which includes zero). The local official-recipe XLM-R reproduction uses
a different training recipe, so the second comparison is a baseline check, not
an identical-configuration ablation. The ensemble is not statistically proven
to outperform the local official-recipe XLM-R reproduction.

## Phase 2 reference models

| Model | Valid tuned | Test raw | Test tuned |
|---|---:|---:|---:|
| Official XLM-R reproduction (16 epochs, no weights) | 0.41357 | 0.39461 | 0.40861 |
| Kaz-RoBERTa conversational | 0.41190 | 0.37944 | 0.39782 |
| KazBERT | 0.40152 | 0.37081 | 0.37933 |
| MLM 3 epochs + XLM-R | 0.41704 | 0.39307 | 0.41071 |
| sqrt class weights, XLM-R | 0.41421 | 0.40704 | 0.40975 |
| Independent threshold-BCE, native decode (legacy artifact prefix `corn`) | 0.39255 | 0.39195 | — |

The strongest standalone Phase 2 model is MLM 3 epochs + XLM-R (0.41071), followed by sqrt class weights, XLM-R (0.40975), then the local official-recipe XLM-R reproduction (0.40861).
Kaz-RoBERTa and KazBERT are weaker alone but add diversity to the ensemble.
The ordinal diagnostic uses four independent cumulative-threshold outputs
trained with binary cross-entropy and is decoded with `(logit > 0).sum()`. It is
not a formal CORN implementation (there are no conditional risk sets). The
0.39195 test score is the native threshold-count decode, not a five-class
bias-calibrated score. Legacy artifact filenames retain the `corn` prefix.

## Phase 2 extended ensemble

| Ensemble | Valid tuned | Test raw | Test tuned |
|---|---:|---:|---:|
| all6 | 0.42316 | 0.40347 | 0.41630 |
| all6 + local XLM-R reproduction | 0.42718 | 0.40907 | 0.41773 |
| all6 + KazBERT | 0.42651 | 0.40307 | 0.41903 |
| all6 + local XLM-R + KazBERT | 0.42883 | 0.40542 | 0.41893 |
| all6 + sqrt + MLM + XLM-R | 0.42796 | 0.41274 | **0.42177** |
| weighted all6 + XLM-R + KazBERT | 0.42830 | 0.40361 | 0.42043 |

The best point estimate is 0.42177 from all6 + sqrt + MLM + local official-recipe XLM-R
reproduction, with a 95% row-bootstrap CI of [0.41129, 0.43231]. The paired
difference from all6 is +0.00547 with a paired row-bootstrap 95% interval of
[-0.00124, 0.01242], so the improvement over all6 is not statistically
significant. A retrospective paired group-bootstrap comparison with primary is
+0.00926 (95% CI [0.00210, 0.01650]); it is retrospective because the Phase 2
candidate was selected after earlier test inspection. The extended ensemble is a sensitivity result;
the primary conservative result remains the validation-selected best-by-valid
ensemble at 0.41250, while all6 is 0.41630.

## Phase 4 nested-selected ensemble

Phase 4 selected from a fixed pool of 16 already-trained models using repeated
nested group-aware validation CV. The selection procedure achieved mean
macro-F1 **0.42701** versus **0.41893** for fold-calibrated all6, with a
repeated paired group-bootstrap delta of **+0.00808** (95% CI
[0.00125, 0.01493]); all predeclared guards passed. The frozen full-validation
subset is `xlmr_repro, kazbert, hierarchical, mdeberta_raw_domain, xlmr_sqrt`
with bias `[-0.4, 0.0, 0.1, -0.1, 0.0]` and equal probability averaging.

The one-shot test evaluation is exploratory: raw macro-F1 **0.42336** (accuracy
0.74589), calibrated **0.41770** (accuracy 0.74087). Calibration hurt on test.
The raw value is the highest point estimate in the project but is not a
confirmed state-of-the-art claim because the test split was reused and the
nested result evaluates the selection procedure conditional on a frozen pool.

## Negative results

XLM-R-large collapsed to predicting only majority class 4 (test macro-F1
0.1678, equal to the always-class-4 baseline). Focal loss combined with class
weights over-corrected mDeBERTa-v3-base toward the minority classes (validation
accuracy 0.13, macro-F1 0.19). Both are documented as negative ablations, not
final models.
