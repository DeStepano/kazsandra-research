# Phase 4 protocol: nested ensemble selection and exploratory test

**Status:** completed; accepted on validation; test evaluation exploratory
**Date:** 2026-12-11
**Scope:** KazSAnDRA five-class score classification (ratings 1–5), macro-F1

## 1. Question and claim boundary

Phase 4 asks whether a predeclared ensemble-selection procedure can outperform
the fixed Phase 1 `all6` reference on held-out groups from the official
validation set, using an already-trained model pool and no new encoder training.

The result is an **internal nested-validation signal conditional on the frozen
model pool**. It is not an unbiased estimate for one fixed subset and not a
confirmation of the full model-development pipeline. The official test split was
reused in earlier phases; the final test evaluation is therefore **exploratory**
and is not used for selection, calibration, thresholds, or stopping decisions.

The paper's 0.39 is the best directly comparable published five-class
macro-F1 located for this benchmark as of 11 December 2026. The final raw test
score is numerically above 0.39, but the paper's exact unrounded score and
per-example predictions are unavailable, so statistical superiority over the
published result cannot be established. We describe the outcome as a
**potential** improvement, not confirmed state of the art.

## 2. Candidate pool and excluded models

The checked-in manifest is `configs/phase4_models.yaml`. It defines 16 eligible
candidates, validated from saved validation logits with shape `(17516, 5)`:

- Phase 1: `base`, `seed_123`, `seed_2024`, `mbert`, `no_weights`,
  `mdeberta_base_ce`;
- Phase 2: `xlmr_repro`, `kaz_roberta`, `kazbert`, `threshold_bce`;
- additional: `duplicate_soft`, `hierarchical`, `mdeberta_raw`,
  `mdeberta_raw_domain`, `xlmr_mlm`, `xlmr_sqrt`.

`threshold_bce` is the independent cumulative-threshold BCE model (legacy
artifact prefix `corn`); its four outputs are converted to a five-class
probability distribution by the tested monotonicity/differencing rule before
probability averaging.

`all6` is the fixed six-model Phase 1 reference and is force-included during
selection as a comparison anchor. We did not add the precomputed
`best-by-valid` ensemble as a candidate or baseline because we had selected it
on the full validation set. The exhaustive search can still select the same
five members using only the corresponding outer training rows. With 16 eligible members there are `2^16 - 1 = 65,535`
non-empty subsets.

## 3. Data rules

- The search consumes only validation logits and validation labels. The search
  config (`configs/phase4_search.yaml`) must not contain test paths or test
  split keys. Test arrays are loaded only by the separate frozen test
  evaluation, using `configs/phase4_test.yaml`.
- Group IDs come from factorizing the project's single normalized-text
  representation (`kazsandra.data.normalize_text.v1`). All rows with the same
  normalized text stay in one fold, including groups with conflicting labels.
- The full validation set is the primary evaluation. A mandatory train-overlap
  sensitivity analysis reports the validation subset whose normalized text does
  not occur in the training split (16,938 rows; 578 overlapping rows in 552
  groups; 51 conflicting-label groups).
- No raw review text, model weights, or credentials are written to Phase 4
  artifacts.

## 4. Nested protocol

- Outer evaluation: repeated 5-fold group-aware splits with seeds `42` and
  `2026` (2 repeats).
- Inner selection inside each outer-training fold: 5 group-aware folds with
  seed `42`.
- Stage A: exhaustive equal-weight probability screen over all non-empty
  subsets on the outer-training labels; retain `K_A = 256` and force-include
  `all6`.
- Stage B: fit the corrected deterministic sequential-coordinate `tune_bias` on
  inner-training rows only; score all `K_A` candidates by pooled inner OOF
  macro-F1 after concatenating inner-held-out predictions, and retain the top
  `K_B = 32` for inspection.
- Stage C: equal probability averaging is the selected aggregation rule. The
  protocol allows a shared-temperature diagnostic, but the accepted
  configuration uses equal weights and no temperature scaling. The
  implementation selects the highest pooled inner-OOF macro-F1; no
  one-standard-error tie-break is applied.
- Outer evaluation: refit the chosen bias on all outer-training rows, apply it
  once to the outer holdout, and store predictions for the paired comparison.
- Statistics: paired group bootstrap over normalized-text groups with 10,000
  replicates and seed `42`; one group draw is shared across both repeats and
  both procedures. Repeat-level deltas are averaged within each replicate.

## 5. Commands

Run from the repository root with the project environment:

```bash
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode nested-cv
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode final-valid-selection
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode final-test-eval --test-config configs/phase4_test.yaml
```

The first command must complete before `final-valid-selection`; the frozen
selection artifact must exist before `final-test-eval`. `final-test-eval`
refuses to run without the frozen selection and does not refit any parameter.

## 6. Acceptance criteria

The predeclared validation acceptance rule required all of the following:

1. the nested-OOF pooled macro-F1 delta versus fold-calibrated `all6` is
   positive;
2. the paired group-bootstrap 95% CI excludes zero on the positive side;
3. the direction is stable across repeats and folds (all repeats positive and
   at least half of the outer folds improve);
4. no material collapse in class-2 or class-3 F1 (maximum tolerated absolute
   drop 0.01);
5. the train-nonoverlap sensitivity delta is non-negative.

## 7. Recorded result

- Nested selection procedure: mean macro-F1 **0.4270115620** versus `all6`
  **0.4189315431**.
- Repeated paired group-bootstrap delta **+0.0080800190**, 95% CI
  **[0.0012504850, 0.0149282472]**; repeat deltas **+0.0113114190** (seed 42)
  and **+0.0048486189** (seed 2026); 8/10 outer folds positive.
- Guards: class-2 F1 delta +0.0067583782 (support 1,438); class-3 F1 delta
  +0.0125723866 (support 2,280); train-nonoverlap delta **+0.0083654781** on
  16,938 rows. All guards passed; `accepted: true`.
- Frozen full-validation selection: `xlmr_repro, kazbert, hierarchical,
  mdeberta_raw_domain, xlmr_sqrt` with bias
  `[-0.4, 0.0, 0.1, -0.1, 0.0]` and equal probability averaging.
- Full-validation metrics for the frozen subset: raw **0.4245074475**,
  calibrated **0.4348093788**.
- Final exploratory test: raw macro-F1 **0.4233633674** (accuracy 0.7458895),
  calibrated macro-F1 **0.4176963870** (accuracy 0.7408655). Calibration hurt on
  test. The raw test value is the highest point estimate in this project, but it
  is exploratory and is not a confirmed SotA claim.

## 8. Artifact paths

- `results/metrics/phase4_nested_cv.json` — nested OOF scores, fold/repeat
  results, CI, acceptance decision, selected-subset and model-inclusion
  frequencies.
- `results/metrics/phase4_shortlists.json` — per-outer-fold Stage A/B/C
  choices and predictions.
- `results/oof/phase4_valid_oof.npz` — row IDs, labels, groups, repeat OOF
  probabilities/predictions for Phase 4 and `all6`.
- `results/folds/phase4_outer_folds.csv` and
  `results/folds/phase4_inner_folds.csv` — fold assignments.
- `results/metrics/phase4_train_overlap_sensitivity.json` — train-overlap
  sensitivity.
- `results/selection/phase4_frozen_selection.json` — frozen full-validation
  selection, bias, hashes, and provenance.
- `results/metrics/phase4_final_test_exploratory.json` — one-shot exploratory
  test metrics.
- `results/logs/phase4_run.log` — run progress and finish markers.

## 9. Interpretation limits

The nested CV evaluates the **selection procedure**, not a fixed subset:
different outer folds selected different subsets. The outer folds isolate Phase
4 subset/calibration choices from their holdout labels, but they do not undo the
fact that candidate checkpoints and earlier design choices already used the
official validation set. A fully independent confirmation would require
retraining or reselecting candidates inside every outer split, or a new external
holdout. Neither is part of Phase 4.

The test result is reported once from the frozen selection and must not be used
to revise the model, bias, threshold, or wording. If validation and test
disagree — as they do for calibration here — the discrepancy is reported
transparently rather than repaired by another test search.
