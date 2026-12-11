# Phase 4 — Nested Exhaustive Ensemble Search Design

**Status:** proposed for review  
**Date:** 2026-12-11  
**Scope:** KazSAnDRA five-class score classification, official test macro-F1  
**Baseline:** frozen all6 ensemble, test macro-F1 **0.41630**

## 1. Purpose

The project has tried several new encoders, losses, and domain/duplicate variants.
None produced a statistically defensible improvement over the frozen all6
ensemble. Phase 4 asks a narrower question:

> Can a different combination of the already trained models improve group-aware
> validation macro-F1 over all6, consistently across folds, without touching the
> official test during selection?

This phase does **not** train new models. It uses saved validation/test logits
and labels only. New training (mBART-50, logit adjustment, conflicting-group
training) is out of scope until this search is exhausted.

## 2. Current benchmark and claim boundary

| Role | Model | Test raw | Test tuned |
|---|---|---:|---:|
| Primary conservative | best-by-valid | 0.39668 | **0.41250** |
| Frozen Phase 1 | all6 | 0.40347 | **0.41630** |
| Exploratory Phase 2 | weighted all6 + XLM-R + KazBERT | 0.40361 | **0.42043** |
| Exploratory post-Phase-2 | all6 + sqrt + MLM + XLM-R repro | 0.41274 | **0.42177** |
| Reproduction | official XLM-R | 0.39461 | 0.40991 |
| Published reference | Yeshpanov & Varol 2024 | — | 0.39 |

The published **0.39** is the best directly comparable five-class result found.
2026 works with higher accuracy/F1 use binary/three-class formulations or
different samples and are not direct competitors.

A statistically confirmed claim over **0.39** is impossible with the current
evidence base: the published number is rounded and the authors' per-example
predictions are unavailable. Phase 4 therefore targets a statistically
defensible improvement over **all6** on group-aware validation, followed by one
exploratory official-test evaluation. The final wording must be
**potential new SotA / numerically surpasses**, not `confirmed SotA`.

## 3. Data and invariants

- Official validation: 17,516 rows; official test: 17,516 rows.
- Five classes: `class_id` 0–4 mapped to ratings 1–5.
- All candidate models must have complete validation and test logits with:
  - shape `(17516, 5)`;
  - labels identical to the base labels, element for element;
  - finite values;
  - the same row order as the official CSV.
- Group id for validation: factorized normalized text. Identical normalized
  reviews stay in the same group and never cross folds.
- Test is loaded only for the final frozen evaluation and for the final
  descriptive metrics. It is not used to rank subsets, choose bias, choose
  weights, or choose a seed.

## 4. Candidate pool

Known saved 5-class logits include:

- Phase 1: `base`, `seed_123`, `seed_2024`, `mbert`, `no_weights`,
  `mdeberta_base_ce`;
- Phase 2: `xlmr_repro`, `kaz_roberta`, `kazbert`, `corn` (converted from four
  thresholds);
- additional: `duplicate_soft`, `hierarchical`, `mdeberta_raw`,
  `mdeberta_raw_domain`, `xlmr_mlm`, `xlmr_sqrt`.

The runtime pool is the subset of these models that passes the invariants in
Section 3. With 16 models the search space is `2^16 - 1 = 65,535` non-empty
subsets. The script must print the actual `N` and search-space size before
starting.

HPLT full, RemBERT, Qwen, translation, and character models are excluded unless
complete aligned validation/test logits are added later. They are not part of
this design's success claim.

## 5. Search protocol

### 5.1 Outer validation folds

Create group-aware 5-fold splits on the official validation set. Use repeated
splits with at least two fold seeds if runtime permits; the primary run uses
seed 42. Store the fold assignment in `results/folds/phase4_valid_folds.csv`.

### 5.2 Stage A — exhaustive equal-weight screening

For every non-empty subset `S`:

1. Convert each member's logits to probabilities with a stable softmax.
2. Average probabilities equally over `S`.
3. Predict `argmax` on validation.
4. Compute raw macro-F1 (no bias).
5. Rank all subsets by raw validation macro-F1.

Stage A is a parameter-free screening step. It intentionally uses full
validation because it has no fitted weights; this selection step is recorded as
a source of selection risk. Keep the top `K_A = 256` subsets.

`all6` and `best-by-valid` must be included as reference candidates even if
screening would not rank them in the top 256.

### 5.3 Stage B — nested bias calibration

For each Stage A shortlist subset:

1. Run group-aware 5-fold validation.
2. For each fold, fit the class-bias vector on the four training folds with the
   corrected sequential `tune_bias`.
3. Evaluate the held-out fold without refitting.
4. Aggregate out-of-fold predictions and compute mean OOF macro-F1.
5. Repeat for the reference all6 and best-by-valid candidates.

Stage B selects by mean OOF macro-F1, not by full-validation test score.
Keep the top `K_B = 32` subsets.

### 5.4 Stage C — limited aggregation variants

For the Stage B shortlist only, evaluate:

- equal probability averaging;
- temperature-scaled probability averaging with a small grid
  `T in {0.7, 0.85, 1.0, 1.2, 1.5}`, temperature fitted within each training
  fold;
- group weights for the Phase 1 block, reproduced XLM-R block, and
  Kazakh-specific block, if those groups exist in the subset;
- logit averaging as a diagnostic, not a default.

Weights and temperatures are fitted only on the four training folds and
evaluated on the held-out fold. No individual per-model weight optimization is
allowed in Phase 4; it would create too much selection freedom.

Choose the final candidate by mean OOF macro-F1, with one-standard-error
parsimony: if candidates are within one standard error, prefer fewer models.

## 6. Statistics and acceptance

For the final candidate and all6, compute:

- mean group-OOF macro-F1 and per-fold scores;
- paired group bootstrap of the macro-F1 difference, 10,000 resamples, seed 42;
- ordinary paired bootstrap as a diagnostic;
- per-class F1 on validation OOF predictions;
- confusion matrix on validation OOF predictions;
- error overlap: corrected and broken examples versus all6.

The candidate is accepted only if all of the following hold:

1. Mean group-OOF macro-F1 is higher than all6.
2. The paired group-bootstrap 95% CI for the difference excludes zero.
3. The candidate improves in at least 4 of 5 folds.
4. F1 for classes 2 and 3 does not collapse relative to all6.
5. The candidate remains better than all6 after the final frozen test
   evaluation.

If no candidate satisfies criteria 1–4, Phase 4 stops and all6 remains the
frozen result. The test set is not used to rescue a failed candidate.

If a candidate passes validation criteria, freeze the subset, bias, and any
temperature/weights, evaluate the official test once, and record the result as
**exploratory**. No further changes are allowed after seeing the test.

## 7. Components and interfaces

### `src/kazsandra/metrics.py`

- Fix `tune_bias` so that a selected coordinate update is applied immediately
  before moving to the next class (sequential coordinate descent).
- Add `paired_group_bootstrap(y_true, pred_a, pred_b, groups, n=10000, seed=42)`.
- Keep existing `macro_f1`, `bootstrap_ci`, `paired_bootstrap`,
  `group_bootstrap_ci` behavior stable.

### `src/kazsandra/ensemble.py`

- Keep existing `softmax`, `average_probabilities`, `weighted_probabilities`,
  `probabilities_to_logits`, and CORN conversion.
- Add a small helper for subset enumeration if needed; it must be deterministic
  and yield non-empty tuples.

### `scripts/phase4_search.py`

CLI:

```bash
python scripts/phase4_search.py --config configs/phase4_search.yaml
```

Responsibilities:

- load and validate all candidate arrays;
- build/save validation group folds;
- run Stage A/B/C;
- write JSON/CSV artifacts;
- print the selected candidate and acceptance decision;
- never read test until the final frozen evaluation.

### `configs/phase4_search.yaml`

Contains:

- model names and logits directory;
- fold count/seed and group normalization;
- `K_A`, `K_B`;
- bias grid and rounds;
- temperature grid;
- bootstrap count/seed;
- acceptance thresholds;
- output paths.

### Tests

- `tests/test_metrics.py`: sequential coordinate update, paired group bootstrap
  shape/alignment, deterministic seed, group resampling.
- `tests/test_phase4_search.py`: subset enumeration completeness, no test path
  in selection, group leakage check, deterministic shortlist on synthetic data,
  failure on misaligned labels.
- An audit test that reproduces existing frozen metrics from saved logits.

## 8. Artifacts

- `results/metrics/phase4_search.json` — full search summary, selected subset,
  OOF scores, confidence intervals, acceptance decision.
- `results/metrics/phase4_shortlist.json` — top subsets and selected
  temperature/weights.
- `results/oof/phase4_valid_predictions.npz` — final candidate OOF predictions
  and labels.
- `results/folds/phase4_valid_folds.csv` — fold assignment.
- `results/logits/` — unchanged source arrays.
- `docs/PHASE4_PROTOCOL.md` — human-readable protocol after implementation.

Raw review text, model weights, and Kaggle credentials are never written to
these artifacts.

## 9. Failure handling

- Missing/extra class columns, wrong row count, or label mismatch: abort before
  search.
- Model with no aligned validation/test arrays: exclude and report the excluded
  name.
- Empty or degenerate subset: impossible by construction; assert.
- Non-finite logits: abort with the model name.
- Fold construction leaks a normalized text across folds: abort.
- No candidate meets acceptance: write `accepted: false`, select all6, stop.
- Timeout during search: preserve partial Stage A ranking and a progress file;
  do not automatically continue with a changed protocol.

## 10. Out of scope

- Training new encoders (mBART-50, Qwen, HPLT, RemBERT).
- New loss functions, oversampling, or domain-aware training.
- Changing the official splits or metric.
- Claiming statistically confirmed SotA over the rounded 0.39.
- Post-test hyperparameter selection.

These may be considered only after Phase 4 produces a positive or clearly
negative result.

## 11. Risks and limitations

- **Selection bias:** Stage A uses full validation to screen 65k subsets. The
  nested Stage B/C evaluation reduces but does not eliminate this risk. The
  report must disclose it.
- **Test reuse:** the official test has been inspected in earlier phases. The
  final test score is exploratory, not independent confirmation.
- **Search cost:** 65k subsets times 17k rows is substantial; Stage A must use
  vectorized NumPy and progress logging.
- **Model pool quality:** many candidates are weak or correlated; a large search
  may find a validation-only winner. Parsimony and paired group bootstrap are
  required.
- **Missing logits:** models without complete aligned arrays cannot enter the
  pool, so the search is exhaustive only over the available pool.

## 12. Definition of done

1. `tune_bias` fixed and tested.
2. `paired_group_bootstrap` implemented and tested.
3. Phase 4 search runs from the documented command.
4. Stage A/B/C artifacts are written and reproducible.
5. The selected candidate either passes the acceptance criteria or all6 is
   retained.
6. If accepted, the official test is evaluated once after freeze.
7. `docs/RESULTS_LOG.md` and the report record the outcome with the correct
   exploratory wording.
8. No raw text, weights, or secrets are committed.
