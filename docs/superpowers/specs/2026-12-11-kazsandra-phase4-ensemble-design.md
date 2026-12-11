# Phase 4 — Nested Exhaustive Ensemble Search (reviewed design)

**Status:** reviewed protocol; implementation should follow this version rather than the initial draft
**Date:** 2026-12-11
**Scope:** KazSAnDRA five-class score classification; macro-F1
**Fixed reference architecture:** Phase 1 `all6` ensemble (six Phase 1 models). Its previously reported tuned test macro-F1 of 0.41630 is provisional until the known `tune_bias` implementation issue is fixed and the bias is refitted; the raw value 0.40347 is unaffected. This historical test number is context, not a selection target.

## 1. Purpose and claim boundary

Phase 4 tests whether a better combination of already-trained models can be selected using validation data alone. It does not train new encoders. Its primary question is:

> Does a predeclared ensemble-selection procedure outperform the fixed `all6` procedure on held-out groups from the official validation set?

The official test set is not used for subset selection, calibration, thresholds, temperatures, weights, candidate ranking, or stopping decisions. Because the official test has already been inspected in earlier phases, the eventual test result remains **exploratory**, even if the final evaluation is performed only once more after freezing the candidate.

The paper's 0.39 is the best directly comparable published result found for five-class KazSAnDRA score classification with macro-F1. The 2026 higher headline scores found in the literature use different formulations (e.g. binary/three-way sentiment) or different samples and are not direct competitors. Since the paper reports 0.39 rounded and its per-example predictions are unavailable, a paired significance test against that published score cannot be reconstructed. A result above 0.39 can be described as a **numerical improvement over the published reported score**, not as statistically confirmed superiority over the paper.

## 2. Existing results: context, not selection evidence

| Candidate | Test raw | Test tuned | Interpretation |
|---|---:|---:|---|
| `best-by-valid` | 0.39668 | 0.41250 | Conservative historical reference |
| `all6` | 0.40347 | **0.41630** | Frozen Phase 1 reference |
| Weighted Phase 2 ensemble | 0.40361 | 0.42043 | Exploratory; paired improvement not significant |
| `all6 + sqrt + MLM + XLM-R repro` | 0.41274 | **0.42177** | Best exploratory result so far; paired delta vs `all6` CI included zero |
| Official XLM-R reproduction | 0.39461 | 0.40991 | Reproduction reference |
| Yeshpanov & Varol (2024) | — | 0.39 | Published result, rounded |

These test values must not be used to rank Phase 4 candidates. Moreover, all tuned values that used the old `tune_bias` implementation—including the all6 0.41630 reference—must be recomputed after the sequential-update bug is fixed. The raw values are unaffected by that calibration bug. All Phase 4 decisions below are made from validation logits and validation labels only.

## 3. Non-negotiable data rules

### 3.1 Candidate-array validation

For each candidate, validation logits must have shape `(17516, 5)`, finite values, identical validation labels element-for-element, and the exact official validation row order. Class columns must correspond to class IDs 0–4 (ratings 1–5). Any mismatch aborts the run; do not silently reorder rows or classes.

**Do not load test logits during search.** The search process should receive only validation arrays. A separate final-evaluation command may load test arrays after the selected configuration has been frozen. This is stronger than loading validation and test arrays together and relying on code not to inspect the latter.

### 3.2 Groups and duplicate leakage

Construct `group_id` by factorizing the project's single, versioned normalized-text representation. All rows with the same normalized text must remain in one fold, including groups with conflicting labels. Save the normalization version/hash and group assignments.

Also compare normalized validation texts against normalized training texts and report:

- number of validation rows and groups that overlap train;
- number of validation groups with conflicting labels;
- macro-F1 and per-class F1 on the full validation set and on the validation subset whose normalized text does not occur in train.

The full validation set remains the primary benchmark-matched evaluation, while the train-nonoverlap subset is a mandatory sensitivity analysis. GroupKFold prevents the same validation text from appearing in both sides of a validation fold, but it cannot undo the fact that a frozen model may have seen an identical text in its original training set. State this limitation explicitly.

### 3.3 Candidate manifest

Use a checked-in manifest with one row per model: stable model ID, logits path, model family/block, class mapping, calibration status, and probability-conversion method. The actual number of eligible candidates is determined by successful validation-array checks, not by a hard-coded expectation.

Initial proposed pool (16 entries):

- Phase 1: `base`, `seed_123`, `seed_2024`, `mbert`, `no_weights`, `mdeberta_base_ce`;
- Phase 2: `xlmr_repro`, `kaz_roberta`, `kazbert`, `threshold_bce`;
- additional: `duplicate_soft`, `hierarchical`, `mdeberta_raw`, `mdeberta_raw_domain`, `xlmr_mlm`, `xlmr_sqrt`.

Important naming correction: do not call the threshold-BCE model `corn` unless its training objective is verified to be the CORN method. The prior experiment was described as a threshold-BCE variant, not a formal CORN implementation. Include it only if its four threshold outputs are converted into a valid five-class probability distribution by a documented, tested rule. Otherwise exclude it from probability averaging and report the exclusion.

`all6` is a named fixed reference consisting of the exact six Phase 1 models; its component IDs and equal-weight recipe must be frozen before Phase 4. `best-by-valid` is a historical reference only. Because it was selected using the full official validation set, it must **not** be included in the Phase 4 candidate pool, Stage A shortlist, or nested-CV comparison. Record its score descriptively, but do not force-include it in any fold.

With 16 eligible members, there are `2^16 - 1 = 65,535` non-empty subsets. Print actual `N`, search-space size, excluded models, and exclusion reasons before starting.

## 4. Correct evaluation design: nested group-aware CV

### 4.1 Why the original draft needs changing

The initial draft selected the top 256 subsets using labels from the entire validation set, then evaluated those already-selected subsets on folds of that same set. The held-out fold labels had therefore influenced shortlist membership. Stage B/C OOF scores and the bootstrap CI would be optimistic; they would not be an independent evaluation of the selected search procedure. Group bootstrap does not repair selection leakage.

The revised design uses an outer evaluation loop. Every outer test fold remains untouched by all subset selection, calibration, temperature fitting, block-weight fitting, and hyperparameter decisions.

### 4.2 Outer loop

Primary evaluation: repeated 5-fold group-aware, approximately class-stratified splits, with predeclared seeds `42` and `2026` (2 repeats). Use `StratifiedGroupKFold` when its behavior is suitable; because a normalized-text group can contain conflicting labels, inspect group-level class-count vectors and use a deterministic greedy group-stratification routine if necessary. Never split a group to improve class balance. Save and report per-fold support for all five classes. If runtime requires a reduced run, run seed 42 first and label the second repeat as a sensitivity run; do not change the protocol after inspecting scores.

For each repeat and outer fold:

1. Split validation groups into `outer_train` and `outer_holdout`.
2. Run all screening and tuning using `outer_train` only.
3. Fit the chosen calibration parameters on all of `outer_train` only.
4. Predict `outer_holdout` once using the selected configuration and frozen calibration.
5. Store per-row probabilities, labels, group IDs, fold ID, selected subset, and fitted parameters.

The `outer_holdout` labels must not be read by the selection code. Enforce this by separate function interfaces: selection receives only outer-train arrays; evaluation receives the selected configuration and outer-holdout arrays.

### 4.3 Inner selection inside each outer-training fold

Within each `outer_train`, create 4-fold group-aware inner splits. Use them to select the subset and limited aggregation variant.

**Stage A — exhaustive equal-weight screen**

For every non-empty subset of the eligible pool:

1. Convert each model's logits to probabilities using stable softmax.
2. Average member probabilities equally.
3. Compute raw macro-F1 on `outer_train` as a cheap *screening score only*.
4. Retain `K_A = 256`, while force-including the fixed `all6` reference. Do not include `best-by-valid`, since its full-validation selection history contaminates every outer fold.

Stage A is allowed to use all labels in `outer_train`; it is not an estimate of generalization. Its only role is to reduce the search space. This means the subsequent inner OOF scores are selection scores, not an unbiased estimate for the shortlist: Stage A has already used labels from those inner folds. That is acceptable only because the untouched outer holdout evaluates the complete selection pipeline. The primary estimate of generalization is the outer OOF result, never the Stage B/C inner score. Record this distinction in the report.

**Stage B — inner OOF comparison and calibration**

For each Stage A candidate and each inner fold:

1. Fit class-bias calibration on the inner-training groups only, using the corrected deterministic sequential coordinate-descent `tune_bias`.
2. Apply that frozen bias to the inner-held-out fold.
3. Collect inner OOF probabilities/predictions across the four folds.

Rank candidates by **pooled inner OOF macro-F1** computed after concatenating all inner-held-out rows. Also report fold-wise macro-F1. Do not use the arithmetic mean of fold macro-F1 as the primary score: macro-F1 is nonlinear, and the pooled OOF score is the primary estimate over the full inner sample.

Keep `K_B = 32`. Include all6 among the references regardless of rank.

**Stage C — restricted aggregation variants**

Evaluate only the Stage B shortlist. Keep the parameter budget deliberately small:

- equal probability averaging (default);
- one shared temperature `T` applied to each member's logits before softmax, with `T ∈ {0.7, 0.85, 1.0, 1.2, 1.5}`; choose `T` using inner OOF only;
- optional block-level weights over a small, predeclared set of disjoint model families, constrained to the probability simplex and regularized toward equal block weights;
- logit averaging as a diagnostic only, never a default winner unless separately justified.

Define the shared-temperature transformation explicitly as `p_m(T) = softmax(z_m / T)` and then average `p_m(T)` across the subset. Do not ambiguously call this a temperature on already-softmaxed probabilities. Do not fit an independent temperature per model in Phase 4.

If block weights are tested, every candidate model must belong to exactly one block in the manifest. Define the block map before running the search; do not invent or alter blocks after viewing scores. For subset `S`, average members inside each non-empty block, then combine block means with non-negative weights summing to one. Use at most four predeclared blocks and shrink weights toward uniform. If no stable block definition is available, omit this variant rather than adding an ad hoc weighting search.

Choose the Stage C configuration by pooled inner OOF macro-F1. Apply the one-standard-error rule: among configurations within one standard error of the best, prefer fewer models, then equal weights, then `T=1.0`. This ordering limits complexity and arbitrary tie-breaking.

### 4.4 Outer-fold evaluation and repeated predictions

After inner selection, fit the chosen bias on all `outer_train` data and evaluate the frozen configuration on `outer_holdout`. Do this for all outer folds and both repeats.

Keep one complete OOF prediction set per repeat; do **not** average probability vectors across repeats, because that would evaluate a cross-repeat bagged predictor that is not the final single selected ensemble. For each repeat, calculate pooled OOF macro-F1 and the paired delta against `all6`, with all6 calibration fitted on each corresponding `outer_train` fold. The primary point estimate is the mean of the two repeat-level deltas; show each repeat separately. The comparison is between two procedures: (a) fixed all6 plus fold-trained calibration and (b) the nested Phase 4 selection procedure.

Report each repeat's pooled OOF score, every outer-fold score, the selected subset frequency, model inclusion frequency, temperature/weight distributions, and train-overlap sensitivity. The nested CV estimates the performance of the **selection procedure**, not an unbiased score for one globally fixed subset; different outer folds may legitimately select different subsets.

### 4.5 What the nested result can and cannot establish

The outer folds isolate Phase 4 subset/calibration selection from their held-out labels, but they do not erase earlier uses of the same validation set. Before interpreting the result, audit for every candidate model whether its checkpoint/epoch, seed, training hyperparameters, loss, thresholds, or preprocessing were chosen using the full official validation set. The current project history includes many validation-driven experiments; if any such decision used all validation rows, outer-fold scores are conditional on those already-selected frozen checkpoints. They are useful for comparing ensemble-selection procedures on this fixed pool, but they are not a fully independent estimate of the entire model-development pipeline.

For strict confirmatory evidence, one would need either (a) retrain/reselect the candidate models inside each outer-training split, with all upstream decisions confined to that split and duplicate groups handled consistently, or (b) obtain a new independent external holdout. Phase 4 does neither, because training new models is out of scope. Therefore describe its result as an **internal nested-validation signal conditional on the frozen model pool**. Do not call it an independent confirmation or statistically proven generalization gain. The already-reused official test cannot repair this limitation.

## 5. Calibration implementation requirements

### `tune_bias`

Fix the known coordinate-update issue: when a class coordinate is selected, apply its best value immediately before optimizing the next coordinate. The implementation must be deterministic, define tie-breaking, and stop on convergence or a fixed maximum number of rounds. Document the search grid and whether biases are centered (e.g. subtract their mean) to remove the redundant common shift.

Calibration must be refitted independently inside each inner-training fold, then on the complete outer-training fold for outer evaluation. Never reuse bias values fitted on all validation rows in a CV fold.

A fitted bias is applied to logits before argmax (or equivalently to log-probabilities with a clearly documented convention). Ensure the same convention is used in all runs. Raw, uncalibrated metrics must also be retained.

## 6. Statistical analysis and acceptance

### 6.1 Primary comparison

For nested OOF predictions, compute paired group bootstrap of the macro-F1 difference:

`delta = macro_f1(y, pred_phase4) - macro_f1(y, pred_all6)`.

Resample **groups**, not individual rows, with replacement. Each sampled group contributes all of its rows; if a group is sampled more than once, its rows contribute with that multiplicity. Use the same bootstrap group draw for Phase 4 and all6, and the same group draw across both repeats. Within each bootstrap replicate, calculate the paired delta separately for each repeat and average the repeat-level deltas; use the resulting distribution for the primary percentile 95% CI. Also report repeat-specific point estimates and intervals. Use 10,000 replicates and a fixed seed. Verify that the implementation preserves paired alignment and handles repeated sampled groups correctly.

Report the percentile 95% CI and bootstrap distribution. Also report ordinary row bootstrap as a diagnostic only. Because the bootstrap operates on fixed nested-OOF predictions, its CI is conditional on those fitted predictions and does not fully include model-selection/training variability; repeated outer CV provides a separate view of split/selection stability. Do not describe this CI as capturing every source of uncertainty.

### 6.2 Required diagnostics

- pooled nested-OOF macro-F1 and raw (uncalibrated) macro-F1;
- per-repeat and per-fold macro-F1;
- per-class precision, recall, F1, and support;
- pooled confusion matrix;
- paired group-bootstrap CI for the difference against all6;
- row-bootstrap CI as a secondary diagnostic;
- group-level error overlap: examples fixed by Phase 4 and errors introduced relative to all6;
- subset/model selection frequency across outer folds;
- full-validation versus train-nonoverlap sensitivity;
- calibration parameters and chosen temperature/block weights per fold.

The rare classes (especially rating 2) have small support. Show their support and confidence intervals; do not infer class-specific improvements from point estimates alone.

### 6.3 Validation acceptance rule

Call Phase 4 a positive internal nested-validation result, conditional on the frozen pool, only if all of the following hold:

1. The nested-OOF pooled macro-F1 difference versus fold-calibrated all6 is positive.
2. The paired group-bootstrap 95% CI for that difference excludes zero on the positive side.
3. Improvement direction is reasonably stable across outer folds and both repeats; report the exact counts rather than treating folds as independent significance tests.
4. No material collapse in class-2 or class-3 F1; set a maximum tolerated absolute drop in the config before running (suggested guard: no more than 0.01 absolute for either class), and report the actual per-class deltas and supports. This is a predeclared safety guard, not a significance test.
5. The result is not solely explained by train-overlapping validation groups; the train-nonoverlap sensitivity analysis must be shown and discussed.

The fold-count and class-F1 checks are robustness guards, not substitutes for the paired interval. Do not treat the five (or ten) fold scores as independent observations for a conventional t-test.

**The official test score is not an acceptance criterion.** After validation selection is complete, freeze one final configuration, evaluate the test once more for descriptive comparison, and report the result as exploratory because the test has already been reused in earlier phases. Do not change the model, bias, threshold, or wording based on the test result. If validation passes but test does not improve, report that discrepancy transparently; do not search again on test.

If validation criteria fail, retain all6 and stop Phase 4. Do not use test to rescue a failed candidate.

## 7. Final configuration selection for the test run

After nested CV has evaluated the **selection procedure**, run that same inner-selection pipeline once on the full official validation set:

1. Stage A screens all eligible subsets on the full validation set.
2. Stage B/C select a configuration using group-aware inner OOF predictions only.
3. Fit final calibration on the full validation set using the selected configuration.
4. Freeze model IDs, aggregation rule, temperature/weights, bias vector, normalization version, and code commit.
5. Only then load test logits for the selected models, validate shapes/order/class mapping, and compute raw and calibrated test metrics once.

This final full-validation selection does not turn the selected subset's nested-CV score into a fixed-candidate unbiased estimate; nested CV evaluates the selection procedure. Record both facts correctly.

## 8. Runtime and implementation safeguards

Exhaustive enumeration is `65,535` subsets for 16 eligible models. Implement Stage A in bounded chunks with vectorized NumPy or a compiled loop (e.g. Numba); do not materialize a giant `(subsets, rows, classes)` tensor. Precompute per-model probabilities once per fold and use deterministic subset enumeration. Validate the implementation against a slow reference on a small synthetic pool (e.g. 4–6 models).

The nested design is materially more expensive than the original draft. Print progress by outer repeat/fold, Stage A subset count, Stage B candidate count, and Stage C configuration. Estimate runtime and memory from a dry run before the full run. A timeout may preserve partial artifacts, but a partial run is not a result and must not silently change K_A/K_B, folds, or parameter grids.

Use deterministic seeds and record package versions, commit hash, config hash, candidate manifest hash, and the exact row IDs/fold assignments. Store probabilities and predictions as float32/int16 where safe; do not store raw review text.

## 9. Proposed code structure

### `src/kazsandra/metrics.py`

- fix and test `tune_bias` sequential coordinate descent;
- add `paired_group_bootstrap(y_true, pred_a, pred_b, groups, n=10000, seed=42)`;
- preserve existing metric functions unless tests reveal a bug;
- add pooled OOF metric and repeated-prediction aggregation helpers if needed.

### `src/kazsandra/ensemble.py`

- retain stable `softmax`, probability averaging, weighted probability averaging, and logit conversion;
- add deterministic non-empty subset enumeration;
- add explicitly defined shared-temperature probability averaging;
- validate probability rows (finite, non-negative, sum approximately one);
- isolate threshold-BCE-to-class-probability conversion and test monotonicity/normalization.

### `scripts/phase4_search.py`

Suggested CLI:

```bash
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode nested-cv
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode final-valid-selection
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode final-test-eval
```

`final-test-eval` must require a frozen-selection artifact/hash created by `final-valid-selection`; it must not be callable as part of nested selection. Keep test paths out of the nested-CV config if practical.

### `configs/phase4_search.yaml`

Include candidate manifest, validation logits directory, normalization version, outer and inner fold counts/seeds, `K_A`, `K_B`, bias grid/rounds, temperature grid, block map/regularization (or disabled), bootstrap count/seed, and output paths. Put test paths in a separate final-evaluation config.

### Tests

- sequential coordinate update and deterministic tie-breaking for `tune_bias`;
- paired group-bootstrap alignment, repeated-group multiplicity, deterministic seed, and cluster resampling;
- subset enumeration completeness and deterministic order;
- exhaustive-screen result agrees with a slow reference on a small synthetic example;
- no normalized-text group crosses train/holdout folds;
- selection function cannot receive or read outer-holdout labels;
- failure on misaligned labels, row order, class IDs, NaN/Inf, or invalid probabilities;
- test logits are not loaded in `nested-cv` or `final-valid-selection` modes;
- audit test reproduces known historical raw metrics from saved validation logits (do not assert tuned values until the `tune_bias` bug is fixed and recalculated).

## 10. Artifacts

- `results/metrics/phase4_nested_cv.json` — pooled OOF scores, fold/repeat scores, CI, acceptance decision, selected-subset frequencies;
- `results/metrics/phase4_shortlists.json` — per-outer-fold Stage A/B/C choices;
- `results/oof/phase4_valid_oof.npz` — row IDs, labels, groups, repeated OOF probabilities for Phase 4 and all6;
- `results/folds/phase4_outer_folds.csv` and inner-fold metadata;
- `results/metrics/phase4_train_overlap_sensitivity.json`;
- `results/selection/phase4_frozen_selection.json` — final full-validation selection, calibration, hashes, commit;
- `results/metrics/phase4_final_test_exploratory.json` — final descriptive test metrics only;
- `results/logs/phase4_run.log` — progress and exclusions.

No raw review text, model weights, or credentials are written to these artifacts.

## 11. Failure handling

- Missing/extra class columns, row-order mismatch, label mismatch, or non-finite logits: abort before search.
- Model lacking complete aligned validation logits: exclude and report; no test availability check is needed until final evaluation.
- Invalid threshold probability conversion: exclude threshold-BCE model from probability averaging and report why.
- Fold construction leaks a normalized-text group: abort.
- No candidate passes validation acceptance: `accepted: false`; keep all6.
- Timeout: preserve progress/partial screening artifacts, mark run incomplete, and do not claim a result or alter the protocol mid-run.
- Test evaluation error after freeze: fix only an implementation issue that does not change selection; rerun the frozen evaluation and retain an audit trail. No model-selection changes are allowed.

## 12. Out of scope for Phase 4

- New training (mBART-50, Qwen, HPLT, RemBERT, etc.);
- new losses, oversampling, or domain-aware training;
- model-specific temperatures or free per-model weights;
- changing the official splits or metric;
- post-test model/hyperparameter selection;
- a claim of statistically confirmed SotA over the rounded published 0.39.

These are separate experiments, only after Phase 4 has a clear positive or negative outcome. In particular, mBART-50 is a well-motivated later candidate because it appears in the original five-class comparison (reported macro-F1 0.38) but is absent from the current trained pool. Keep its training outside Phase 4 so that the exhaustive ensemble search has a fixed candidate pool.

## 13. Definition of done

1. Candidate manifest and normalized-text grouping are versioned and audited.
2. `tune_bias` bug is fixed and tested; all tuned historical validation metrics are recalculated where needed, especially the all6 reference. Keep the old tuned 0.41630 labelled provisional until this recalculation is complete.
3. Nested outer/inner group-CV runs without leakage and is reproducible.
4. Stage A/B/C artifacts are written for every outer fold/repeat.
5. Paired group bootstrap and train-overlap sensitivity analysis are reported.
6. Acceptance decision is made using validation only and described as conditional on the frozen candidate pool (not as confirmatory evidence for the full training pipeline).
7. If accepted, a full-validation frozen-selection artifact is created before test logits are loaded.
8. Official test metrics are reported as exploratory only, with no post-test changes.
9. Results log states whether the nested **selection procedure** improved over all6; it does not mislabel this as an unbiased estimate for one fixed subset.

## 14. References supporting the literature claim

1. Rustem Yeshpanov and Huseyin Atakan Varol (2024). **“KazSAnDRA: Kazakh Sentiment Analysis Dataset of Reviews and Attitudes.”** *Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024)*, pp. 9657–9667. The paper's Table 10 reports imbalanced five-class Score Classification test macro-F1 values rounded to two decimals: mBERT 0.37, XLM-R 0.39, RemBERT 0.39, and mBART-50 0.38. The ACL Anthology page and paper are available at https://aclanthology.org/2024.lrec-main.844/ .
2. Alyara Abilbashar and Almas Kenes (2026). **“Evaluating Transformer-Based Models for Sentiment Analysis in the Low-Resource Kazakh Language.”** *International Journal of Computer Techniques*, 13(2), March–April 2026. The article advertises 88.1% accuracy, but its results report polarity categories (negative/neutral/positive), not the five ordered rating classes evaluated here. Accuracy for this three-class polarity task is not directly comparable with five-class score-classification macro-F1. Article page: https://ijctjournal.org/transformer-based-resource-kazakh-language/ .
3. Maira Kemelbek, Zhanat Nurbekova, and Ainur Sagimbayeva (2026). **“Evaluating Large Language Models for Kazakh-Language Educational Assistants: Sentiment Classification and Question Answering with and Without Context.”** *Information*, 17(10), 1014. The KazSAnDRA component is zero-shot polarity classification on a balanced sample of 300 reviews from the polarity subset, grouped into positive and negative labels. It is not the five-class star-rating task. DOI: https://doi.org/10.3390/info17101014 .

**Literature wording to use:** “Among the directly comparable published results we located as of 11 December 2026, the reference score is 0.39 macro-F1 (XLM-R and RemBERT, rounded to two decimals) on KazSAnDRA five-class Score Classification. Our results numerically exceed the reported value, but the original per-example predictions and unrounded score are unavailable, so statistical superiority over that paper cannot be established by a paired test.” This is a bounded literature-search claim, not a claim that no other result exists anywhere.
