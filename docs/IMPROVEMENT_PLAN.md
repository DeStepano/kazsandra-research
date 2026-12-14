# Improvement Plan: statistically defensible gain over all6

> **Historical note.** This document records the Phase 3 search plan and its
> outcomes. The current public source of truth is `docs/RESULTS_LOG.md`; the
> experiment entries below are marked completed/rejected where applicable.

## Goal

Find a method that improves the official KazSAnDRA five-class macro-F1 over
the frozen all6 baseline (**0.41630**) and, ideally, over the official XLM-R
reproduction (**0.40861**), with a paired bootstrap interval that excludes zero.

A result that only improves validation is not accepted. The test split has
already been inspected in earlier iterations, so the final protocol is:

1. use group-stratified validation / out-of-fold predictions for all choices;
2. freeze the model, calibration, and ensemble;
3. evaluate the official test once;
4. report a paired bootstrap against all6;
5. keep a result as exploratory if its confidence interval includes zero.

## Frozen baselines

| Result | Test macro-F1 |
|---|---:|
| Primary best-by-valid | 0.41250 |
| all6 | 0.41630 |
| Weighted Phase 2 (exploratory) | 0.42043 |
| Official XLM-R reproduction | 0.40861 |
| Published five-class reference | 0.39 |

## Experiment order

### 1. Duplicate and label-conflict diagnostics — completed

Artifacts:

- `results/metrics/duplicate_diagnostics.json`
- `results/metrics/error_analysis_primary.json`
- `results/metrics/error_analysis_all6.json`

Findings:

- 662 test rows match train/validation text; all6 error rate 67.07% vs 24.59%
  on the remaining rows.
- 711 test rows belong to a group with conflicting ratings; error rate 66.67%.
- Most all6/primary errors overlap: 4,339 rows are wrong in both; only 249 rows
  are primary-only correct and 178 are all6-only correct.

These observations motivate duplicate-aware training, not another text
preprocessing variant.

### 2. Duplicate-aware soft-label XLM-R — completed; rejected

Kernel: `kazsandra-duplicate-soft`

- Group identical normalized training reviews.
- Soft target: `q_g(c) = (n_gc + alpha * p(c)) / (n_g + alpha * 5)`.
- Soft cross-entropy, inverse-class sample weights, and `1/sqrt(n_g)` duplicate
  down-weighting.
- Validation labels are never used to build train targets.

Artifacts:

- `valid/test_logits.npy`, `valid/test_labels.npy`, `metrics.json`.

### 3. Hierarchical ordinal XLM-R — completed; rejected

Kernel: `kazsandra-hierarchical`

- Shared XLM-R encoder.
- Five-class head + coarse three-class head (1–2 / 3 / 4–5) + four ordinal
  threshold heads.
- Loss: `CE5 + 0.3 * CE3 + 0.3 * BCE_ordinal`.
- Evaluation uses the five-class head; the auxiliary heads are regularizers.

This is a genuine hierarchical/ordinal experiment, not a repetition of the
independent threshold-BCE ablation.

### 4. mDeBERTa raw variants — completed; rejected as standalone

Kernels:

- `kazsandra-mdeberta-raw`
- `kazsandra-mdeberta-raw-domain`

Purpose: test whether mDeBERTa benefits from raw text or domain metadata when
the encoder is stronger than XLM-R-base. Domain-prefix XLM-R already failed;
this is a controlled encoder interaction check, not a new main method.

### 5. Domain-conditioned calibration — tested, rejected

Per-domain class-bias offsets were tuned on validation and applied to test.

- all6: global 0.41630 -> domain offsets 0.41228.
- primary: global 0.41250 -> domain offsets 0.41481.
- Paired all6 domain-minus-global: negative delta, CI includes zero.

Rejected. A regularized/OOF variant is not expected to beat the global
calibration; it will only be revisited if a model produces domain-sensitive
logits.

### 6. OOF stacking / cross-fitted calibration — tested, rejected

A 5-fold validation stacking meta-model (multinomial logistic regression over
model logits) reached only 0.386 test macro-F1. It is not a viable candidate.
No test labels were used to fit the meta-model.

### 7. RemBERT and Qwen3.5-4B — tested; negative

Only if the duplicate-aware/hierarchical experiments do not produce a gain and
GPU quota remains.

- RemBERT is the direct competitor from the original paper; the full run is
  expensive and will be attempted only with a reduced protocol.
- Qwen3.5-4B with LoRA is a high-cost candidate; it is not allowed to block the
  final report.

## Selection rules

- Do not choose a model by test score.
- Prefer a model whose validation gain is stable across seeds/folds.
- Compare every candidate with all6 on the same 17,516 test rows using a
  paired bootstrap (10,000 resamples, seed 42).
- Keep the current primary and all6 if no candidate has a positive paired
  interval excluding zero.
- Report every rejected component as an ablation; do not hide negative
  results.

## Acceptance criterion

A candidate is accepted only if:

1. validation / group-aware selection is documented;
2. the official test macro-F1 exceeds all6;
3. the paired bootstrap improvement over all6 has a 95% interval excluding 0;
4. scripts, configs, logits, and metrics are reproducible.

Otherwise the candidate is marked exploratory and the frozen result remains
all6 at 0.41630.

## Current status

| Experiment | Status |
|---|---|
| Duplicate diagnostics | complete |
| Exact-text retrieval post-processing | tested; no gain |
| Duplicate-aware soft labels | complete; rejected (test 0.2978) |
| Hierarchical ordinal | complete; rejected (test 0.3708) |
| mDeBERTa raw / raw+domain | complete; rejected as standalone |
| Domain-conditioned offsets | rejected |
| Validation stacking | rejected |
| RemBERT / Qwen | tested; negative (not selected) |

## Results of the duplicate/ordinal iteration

| Model | Valid raw | Valid tuned | Test raw | Test tuned |
|---|---:|---:|---:|---:|
| Duplicate-aware soft-label XLM-R | 0.3050 | 0.3932 | 0.2978 | 0.3858 |
| Hierarchical ordinal XLM-R | 0.3847 | 0.4168 | 0.3708 | 0.3919 |
| mDeBERTa raw | 0.3975 | 0.4165 | 0.3738 | 0.3932 |
| mDeBERTa raw+domain | 0.3893 | 0.4203 | 0.3843 | 0.3909 |

None of these models improves the frozen all6 result. The best new ensemble is
all6 + mDeBERTa raw+domain at 0.41726, which is only +0.00096 over all6 and the
paired bootstrap interval includes zero. The weighted Phase 2 ensemble remains
at 0.42043 (exploratory), and adding mDeBERTa raw+domain with weight 0.5 gives
0.42062, also not significant.

The duplicate-aware soft-label run was especially unstable: inverse-class
weights combined with soft targets and duplicate down-weighting over-corrected
the model. It is documented as a failed ablation, not a final method.

Conclusion: the duplicate/ordinal hypothesis is not supported by this
implementation. The primary result remains all6 0.41630; weighted 0.42043 is
exploratory. A further iteration would need a different mechanism (for example
a properly pretrained Kazakh/ordinal model or a substantially larger model),
not another small variant of XLM-R-base.
