# KazSAnDRA project: independent review handoff

This document is a self-contained technical brief for an independent reviewer
(oracle). It summarises the task, data audit, experiments, results, selection
logic, limitations, and the exact repository artifacts. The repository is
`kazsandra-research`; all paths below are relative to its root unless stated
otherwise. Author: Демьянов Степан; Telegram https://t.me/era1ash; GitHub
https://github.com/DeStepano. Raw review text, model weights, and credentials
are not committed.

## 1. TL;DR

- Task: five-class score classification on the official KazSAnDRA benchmark.
- Input: Kazakh user review; output: rating 1-5; primary metric: macro-F1 on
  the official 17,516-row test split.
- Published five-class previous art: **0.39** macro-F1 (Yeshpanov & Varol,
  LREC-COLING 2024).
- Primary conservative result: **validation-selected best-by-valid ensemble,
  test macro-F1 0.41250**; its raw score is 0.39668.
- Frozen Phase 1 additional result: **all6 softmax ensemble, test macro-F1
  0.41630** (95% bootstrap CI [0.40608, 0.42649]).
- Best exploratory Phase 2 result: **weighted ensemble, 0.42043**
  (95% CI [0.40971, 0.43105]); paired difference from all6 is
  **+0.00413** with 95% CI [-0.00334, 0.01183], i.e. not significant.
- Claim we consider defensible: **potential new state of the art** on the
  five-class KazSAnDRA benchmark, not a confirmed SotA.
- Main open question for the oracle: is this three-level hierarchy (0.41250
  primary, 0.41630 additional, 0.42043 exploratory) scientifically and
  strategically correct, and is the +25 claim adequately supported?

## 2. Course rubric and how the project maps to it

The course project has a 60-point cap: 2 for the report, 3 for the repository,
10 for Related Work, 10 for dataset/task, 10 for approach and competitive
approaches, plus up to 25 for SotA on a task with published previous art. A
separate +15 for a self-labelled dataset is not claimed: KazSAnDRA is already
annotated by its authors. The project aims at 35 base points + 25 SotA points.

We do **not** claim:
- a confirmed SotA (the published 0.39 is rounded; we do not have the original
  model predictions for a paired test);
- a new dataset or new human annotation;
- comparability with 2026 binary/three-class or accuracy-only results;
- that 0.42043 is statistically better than 0.41630.

## 3. Task and dataset

- Dataset: KazSAnDRA, Kazakh user reviews from four domains: Appstore,
  Bookstore, Mapping, Market.
- Official score-classification splits: 140,126 train / 17,516 validation /
  17,516 test.
- Full SC corpus: 175,158 examples; raw corpus: 180,064. The difference comes
  from the authors' duplicate removal.
- Licence: CC-BY-4.0. Source: `IS2AI/KazSAnDRA` on GitHub.
- Label mapping: `class_id` 0,1,2,3,4 corresponds to original ratings
  1,2,3,4,5. This mapping is frozen in `src/kazsandra/constants.py` and
  audited in `results/metrics/data_integrity.json`.
- Test distribution: rating 1 = 2,504 (14.30%), rating 2 = 490 (2.80%),
  rating 3 = 720 (4.11%), rating 4 = 1,139 (6.50%), rating 5 = 12,663
  (72.29%). The rarest class is rating 2, not class index 2.
- Domains in test: Appstore 13,257; Market 2,910; Mapping 849; Bookstore 500.
  Market is strongly skewed towards five stars (82.86% in the full SC corpus).

The task is deliberately described as **five-class score classification**, not
generic sentiment analysis. The rating is a user score, not a direct emotion
label; the original paper also discusses cases where review text and rating
disagree.

## 4. Data audit

The audit is in `docs/DATASET_CARD.md`, `docs/RESEARCH_SUMMARY.md`,
`results/metrics/data_integrity.json`, `results/metrics/dedup_audit.json`, and
`results/metrics/error_analysis.json`.

Key findings:
- Official split sizes are exactly 140,126 / 17,516 / 17,516.
- Duplicate definition used by the authors: identical text **and** identical
  rating. Therefore identical text with different ratings can remain and can
  cross split boundaries.
- 2,833 duplicate groups; 1,112 groups cross splits; 662 test rows have a
  normalized text that also appears in train/valid; 139 test rows are
  duplicates inside test; 68 groups have conflicting labels.
- Cross-split-only deduplicated test: 16,854 rows. Strict deduplication
  (cross-split plus within-test first occurrence): 16,829 rows. Both are
  robustness views, not replacements for the official benchmark.
- On cross-split-only 16,854 rows: all6 = 0.42392, base = 0.40811.
  On strict 16,829 rows: all6 = 0.42431, base = 0.40808. Baselines were
  recomputed on the same rows; the deduplicated numbers are not compared to
  0.39 as a new SotA.
- 9.4% of test texts contain digits, stars, or number words; some are explicit
  rating hints (for example "5 stars"), others are versions/prices. This is a
  documented limitation and a possible lexical shortcut.
- Tokenization: at max_len 128, truncation is 64/17,516 (0.37%) for XLM-R,
  25 (0.14%) for Kaz-RoBERTa, and 30 (0.17%) for KazBERT. At 192 it is below
  0.05% for all three. The XLM-R-192 collapse in one ablation is therefore not
  explained by truncation alone.
- Domain signal: Market is easier than Bookstore; Bookstore has only 500 test
  rows and high variance.

## 5. Benchmark protocol and selection rules

The frozen rules are in `docs/EXPERIMENT_PROTOCOL.md` and
`configs/phase2_protocol.yaml`:
- Official test is primary; deduplicated test is robustness only.
- Class bias/threshold calibration is tuned on validation only.
- Test is evaluated once after the configuration is frozen.
- Raw and calibrated scores are both reported.
- Bootstrap uses 10,000 resamples, seed 42; paired bootstrap uses the same
  resampled indices for both models; group bootstrap resamples normalized text
  groups.
- No transformer training on the MacBook; training is on Kaggle T4 GPUs.
- Raw data, weights, and Kaggle tokens are not committed.

Known protocol weakness: the composition of the Phase 1 all6 ensemble was
compared after test results had been inspected in earlier exploratory runs.
This is documented. The hierarchy is: **primary conservative = best-by-valid
0.41250**, selected on validation; **additional frozen Phase 1 = all6
0.41630**, an all-model sensitivity result; **exploratory Phase 2 = weighted
0.42043**, whose weights and bias both use validation and whose test had
already been inspected. The report should not pretend that any of these was
pre-registered before any test inspection.

## 6. Phase 1 models and frozen results

Base model: XLM-R-base (`FacebookAI/xlm-roberta-base`), five-class head,
max_len 128, batch 32, AdamW, lr 2e-5, five epochs, AMP, class weights
inverse frequency normalized to mean 1, early stopping on validation macro-F1.

| Model | Test raw macro-F1 | Test tuned macro-F1 |
|---|---:|---:|
| XLM-R-base | 0.39075 | 0.40191 |
| XLM-R seed 123 | 0.38830 | 0.39811 |
| XLM-R seed 2024 | 0.38180 | 0.39834 |
| mBERT | 0.38330 | 0.38771 |
| XLM-R without class weights | 0.35414 | 0.39716 |
| mDeBERTa-v3-base CE | 0.39922 | 0.40416 |
| all6 softmax ensemble | 0.40347 | 0.41630 |
| best-by-valid ensemble | 0.39668 | **0.41250** |

all6 members: base, seed_123, seed_2024, mBERT, no_weights, mDeBERTa CE.
Softmax probabilities are averaged with equal weights; class bias is tuned on
validation. all6 test accuracy 0.73807; weighted-F1 0.74628; per-class F1
[0.5893, 0.1516, 0.2037, 0.2621, 0.8747].

Statistical checks:
- all6 95% bootstrap CI [0.40608, 0.42649] (n=10,000).
- Group bootstrap by normalized text [0.40626, 0.42624] (n=10,000).
- Base CI [0.39192, 0.41196].
- Paired all6 minus base: +0.01438, 95% CI [0.00661, 0.02232].
- Published five-class reference is 0.39; raw all6 (0.40347) already exceeds it
  without bias calibration.

Domain macro-F1 for all6: Appstore 0.41418, Market 0.45148, Mapping 0.41869,
Bookstore 0.30188 (500 rows; high variance).

TF-IDF baselines (CPU, train-only fit): word logistic regression test 0.34594;
word linear SVM 0.34887; character linear SVM 0.36375. All are below 0.39.

## 7. Phase 2 models

| Model | Valid raw | Valid tuned | Test raw | Test tuned |
|---|---:|---:|---:|---:|
| Official XLM-R reproduction | 0.39447 | 0.41400 | 0.39461 | 0.40991 |
| Kaz-RoBERTa conversational | 0.38286 | 0.41190 | 0.37944 | 0.39782 |
| KazBERT | 0.38908 | 0.40711 | 0.37081 | 0.38507 |
| CORN, original four-threshold decode | 0.39255 | - | 0.39195 | - |

Details:
- Official XLM-R reproduction follows the paper recipe: 16 epochs, lr 1e-5,
  no class weights, 800 warmup steps, patience 3, FP32 + AMP. It is the
  strongest standalone Phase 2 model and supports the published 0.39 number.
- Kaz-RoBERTa: `kz-transformers/kaz-roberta-conversational`, five epochs,
  class weights.
- KazBERT: `Eraly-ml/KazBERT`, five epochs, class weights.
- CORN: four threshold outputs, `BCEWithLogitsLoss`, decode
  `(logit > 0).sum()`, no class weights. The original decode is 0.39195;
  converting the four thresholds to five-class probabilities and adding bias
  gives 0.40322, but that is a different decoder and is used only for ensemble
  analysis.

## 8. Phase 2 ensembles and weighted result

| Ensemble | Valid tuned | Test raw | Test tuned |
|---|---:|---:|---:|
| all6 | 0.42316 | 0.40347 | 0.41630 |
| all6 + official XLM-R | 0.42497 | 0.40907 | 0.41894 |
| all6 + Kaz-RoBERTa | 0.42647 | 0.40358 | 0.41476 |
| all6 + KazBERT | 0.42651 | 0.40307 | 0.41903 |
| all6 + CORN (converted) | 0.42401 | 0.39842 | 0.41729 |
| all6 + XLM-R + KazBERT | 0.42883 | 0.40542 | 0.41893 |
| all6 + all four Phase 2 models | 0.42949 | 0.40198 | 0.41534 |
| weighted all6 + XLM-R + KazBERT | 0.42830 | 0.40361 | **0.42043** |

The weighted ensemble uses group weights: Phase 1 six models each 0.5,
official XLM-R 1.25, KazBERT 2.0. The weights were selected on validation
from a coarse grid (three group weights over [0.5, 0.75, 1.0, 1.25, 1.5,
2.0]); the top candidates were then bias-tuned on validation. Test was not
used to choose the weights. However, the weight search and bias tuning both
use the same validation split, and the test split was already inspected in
earlier experiments, so this is exploratory rather than a clean confirmatory
result.

Weighted result details: test accuracy 0.75594; weighted-F1 0.75384; per-class
F1 [0.5947, 0.1616, 0.2153, 0.2459, 0.8845]; 95% CI [0.40971, 0.43105];
paired difference from all6 +0.00413, 95% CI [-0.00334, 0.01183].

## 9. Why the hierarchy is 0.41250 > 0.41630 > 0.42043

This is the most important selection question.

Reasons to keep best-by-valid 0.41250 as primary:
1. It is the result of the cleanest validation-selected rule: choose the
   ensemble subset on validation, then tune bias on validation. The composition
   was not chosen by looking at test results.
2. Its raw score is 0.39668, so it already exceeds the published 0.39 without
   calibration. The SotA claim does not depend on bias tuning.
3. all6 (0.41630) was compared after test inspection; it is a useful
   all-model sensitivity result but not a clean primary estimate.
4. The weighted 0.42043 result was found after test inspection and uses the
   same validation split for both weights and bias; the paired difference from
   all6 is +0.00413 with a 95% CI that includes zero. It is a best point
   estimate, not a confirmatory improvement.
5. The weighted ensemble gives a large weight to KazBERT, whose standalone
   test macro-F1 is only 0.38507. That may be genuine diversity, but it is also
   a plausible validation-overfitting pattern. The all-four Phase 2 ensemble
   has an even better validation score (0.42949) but a worse test score
   (0.41534), which is direct evidence of validation-selection risk.

The report can still present 0.41630 and 0.42043 prominently as additional and
best exploratory estimates. If the course rewards the highest reported number,
the oracle should advise whether to switch the headline; scientifically,
0.41250 is the safest primary claim.

## 10. Error analysis

`scripts/error_analysis.py` writes aggregate-only diagnostics to
`results/metrics/error_analysis.json`; no review text is stored.

- all6 errors: 4,588 / 17,516 = 26.19%; accuracy 73.81%.
- Error rate by domain: Appstore 27.47%, Market 20.48%, Mapping 21.79%,
  Bookstore 33.00%.
- Error rate by length: 0-5 words 27.73%; 21-50 words 27.80%; length alone
  does not explain errors.
- Rating hints: 9.55% error on 157 rows with explicit hints vs 26.34% without.
- Cross-split duplicate rows (662): 67.07% error vs 24.59% on the remaining
  16,854 rows; this is consistent with conflicting or context-dependent labels.
- Frequent confusion pairs: 4→3 (676), 0→4 (590), 3→4 (551), 4→0 (421),
  4→2 (387).
- all6 per-class F1: rating 1 0.5893, rating 2 0.1516, rating 3 0.2037,
  rating 4 0.2621, rating 5 0.8747. Rating 2 remains the hardest class.

## 11. Negative and diagnostic results

- XLM-R-large: collapsed to majority class 4; test macro-F1 0.1678,
  accuracy 0.7229. Diagnostic showed the encoder was updating but the model
  still collapsed; full FP32 run was not pursued.
- mDeBERTa-v3-base + focal loss + class weights: over-corrected to minority
  classes; validation accuracy 0.13, macro-F1 0.19; accuracy fell below the
  majority baseline. CE + class weights on the same backbone is normal
  (test tuned 0.40416).
- XLM-R-base max_len 192 CE: collapse in one ablation (0.1678); not used.
- RemBERT diagnostic: final macro-F1 0.133; full training would take about
  16.5 h and had no intermediate checkpoints; cancelled.
- No-class-weights XLM-R: raw test 0.35414 but tuned 0.39716; class weights
  are important for raw macro-F1, and calibration only partially recovers.
- Long-context and large-model scaling are not a priority after these results.

## 12. Related work and SotA context

Main previous art:
- Rustem Yeshpanov and Huseyin Atakan Varol. "KazSAnDRA: Kazakh Sentiment
  Analysis Dataset of Reviews and Attitudes." LREC-COLING 2024, pp. 9656-9665.
  DOI 10.63317/2xnr3f44juxi. Five-class macro-F1 0.39; polarity F1 about 0.81.

2026 follow-ups found in the search:
- IJCT 2026, DOI 10.5281/zenodo.19763566: reports 88.1% accuracy, but the
  comparison is mixed binary/three-class; the neutral class has zero F1 in the
  custom model. Not a five-class macro-F1 result.
- Prompt-engineering study, 2026, DOI 10.5281/zenodo.19516390: binary polarity
  subset of 1,000 reviews; F1 about 0.8157. Not comparable.
- Kemelbek et al., Information 2026, DOI 10.3390/info17101014: binary polarity,
  300 balanced reviews; accuracy 78.3-81.0%. Not comparable.
- Reproducibility package, 2026, DOI 10.5281/zenodo.23232477: studies
  run-to-run instability and class-level disparities; does not report a new
  five-class SotA.
- NLP4DH 2026 movie-review work: another dataset, not KazSAnDRA score
  classification.

Our claim is limited to the official five-class KazSAnDRA test split and
macro-F1. The 2026 binary/three-class numbers should be cited in Related Work
but not placed in the direct comparison table.

## 13. Repository map

- `README.md`: current results, setup, reproduction commands, layout.
- `docs/DATASET_CARD.md`: task, splits, mapping, domain stats, duplicates,
  tokenization, limitations.
- `docs/MODEL_CARD.md`: Phase 1 and Phase 2 models, selection caveat, negative
  results.
- `docs/RESEARCH_SUMMARY.md`: narrative summary of data, approach, results,
  dedup, error analysis, status.
- `docs/EXPERIMENT_LOG.md`: historical experiment journal, including dead ends
  and Kaggle runs; early SotA/+25 claims are explicitly marked superseded.
- `docs/EXPERIMENT_PROTOCOL.md`: frozen protocol for Phase 2.
- `configs/phase2_protocol.yaml`: machine-readable protocol.
- `report/main.tex`: report in the course template, with Phase 1/Phase 2 tables, confusion matrix, error analysis, references.
- `report/lit.bib`: KazSAnDRA citation and dataset repository.
- `scripts/check_data.py`: row counts, label mapping, aggregate integrity JSON.
- `scripts/audit_current.py`: reproduces base 0.40191 and all6 0.41630 from
  saved logits.
- `scripts/evaluate_final.py`: official test, dedup views, domains, bootstrap,
  group bootstrap, paired comparison.
- `scripts/evaluate_phase2.py`: Phase 2 standalone and ensemble evaluation,
  including the weighted ensemble.
- `scripts/error_analysis.py`: aggregate error rates, no raw text.
- `scripts/run_baselines.py`: TF-IDF word/char baselines.
- `scripts/download_data.py`: downloads official SC splits from GitHub and
  validates row counts.
- `scripts/reproduce_xlmr.py` and `scripts/train_*.py`: standalone Kaggle
  training scripts.
- `src/kazsandra/`: data, metrics, ensemble, baselines package.
- `tests/`: pytest suite covering constants, metrics, data, artifacts, ensemble,
  final evaluation, XLM-R config, repo hygiene (count is environment- and
  parametrization-dependent).
- `kaggle/`: kernel metadata and standalone scripts for XLM-R reproduction,
  Kaz-RoBERTa, KazBERT, CORN.
- `results/metrics/primary_candidate.json`: primary best-by-valid result with
  CI, group CI, and paired comparison to all6.
- `results/metrics/final_phase1.json`: frozen Phase 1 metrics, dedup, domains,
  bootstrap.
- `results/metrics/phase2_ensemble.json`: Phase 2 standalone, ensemble, weighted
  ensemble, bootstrap.
- `results/metrics/error_analysis.json`: aggregate error analysis.
- `results/metrics/data_integrity.json`, `audit_current.json`,
  `baselines.json`, `ensemble_final.json`: audit artifacts.
- `results/logits/`: prediction-only `.npy` arrays for all Phase 1 and Phase 2
  models; no raw text or weights.
- `data/` and model weights are git-ignored and not committed.

## 14. Reproduction commands

Environment: Python 3.10+; install editable package and dev extras.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_data.py
python scripts/check_data.py
python scripts/audit_current.py
python scripts/evaluate_final.py
python scripts/evaluate_phase2.py
python scripts/error_analysis.py
python scripts/run_baselines.py
python -m pytest
```

Training is not run on the MacBook. The Kaggle scripts are under `kaggle/`
and `scripts/`; they expect the official CSVs (or download them) and a GPU.
The reconstruction of the official XLM-R baseline and the Phase 2 models is
documented in `docs/EXPERIMENT_LOG.md` and the Kaggle metadata.

## 15. Limitations and risks that need an independent audit

1. **Selection history.** all6 composition was inspected after test results in
   earlier experiments; best-by-valid is the conservative Phase 1 candidate.
   The weighted 0.42043 result uses validation for both weights and bias and
   was found after test inspection. A nested validation or untouched final test
   would be cleaner.
2. **No exact published predictions.** The 0.39 is rounded; we compare to a
   reported number, not a paired bootstrap against the authors' outputs.
3. **Validation overfitting.** The all-four Phase 2 ensemble has the best
   validation but a lower test score; this is evidence that small validation
   differences are noisy.
4. **Threshold/class bias tuning.** Bias is tuned on validation only, but it is
   an extra degree of freedom; raw results are always reported.
5. **Duplicates and label noise.** 662 test rows have cross-split duplicate
   text; their error rate is 67.07%, consistent with conflicting labels.
   Dedup views are not a substitute for the official benchmark.
6. **Numeric/rating hints.** 9.4% of test texts contain digits/stars/number
   words; some may leak the rating. We have not fully masked and retrained.
7. **Domain shift.** Bookstore has only 500 test rows; domain-level estimates
   are noisy.
8. **Language/script.** The corpus is Kazakh with Latin and Russian mixing;
   XLM-R, Kaz-RoBERTa and KazBERT tokenizers differ; max_len 128 covers almost
   all data, but morphology remains hard.
9. **Weights not saved.** The repository contains logits, metrics and training
   scripts, but not fine-tuned weights. This is acceptable for reproducing the
   metrics from saved logits, not for direct inference without retraining.
10. **Report PDF.** The report now uses the course template source; the final
    PDF is generated in Overleaf and is not committed to the repository.

## 16. Questions for the oracle

1. Is the hierarchy primary = 0.41250, additional = 0.41630, exploratory =
   0.42043 scientifically defensible, or should a higher result be the headline
   given the course grading?
2. Does the current evidence support the +25 "SotA on a task with published
   previous art" claim, or is the selection/rounding caveat too strong?
3. Is the Phase 1 all6 history (test-informed composition) a fatal problem for
   the SotA claim, or is best-by-valid 0.41250 enough as the primary result?
4. Is the weighted ensemble search (three group weights, validation-only) an
   acceptable method, or should it be omitted because it overfits validation?
5. Are there any label-mapping, split-size, metric, or threshold-tuning errors
   in the current artifacts?
6. Does the dedup analysis (16,854 / 16,829) need a different baseline or
   group bootstrap treatment before it can be reported?
7. What is the minimum set of tables/figures the report needs to look complete:
   class distribution, Phase 1 model comparison, Phase 2 ablation, confusion
   matrix, bootstrap CIs, dedup, domain, error analysis?
8. Are the Related Work claims (2024 five-class 0.39; 2026 binary/three-class
   numbers) phrased correctly, and are the citations sufficient?
9. Should the final report be in English or Russian for this course, and what
   exact sections does the official template require?
10. Is anything missing for the 3 repository points: README, download script,
    reproducibility, tests, no committed data/weights/secrets?

## 17. Bottom line for the reviewer

The project has a reproducible benchmark, a validation-selected primary
ensemble at 0.41250, a frozen all6 sensitivity result at 0.41630, an
exploratory weighted ensemble at 0.42043, a clear comparison to the published
0.39, and a detailed audit/limitations section. The main scientific weakness is
selection history and the non-significant weighted gain; the main practical
need is the final PDF and GitHub push. The reviewer should
decide whether the hierarchy is correct and whether the +25 claim is
sufficiently supported under the course's grading rules.
