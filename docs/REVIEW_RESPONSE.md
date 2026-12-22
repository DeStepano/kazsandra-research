# Review Response and Project State

Last updated: 2026-12-19

This document is the consolidated response to the senior review and the
teacher's three follow-up requests. It is intentionally public: it records what
was fixed, what remains open, and where each claim can be verified. It does not
claim a confirmed state of the art.

## 1. Current result hierarchy

| Role | Result | Test macro-F1 |
|---|---|---:|
| Primary conservative | `best-by-valid` ensemble (validation-selected) | **0.41250** |
| Frozen Phase 1 | `all6` softmax ensemble | **0.41630** |
| Best exploratory Phase 2 | `all6 + sqrt + MLM + local XLM-R reproduction` | **0.42177** |
| Phase 4 nested-selected ensemble, exploratory test | five-model subset | **0.42336** raw / 0.41770 calibrated |
| Published five-class reference | Yeshpanov & Varol, LREC-COLING 2024 | **0.39** (rounded) |

The published 0.39 is rounded and the authors' per-example predictions are not
available. The official test has also been reused during development. The
correct claim is therefore **potential new state of the art / numerically above
0.39**, not a statistically confirmed SotA. The nested Phase 4 procedure is a
statistically defensible internal improvement over `all6` on validation
(+0.00808, 95% CI [0.00125, 0.01493]), but it is conditional on the frozen
16-model pool.

## 2. Teacher's three requests

| Request | Status | Evidence |
|---|---|---|
| Compare the main ensemble with XLM-R under the same calibration procedure | **Done** | `results/metrics/primary_vs_xlmr.json`; report `tab:primary-vs-xlmr`; Section 2.1 below |
| Explain what was selected before versus after test inspection; fix the weight description (0.5 is applied to each of six Phase 1 models) | **Done** | `report/main.tex` selection chronology; `docs/MODEL_CARD.md`; formula below |
| Add per-rating error analysis for the primary ensemble and reproducible training scripts/configs | **Done** | `results/metrics/error_analysis_primary.json`; `scripts/train_phase1.py`; `configs/phase1/`; `scripts/evaluate_phase1_checkpoints.py` |

### 2.1 Primary ensemble versus XLM-R

All class biases in the reported main ensembles are selected on validation only; the 9 December auxiliary experiment that fitted bias on test is withdrawn (Section 2.2).

| Model | Raw | Calibrated |
|---|---:|---:|
| Primary `best-by-valid` | 0.39668 | **0.41250** |
| XLM-R-base, Phase 1 | 0.39075 | 0.40348 |
| XLM-R-base, no class weights | 0.35414 | 0.40999 |
| Local official-recipe XLM-R | 0.39461 | 0.40861 |

On raw predictions, primary minus unweighted XLM-R is +0.04255 (95% CI
[0.03252, 0.05281]). The raw and calibrated comparisons use identical rows
and group resamples. They are saved as `paired_raw` and `paired` in
`results/metrics/primary_vs_xlmr.json`. The comparison is retrospective.

Calibrated results use 10,000 paired group-bootstrap resamples with seed 42.

- primary minus Phase 1 XLM-R: **+0.00903**, 95% CI [0.00106, 0.01703];
- primary minus XLM-R without class weights: **+0.00251**, 95% CI
  [-0.00606, 0.01115], which includes zero;
- primary minus local official-recipe XLM-R reproduction: **+0.00390**, 95% CI
  [-0.00642, 0.01439], which includes zero.

The third comparison uses the local XLM-R reproduction as a baseline.
Its training recipe allows up to 16 epochs with lr 1e-5 and no class weights. The ensemble is not statistically proven to
beat the reproduced XLM-R.

### 2.2 Selection chronology

- The historical scripts loaded all splits and printed label counts before training.
- On 30 November, the initial weighted XLM-R-base checkpoint was selected on validation before the first test score. No ensemble had been fixed. The first recorded raw score was 0.39075. Validation bias tuning followed that evaluation.
- 1 December: XLM-R seeds, mBERT, XLM-R without class weights, mDeBERTa; test
  was recorded.
- `all6` composition was then compared after test results had been inspected.
- `best-by-valid` was formed by validation macro-F1, but the test had already
  been inspected in earlier experiments.
- On 9 December, an auxiliary ensemble-weight experiment fitted class biases
  to test labels after selecting mixture weights on validation. We withdraw
  its tuned scores and intervals from that experiment. The primary, all6,
  Phase 2 and Phase 4 evaluations use separate code paths; refitting their
  biases on validation reproduced their saved test predictions exactly
  (17,516 rows each). The corrected auxiliary values are 0.41630/0.41859 for
  uniform probability/logit and 0.41362/0.41186 for optimized probability/logit.
- Phase 2/4 selections used validation or group-aware OOF; the final Phase 4
  test evaluation was performed once after freezing and remains exploratory.

### 2.3 Weight formula

The exploratory weighted Phase 2 ensemble is

$$
P_{\mathrm{wens}} =
\frac{0.5\sum_{i=1}^{6}P_i + 1.25P_{\mathrm{XLM\text{-}R}} + 2P_{\mathrm{KazBERT}}}{6.25}.
$$

Each of the six Phase 1 models receives a weight of 0.5; after normalization,
each contributes 8%. The local official-recipe XLM-R contributes 20% and KazBERT 32%. The
weights and bias were selected on validation. This result is exploratory
because the test had already been inspected.

### 2.4 Primary per-rating error analysis

The primary ensemble makes 4,517 errors on 17,516 test rows (25.79% error,
74.21% accuracy). Per-class F1: 1★ 0.5805, 2★ 0.1635, 3★ 0.1878, 4★ 0.2520,
5★ 0.8786.

| Rating | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 1 | 2,504 | 0.6636 | 0.5160 | 0.5805 |
| 2 | 490 | 0.1218 | 0.2490 | 0.1635 |
| 3 | 720 | 0.1895 | 0.1861 | 0.1878 |
| 4 | 1,139 | 0.2566 | 0.2476 | 0.2520 |
| 5 | 12,663 | 0.8752 | 0.8820 | 0.8786 |

Domain macro-F1/error rate: Appstore 0.4108/27.16%, Market 0.4222/20.07%,
Mapping 0.4237/21.20%, Bookstore 0.3239/30.40% (500 rows). Explicit rating
hints occur in 157 rows with 10.19% error versus 25.93% on the remaining rows.
The 662 cross-split duplicate rows have a 66.77% error rate versus 24.18% on
the other 16,854 rows. The full confusion matrix is in the report and in
`results/metrics/error_analysis_primary.json`.

### 2.5 Latest supervisor feedback

| Request | Status | Evidence |
|---|---|---|
| Use the original course template; another template loses a point | **Done** | `report/main.tex` now uses the course preamble and section order; PDF compiled with pdfLaTeX and BibTeX |
| Add examples of the data | **Done** | Five short examples, one per rating, in the Dataset section and `tab:data-examples` |
| Give more details in 5.3 Baselines | **Done** | Vectorizer/classifier settings, train-only fitting, and the configuration table in the Baselines subsection |
| Add statistical-significance analysis | **Done** | Results subsection `Statistical significance`, paired group-bootstrap intervals, and `results/metrics/test_mode_comparisons.json` |

## 3. Senior technical review items

| Item | Status | Evidence |
|---|---|---|
| `tune_bias` must be sequential coordinate descent | **Fixed** | `src/kazsandra/metrics.py`; regression test in `tests/test_metrics.py`; base recalibrated to 0.40348 |
| Add paired group bootstrap and repeated paired group bootstrap | **Done** | `src/kazsandra/metrics.py`; tests; Phase 4 uses repeated paired group bootstrap |
| Correct duplicate wording and counter semantics | **Done** | `docs/DATASET_CARD.md`, `docs/RESULTS_LOG.md`, `report/main.tex` |
| Correct bibliography pages and DOI | **Done** | `report/lit.bib`: pages 9657--9667; arXiv DOI 10.48550/arXiv.2403.19335 |
| Remove the unconfirmed secondary F1 figure | **Done** | `docs/RESEARCH_SUMMARY.md`, `docs/EXPERIMENT_PROTOCOL.md` |
| Synchronize public repo and latest results | **Done** | branch `phase-1-audit` is published and synchronized with origin; the report PDF is committed on that branch |
| Compile and attach the final PDF | **Done** | `report/KazSAnDRA_report.pdf` is compiled from the published TeX with pdfLaTeX/BibTeX and committed |

Duplicate audit counts used consistently: 2,833 non-unique normalized-text
groups in the full corpus, and all 2,833 are label-conflict groups (they contain
at least two distinct labels). Within the test split there are 68 duplicate
groups, all 68 conflict, and they cover 139 rows. In addition, 1,112 groups
cross train/valid/test, 662 test rows have a normalized-text match in
train/valid, and 711 test rows belong to conflict-affected groups. The authors'
duplicate definition (same text and same rating) is narrower than this audit
normalization.

## 4. Phase 4 and claim boundary

Phase 4 searches only over a fixed pool of 16 already-trained models. It does
not train new encoders. The nested group-aware CV procedure achieved mean
macro-F1 0.42701 versus 0.41893 for fold-calibrated `all6`; repeated paired
group-bootstrap delta +0.00808, 95% CI [0.00125, 0.01493]; 8/10 outer folds
positive; train-nonoverlap delta +0.00837. Acceptance passed.

The frozen subset is `xlmr_repro, kazbert, hierarchical, mdeberta_raw_domain,
xlmr_sqrt` with bias `[-0.4, 0.0, 0.1, -0.1, 0.0]` and equal probability
averaging. Its one-shot test result is exploratory: raw macro-F1 0.42336,
calibrated 0.41770; calibration hurt on test.

| Comparison | Delta macro-F1 | Paired group 95% CI |
|---|---:|---:|
| Phase 4 raw vs all6 raw | **+0.01989** | [0.01068, 0.02945] |
| Phase 2 raw vs all6 raw | **+0.00927** | [0.00184, 0.01694] |
| Phase 4 raw vs local XLM-R reproduction raw | **+0.02876** | [0.01817, 0.03954] |
| Phase 4 calibrated vs all6 calibrated | +0.00140 | [-0.00721, 0.01014] |
| Phase 2 (0.42177) vs primary, both calibrated (retrospective) | +0.00926 | [0.00210, 0.01650] |
| Nested procedure vs fold-calibrated all6 (validation) | **+0.00808** | [0.00125, 0.01493] |

All three raw intervals exclude zero. The calibrated Phase 4 interval against
all6 includes zero. All official-test comparisons remain exploratory because
the split was reused. See results/metrics/test_mode_comparisons.json for test
comparisons and results/metrics/phase4_nested_cv.json for nested validation.

## 5. Author reproduction (auxiliary line)

The separate author-recipe reproduction package is outside this repository.
The following pilot runs are excluded from the main results.

- mBERT: strict 11-epoch run was split across Kaggle sessions. Checkpoints
  10950 and 19000 exist; the latest resume kernel is waiting for GPU. No final
  test predictions yet.
- mBART-50: the strict padded recipe is not feasible on T4. A T4-128 adaptation
  stopped at checkpoint-1000; it is explicitly not an exact reproduction and
  has no final test result.
- No author model is included in the main ensemble claim.

## 6. Verification commands

```bash
python -m pytest -q
python scripts/check_data.py
python scripts/audit_current.py
python scripts/evaluate_final.py
python scripts/compare_primary_xlmr.py
python scripts/compare_published_rembert.py
python scripts/evaluate_phase2.py
python scripts/evaluate_new_ensemble.py
python scripts/error_analysis.py
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode nested-cv
```

The report is compiled from the published `report/main.tex` with the
course-template preamble and `report/lit.bib`, using pdfLaTeX and BibTeX. The
historical Phase 1 scripts are in `scripts/historical/`; they use constant-rate
AdamW and fixed epochs, while `scripts/train_phase1.py` adds linear decay,
early stopping patience 3, and separate test evaluation. Run `bash scripts/reproduce_phase1.sh --historical-schedule` for constant learning rate and fixed epochs. The new checkpoints
can be evaluated and ensembled with `scripts/evaluate_phase1_checkpoints.py`
and `scripts/evaluate_new_phase1_ensemble.py`.

## 7. Response to the final teacher feedback

The revised Related Work section (pp. 2–7) connects the KazSAnDRA studies to work on ordinal prediction, class imbalance and adaptive test reuse. The bibliography contains 30 entries including the dataset repository.

- **Section 2.1, Table 1 (p. 3).** The original study reports all four encoders under the original distribution, random oversampling and random undersampling. The revision compares the twelve scores and discusses XLM-R's precision and recall trade-off.
- **Sections 2.2–2.4 (pp. 4–5).** The review distinguishes five-star text classification, rating forecasts from user history and binary review augmentation. It compares published findings and explains why the metrics and inputs prevent a direct ranking across datasets.
- **Section 6.1, Table 13 (p. 16).** The new descriptive analysis reports MAE and macro-MAE for published RemBERT and the raw and calibrated primary ensemble. Run `python scripts/compare_published_rembert.py` to reproduce it from the published matrix and saved counts.

The revision keeps all models, predictions and selection decisions fixed. The official test had already been inspected. The additional metrics do not restore independence or change the original macro-F1 claims.

## 8. Artifacts

- `results/metrics/published_rembert.json` — Table 13 reconstruction, per-rating differences, and dependence-sensitivity bounds.
- `results/metrics/primary_candidate.json` — primary result and intervals.
- `results/metrics/primary_vs_xlmr.json` — primary/XLM-R comparison.
- `results/metrics/final_phase1.json` — Phase 1 official/dedup/domain results.
- `results/metrics/phase2_ensemble.json` — Phase 2 ensembles and bootstrap.
- `results/metrics/phase4_nested_cv.json` — Phase 4 nested result.
- `results/metrics/phase4_final_test_exploratory.json` — Phase 4 test result.
- `results/metrics/error_analysis_primary.json` — primary error analysis.
- `docs/PHASE4_PROTOCOL.md` — Phase 4 protocol and commands.
- `docs/RESULTS_LOG.md` — consolidated public experiment log.
