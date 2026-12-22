# Plan to Maximize the Project Grade

Last updated: 2026-12-17

## 1. Current baseline

| Result | Test macro-F1 | Role |
|---|---:|---|
| `best-by-valid` | **0.41250** | Primary conservative, validation-selected |
| `all6` | **0.41630** | Frozen Phase 1 sensitivity result |
| Phase 2 exploratory | **0.42177** | Best exploratory point estimate |
| Phase 4 nested selection | **0.42701** validation | Procedure-level improvement over `all6` |
| Phase 4 one-shot test | **0.42336** raw / 0.41770 calibrated | Exploratory; test was reused |
| Phase 4 raw vs all6 raw | **+0.01989** (CI [0.01068, 0.02945]) | Strongest test point estimate, exploratory |
| Phase 2 raw vs all6 raw | **+0.00927** (CI [0.00184, 0.01694]) | Second raw test comparison |
| Phase 4 raw vs local XLM-R reproduction raw | **+0.02876** (CI [0.01817, 0.03954]) | Strongest comparison with a reproduced baseline |
| Phase 4 calibrated vs all6 calibrated | +0.00140 (CI [-0.00721, 0.01014]) | Calibration does not preserve the gain |
| Published reference | **0.39** | Rounded; no per-example predictions |

The project can claim a potential/numerical improvement over 0.39, but not a
statistically confirmed SotA over the paper. The test split has been inspected
during development, and the Phase 4 nested result is conditional on a frozen
pool of checkpoints that were already selected using validation.

## 2. Base 35 points

### Report (2/2)

- Use the original course preamble and the section order from the template;
  keep the `Team` subsection.
- Use the current `report/main.tex`; the stale generated figure has been
  removed, score comparisons are in tables, data examples are included, and
  the Baselines subsection documents the TF-IDF/classifier settings.
- Compile with pdfLaTeX + BibTeX in Overleaf and attach the resulting PDF.
- Include the statistical-significance subsection and paired group-bootstrap
  table.
- Check: no undefined citations/references, correct author block, current
  numbers, no stale 0.4019 value, and `lit.bib` pages 9657--9667.

### Repository (3/3)

- README install command is `pip install -e ".[train,dev]"`; the `train` extra
  supplies torch/transformers.
- Run the audit commands from a clean clone; keep data and weights out of git.
- Keep the public branch synchronized; the latest changes are committed on
  `phase-1-audit`.
- Current full test suite passes; with `.[train,dev]`, the PyTorch test runs as well.

### Related Work (10/10)

- State all four original baselines: mBERT 0.37, XLM-R 0.39, RemBERT 0.39,
  mBART-50 0.38 on imbalanced five-class training.
- Note that the original paper also compares random oversampling and
  undersampling; the reported baseline table is the imbalanced-training
  setting.
- Include the published-matrix-derived RemBERT estimate 0.39021.
- Distinguish the 2026 works: Abilbashar and Kenes use three sentiment classes
  and a custom model with a binary confusion matrix; Kemelbek et al. use
  zero-shot binary polarity on 300 reviews.
- Do not use the unconfirmed secondary F1 value removed from earlier drafts.
- The report now expands Related Work beyond KazSAnDRA-specific papers into rating-scale/ordinal methods, class-imbalance and long-tail learning, calibration, ensembles, label noise, and test-reuse methodology (26 bibliography entries).

### Dataset and task (10/10)

- Keep the official SC/IB splits, original ratings 1--5, macro-F1, class
  mapping, domain counts, duplicate audit, and tokenization statistics.
- Keep deduplicated results as robustness checks, not as the official test.

### Approach and competitors (10/10)

- Describe Phase 4 exactly as implemented: 5 outer folds, 2 repeats, 256
  Stage A subsets, 5 inner folds, all 256 scored, top 32 retained, no
  one-standard-error rule.
- Keep the corrected `tune_bias` and the paired group bootstrap.
- Keep the raw/calibrated comparison table: Phase 4 raw +0.01989, Phase 2 raw
  +0.00927, calibrated Phase 4 +0.00140; test comparisons are exploratory.
- Keep the individual-model table; the strongest calibrated standalone Phase 1 model
  is XLM-R without class weights at 0.40999.
- Report raw and calibrated values and per-rating errors; keep negative results.

## 3. Optional +25 path

The bonus is defensible only if the comparison is stronger than re-reading the
same official test. The plan is:

1. Freeze one final ensemble and one calibration mode before evaluation.
2. Reproduce XLM-R and RemBERT from public pretrained checkpoints using the
   published five-class recipe; save predictions with `custom_id`.
3. Evaluate the frozen system and both reproduced baselines on the same official
   test rows; report paired group-bootstrap intervals.
4. If an independent confirmation is required, obtain a new closed set of real
   Kazakh reviews with ratings 1--5, keep its labels hidden until the model is
   frozen, check overlap with KazSAnDRA, and evaluate all systems once.
5. Treat a result as accepted only if it is above 0.39, above both reproduced
   baselines under the same procedure, and the paired interval excludes zero.

Without a new closed sample, the official test result remains exploratory. The
teacher should be asked whether the course rubric accepts a point estimate on
the official split with this reuse caveat.

## 4. Current open items

- Final PDF is committed at `report/KazSAnDRA_report.pdf`; recompile the source after any content edits.
- The author-reproduction line is auxiliary: mBERT is checkpoint-resumable,
  mBART-50 T4-128 is stopped at checkpoint-1000, and neither is part of the
  main claim.
- Do not run more model variants without a predeclared validation hypothesis;
  all current non-significant extensions are documented as exploratory or
  negative.
