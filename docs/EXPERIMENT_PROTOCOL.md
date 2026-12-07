# Phase 2 Experiment Protocol

This document records the actual historical Phase 1 selection/test-use history and defines a stricter protocol for any future experiments. It does not retroactively turn the Phase 1 test split into an untouched holdout.

## Frozen benchmark

- Dataset: KazSAnDRA score classification, CC-BY-4.0.
- Official splits: 140,126 train / 17,516 valid / 17,516 test.
- Classes: `class_id` 0-4 mapped to original ratings 1-5.
- Primary metric: five-class macro-F1 on the official 17,516-row test split.
- Published five-class reference: 0.39 macro-F1 (Yeshpanov & Varol,
  LREC-COLING 2024).
- 2026 binary/three-class results (88.1% accuracy, 0.8157 F1) are Related
  Work, not direct competitors.
- Raw text, data, weights, and Kaggle tokens are never committed.

## Data contract

- Model input: the authors' `text_cleaned`, falling back to `text` only when
  cleaned text is missing.
- Audit normalization: lowercase, replace non-word characters with spaces,
  collapse whitespace; no stemming or lemmatization. This normalization is for
  duplicate/group audits, not model input.
- Author duplicate definition: same text and same rating.
- Dedup views: cross-split-only (16,854 test rows) and strict cross-split +
  within-test first occurrence (16,829 test rows). Both are robustness views.
- The official test is always primary; a dedup result is never compared with
  0.39 without a baseline on the same subset.
- Tokenization guard: `max_len=128` covers 99.63% XLM-R, 99.86% Kaz-RoBERTa,
  and 99.83% KazBERT test texts; `docs/tokenization_stats.json` is the source
  of truth. Use 192 only as a controlled ablation, not by default.

## Shared training defaults

- Seed: 42.
- `max_len`: 128.
- Batch size: 32 (16 only for models that do not fit).
- Eval batch size: 64.
- Epochs: 5 with early stopping; best epoch selected by validation macro-F1.
- Optimizer: AdamW, lr 2e-5, weight decay 0.01, gradient clip 1.0.
- AMP: on; model weights stay FP32. Do not load checkpoints in FP16.
- Loss: CrossEntropyLoss with inverse-frequency class weights, normalized to
  mean 1, unless the experiment explicitly studies another weighting.
- No focal loss with class weights without a controlled diagnostic: the Phase 1
  combination over-corrected mDeBERTa into minority classes.
- No transformer training on the MacBook; Kaggle T4 only.

## Phase 2 experiment order

| ID | Experiment | Model / method | Priority |
|---|---|---|---:|
| P2-KAZROBERTA | Kazakh-specific encoder | `kz-transformers/kaz-roberta-conversational` | 1 |
| P2-ORDINAL-BCE | Ordinal diagnostic | XLM-R-base with four independent cumulative-threshold BCE outputs (not formal CORN) | 2 |
| P2-KAZBERT | Alternative Kazakh tokenizer | `Eraly-ml/KazBERT` | 3 |
| P2-WEIGHTS | Class weighting | sqrt / effective-number weights on XLM-R-base | 4 |
| P2-ENSEMBLE | Weighted ensemble | validation-selected weights / temperature | 5 |
| P2-LOGIT-ADJUST | Logit adjustment | XLM-R-base + prior correction | 6 |
| P2-TFIDF | Classical baseline | word/char TF-IDF + linear SVM/logreg | 7 |

Do not add new large multilingual models in Phase 2 without a diagnostic:
XLM-R-large already showed that scale is not a guarantee.

## Selection rule

- Bias/threshold calibration: validation only.
- Historical Phase 1: the experiment log shows test metrics for the initial
  XLM-R run and subsequent individual candidates on 30 November--1 December,
  then all6 and best-by-valid on 1 December. Thus the test set was inspected
  iteratively and was not used only once after a complete freeze.
- The best-by-valid ensemble membership and its bias vector were selected by
  validation macro-F1. This validation-based rule does not remove the earlier
  exposure to test metrics. The all6 composition was explicitly compared after
  test inspection.
- Phase 2 also explored multiple configurations; treat its test numbers as
  exploratory rather than as a pristine one-shot estimate.
- For future work, freeze model, hyperparameters, ensemble membership, and
  calibration protocol using training/validation only, then run the locked test
  once. For an unbiased final estimate after the historical reuse, obtain a
  new external test set or a newly locked holdout.
- A new single model is a seed candidate only if it improves validation
  macro-F1 by at least 0.005 or has a clear diversity benefit for an ensemble.
- `best_by_valid` is the conservative primary ensemble candidate (0.41250).
  `all6` (0.41630) is an additional all-model sensitivity result because its
  composition was compared after test inspection in Phase 1.
- Raw and tuned results are both reported; a tuned result does not replace the
  raw result in the report.

## Output contract

Every run writes, at minimum:

```text
results/logits/<experiment>_{valid,test}_logits.npy
results/logits/<experiment>_{valid,test}_labels.npy
results/metrics/<experiment>_metrics.json
```

`*_metrics.json` contains accuracy, macro-F1, weighted-F1, per-class F1, and
confusion matrix. A run is not considered complete if labels/logits are not
aligned to the official 17,516-row test split.

## Statistical evaluation

- 10,000-sample bootstrap, seed 42.
- Paired bootstrap for the comparison against XLM-R-base or the current best.
- Group bootstrap by normalized text.
- Dedup cross-split and strict views, with baseline recomputed on the same rows.
- Domain analysis for Appstore, Market, Mapping, Bookstore; flag Bookstore
  (500 test rows) as high-variance.
- Report 95% intervals; do not claim statistical superiority over 0.39 without
  a paired comparison or explicit caveat that 0.39 is rounded.

## Kaggle execution

- Accelerator: T4; no training on Mac.
- Private kernel by default; make public only after checking metadata and data
  policy.
- Dataset sources: `kazsandra-score-data` and the model dataset when available.
- Internet: `true` only when the model must be downloaded; otherwise `false`.
- Use `KAGGLE_API_TOKEN` from the environment; never write the token or a
  `.kaggle/kaggle.json` secret into the repository.
- Push the kernel, wait for `COMPLETE`, download logits/metrics, then archive the
  kernel version and commit only aggregate artifacts.

## Definition of done for a Phase 2 experiment

- [ ] Config and seed recorded.
- [ ] Official validation/test rows unchanged.
- [ ] Best epoch selected on validation only.
- [ ] Raw and validation-tuned test metrics saved.
- [ ] Logits and labels saved and shape-checked.
- [ ] Bootstrap/group/dedup evaluation recorded.
- [ ] Negative result documented if it fails.
- [ ] Internal experiment journal updated with hypothesis, config, metrics,
      and conclusion (not published in the repository).

## Phase 1 re-training artifacts

The public repository now includes `scripts/train_phase1.py`, six explicit
YAML configurations under `configs/phase1/`, and
`scripts/reproduce_phase1.sh`. These files provide a reproducible GPU-based
reimplementation with fixed model identifiers, seeds, sequence length, batch
sizes, optimizer settings, class-weight mode, early stopping, and runtime
metadata. The original historical Phase 1 training scripts and fine-tuned
checkpoints were not retained, so this is not an exact replay of those runs.
Each training run saves its configuration, software/CUDA/GPU environment, epoch
history, best epoch, validation logits/labels/metrics, and checkpoint under
`runs/phase1/<model>/`. The training script does not load or evaluate the test
split by default. After all candidate models and ensemble choices are frozen
using validation, `scripts/evaluate_phase1_checkpoints.py` performs test
inference and writes aligned test logits/labels plus per-model metrics to the
canonical `results/` directories. `scripts/reproduce_phase1.sh` runs this
sequence. See `configs/phase1/README.md` for instructions.

The weighted Phase 2 mixture assigns weight 0.5 to each of the six Phase 1
models (six separate contributions), 1.25 to official-recipe XLM-R, and 2.0 to
KazBERT. The unnormalized sum is 6.25; the normalized weights are 0.08 for
each Phase 1 member, 0.20 for official XLM-R, and 0.32 for KazBERT.

For the reviewer-requested paired comparison, run
`python scripts/evaluate_reviewer_feedback.py`. It compares best-by-valid with
Phase 1 XLM-R-base and official-recipe Phase 2 XLM-R on identical test rows,
using a common validation-only bias-calibration procedure and 10,000 paired
bootstrap resamples. It writes `results/metrics/reviewer_comparison.json`.
The primary per-rating error-analysis artifact is
`results/metrics/error_analysis_best_by_valid.json`; regenerate richer
subgroup diagnostics with `python scripts/error_analysis.py --ensemble best_by_valid`.
