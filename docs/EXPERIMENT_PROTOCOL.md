# Phase 2 Experiment Protocol

This is the single protocol for new Kaggle runs. It freezes the Phase 1
benchmark and defines the minimum contract for Phase 2 experiments.

## Frozen benchmark

- Dataset: KazSAnDRA score classification, CC-BY-4.0.
- Official splits: 140,126 train / 17,516 valid / 17,516 test.
- Classes: `class_id` 0-4 mapped to original ratings 1-5.
- Primary metric: five-class macro-F1 on the official 17,516-row test split.
- Published five-class reference: 0.39 macro-F1 (Yeshpanov & Varol,
  LREC-COLING 2024).
- 2026 binary/three-class results (for example, 88.1% accuracy) are Related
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
- Historical Phase 1 protocol: fixed 5 epochs (3 for no-weight XLM-R),
  constant learning rate 2e-5, best validation macro-F1 checkpoint selected,
  and test evaluated in the same script.
- Current public runner: up to 5 epochs with early stopping patience 3,
  linear learning-rate decay (or `lr_schedule: constant` for the historical
  schedule), best validation macro-F1 checkpoint selected, and test evaluated
  by a separate command. To match the historical schedule, set
  `lr_schedule: constant` and `early_stopping_patience: 0`.
- Optimizer: AdamW, lr 2e-5, weight decay 0.01, gradient clip 1.0.
- AMP: on; model weights stay FP32. Do not load checkpoints in FP16.
- Loss: CrossEntropyLoss with inverse-frequency class weights, normalized to
  mean 1, unless the experiment explicitly studies another weighting.
- No focal loss with class weights without a controlled diagnostic: the Phase 1
  combination over-corrected mDeBERTa into minority classes.
- No transformer training on the MacBook; Kaggle T4 only.

## Phase 1 reproduction scripts

The public repository includes `scripts/train_phase1.py`, six YAML
configurations under `configs/phase1/`, `scripts/evaluate_phase1_checkpoints.py`,
and `scripts/reproduce_phase1.sh`. The training script reads only the official
train and validation splits. Test evaluation is a separate command executed
after the model pool and ensemble configuration are frozen. The recovered
historical scripts are under `scripts/historical/`; they used constant-rate
AdamW and fixed epochs, selected the best validation checkpoint, and evaluated
test in the same script. The current runner adds linear learning-rate decay and
early stopping patience 3 and separates test evaluation. The original
fine-tuned weights are unavailable, so exact bitwise reproduction of the old
runs is not possible.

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

- Bias/threshold calibration: validation only for all reported ensembles.
- Disclosure: on 9 December an auxiliary ensemble-weight experiment fitted
  class biases to test labels after selecting mixture weights on validation.
  Its tuned scores and intervals are withdrawn; the corrected validation-only
  values are in `results/metrics/ensemble_optimization.json` and are not used
  in the main tables. The primary, all6, Phase 2 and Phase 4 evaluations use
  separate code paths; refitting their biases on validation reproduced their
  saved test predictions exactly.
- Model/config selection: validation only; test is evaluated once after the
  configuration is frozen. This rule governs future confirmatory runs. The
  official test was already inspected in earlier phases, so historical test
  scores (including the Phase 4 one-shot result) remain exploratory.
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
- Single-model intervals use row bootstrap. Paired comparisons use paired row
  bootstrap unless explicitly labelled group bootstrap; the primary-versus-
  XLM-R comparisons and the Phase 2/Phase 4 test-mode comparisons in the report
  use paired group bootstrap by normalized text. The Phase 2 best-versus-all6
  interval is paired row bootstrap.
- Intervals are conditional on fixed saved predictions and do not include
  training variability, selection uncertainty, or multiple-comparison
  corrections; an interval containing zero does not establish equivalence.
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
