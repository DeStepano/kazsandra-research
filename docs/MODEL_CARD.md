# Model Card: Phase 1 reference models

## XLM-R-base

- Backbone: `FacebookAI/xlm-roberta-base`.
- Five-class sequence classification head.
- Training: AdamW, max_len 128, class weights for the main base run.
- Primary metric: macro-F1 on the official 17,516-row test split.
- Test raw macro-F1: 0.39075.
- Validation-tuned macro-F1: 0.40191.

## mDeBERTa-v3-base CE

- Backbone: `microsoft/mdeberta-v3-base`.
- Cross-entropy with class weights; no focal loss.
- Test raw macro-F1: 0.39922; validation-tuned: 0.40416.

## Softmax ensemble all6

- Members: XLM-R-base, XLM-R seed 123, XLM-R seed 2024, mBERT,
  XLM-R without class weights, mDeBERTa-v3-base CE.
- No learned weights; equal softmax averaging.
- Class bias selected on validation only.
- Official test macro-F1: 0.41630; 95% bootstrap CI [0.40542, 0.42672].
- `best_by_valid` variant without mBERT: 0.41250.

## Negative results

XLM-R-large and focal-loss mDeBERTa collapsed to majority-class behavior in
earlier runs; they are documented as negative ablations, not final models.
