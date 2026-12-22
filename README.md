# KazSAnDRA five-class score classification

Author: **Демьянов Степан** — [Telegram](https://t.me/era1ash), [GitHub](https://github.com/DeStepano).

Reproducible research on five-class score classification for KazSAnDRA
(Kazakh user reviews, ratings 1-5).

- Dataset: official SC splits 140,126 / 17,516 / 17,516; CC-BY-4.0.
- Primary metric: macro-F1 on the official 17,516-row test split.

[Final report (PDF)](report/KazSAnDRA_report.pdf) · [LaTeX source](report/main.tex) · [Review checklist](docs/REVIEW_RESPONSE.md)

The revised literature review (Section 2) compares published results across three
training distributions and discusses ordinal prediction under class imbalance.
Section 6.1 (Table 13) reports absolute errors in stars, averaged by review and by
true rating. These are descriptive checks on existing confusion matrices.
[Revision details and reproduction](docs/REVIEW_RESPONSE.md#7-response-to-the-final-teacher-feedback)

## Current Phase 1 result

| Model | Test raw macro-F1 | Test tuned macro-F1 |
|---|---:|---:|
| XLM-R-base | 0.39075 | 0.40348 |
| XLM-R-base, no class weights | 0.35414 | 0.40999 |
| mDeBERTa-v3-base CE | 0.39922 | 0.40418 |
| best-by-valid ensemble | 0.39668 | **0.41250** |
| all6 softmax ensemble | 0.40347 | 0.41630 |

Published five-class reference: **0.39** macro-F1 (Yeshpanov & Varol,
LREC-COLING 2024). The primary result is the validation-selected
**best-by-valid ensemble at 0.41250**; its raw score is 0.39668, already above
0.39. The six-model all6 ensemble reaches 0.41630, but its composition was
compared after test inspection, so it is an additional sensitivity result. The
best exploratory Phase 2 ensemble reaches 0.42177, but its calibrated paired
difference from all6 is not significant (the retrospective comparison with the
primary ensemble is discussed in the Phase 2 snapshot).

Under the same validation-only bias procedure, best-by-valid is +0.00903 above
the Phase 1 XLM-R-base (paired group-bootstrap 95% CI [0.00106, 0.01703]),
+0.00251 above XLM-R-base without class weights (paired group-bootstrap 95%
CI [-0.00606, 0.01115]), and +0.00390 above the local official-recipe XLM-R
reproduction (paired group-bootstrap 95% CI [-0.00642, 0.01439]). The latter
two intervals include zero, so the ensemble is not statistically proven to
beat those reproduced XLM-R variants. With the same validation-only
calibration, primary reaches 0.41250 and unweighted XLM-R reaches 0.40999;
this comparison does not establish an advantage over unweighted XLM-R. Both
scores exceed the published five-class reference of 0.39 numerically.

Before calibration, primary minus unweighted XLM-R is +0.04255 (paired
group-bootstrap 95% CI [0.03252, 0.05281]). The corresponding gap after
calibration is +0.00251. Both comparisons use the same test rows.
The [published RemBERT confusion matrix](https://aclanthology.org/2024.lrec-main.844.pdf#page=7)
implies macro-F1 0.39021. The [comparison and dependence sensitivity](results/metrics/published_rembert.json)
gives +0.00647 for raw primary and +0.02229 for calibrated primary. The matrix
does not identify paired per-review outcomes. Under a class-conditional
simulation with fixed supports, marginal SDs are 0.00508 (primary) and 0.00553
(RemBERT). Assuming independent reviews within ratings and an approximately
normal difference, the Cauchy-Schwarz SD bound leaves the calibrated
advantage positive (approximate 95% interval [+0.00149, +0.04310]), while the raw gap does
not exclude zero. This is a sensitivity analysis, not a paired test.

Deduplication sensitivity: on the 16,854-row cross-split-deduplicated test the
all6 ensemble scores **0.42392**, primary 0.42212, and weighted XLM-R-base 0.41317; strict
dedup (cross-split + within-test first occurrence; 16,829 rows) gives all6
**0.42431**, primary 0.42259, and XLM-R-base 0.41324. Both ensembles remain
above the base model. These are audit checks, not the official benchmark.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[train,dev]"
python scripts/download_data.py
```

Protocol disclosure: on 9 December an auxiliary ensemble-weight experiment
fitted class biases to test labels after selecting mixture weights on
validation. Its tuned scores and intervals are withdrawn; the corrected
validation-only values are recorded in `results/metrics/ensemble_optimization.json`
and are not used in the main tables. The primary, all6, Phase 2 and Phase 4
evaluations use separate code paths; refitting their biases on validation
reproduced their saved test predictions exactly.

## Reproduce the audit

```bash
python scripts/check_data.py
python scripts/audit_current.py
python scripts/evaluate_final.py
python scripts/compare_primary_xlmr.py
python scripts/compare_published_rembert.py
python scripts/evaluate_phase2.py
python scripts/evaluate_new_ensemble.py
python scripts/optimize_ensemble.py
python scripts/error_analysis.py
python scripts/run_baselines.py
# after the Phase 4 commands below:
python scripts/compare_test_modes.py
python -m pytest
```

Phase 4 has three gated commands; see
[Phase 4 protocol](docs/PHASE4_PROTOCOL.md):

```bash
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode nested-cv
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode final-valid-selection
python scripts/phase4_search.py --config configs/phase4_search.yaml --mode final-test-eval --test-config configs/phase4_test.yaml
```

`scripts/run_baselines.py` is CPU-only (runtime depends on hardware) and writes
`results/metrics/baselines.json`. `scripts/compare_test_modes.py` reads the
Phase 4 final test artifact, so run it after the Phase 4 commands above. For
the primary-versus-XLM-R comparison it takes the primary bias from the saved
`results/metrics/primary_vs_xlmr.json`; `scripts/compare_primary_xlmr.py`
regenerates that file when the primary logits or bias are refreshed.

## Reproduce Phase 1 training

The training script reads only the official train and validation splits. Test
evaluation is a separate step after the model pool is frozen.

```bash
# All six models with the original Phase 1 schedule
bash scripts/reproduce_phase1.sh --historical-schedule

# after the pool is frozen, evaluate every checkpoint on test:
for name in base seed_123 seed_2024 mbert no_weights mdeberta; do
  python scripts/evaluate_phase1_checkpoints.py \
    --checkpoint-dir "checkpoints/${name}" --test-path data/10_sc_test.csv
done

# fresh primary and all6 from checkpoint outputs (does not read results/logits):
python scripts/evaluate_new_phase1_ensemble.py --checkpoint-root checkpoints
```

For a single model use `python scripts/train_phase1.py --config configs/phase1/base.yaml --historical-schedule`.
Omit the flag for the newer linear schedule. Both modes write the effective
settings to `checkpoints/<name>/config.yaml` and reuse the same output paths.

The six configurations are in `configs/phase1/`. The historical scripts are
preserved in `scripts/historical/`. Checkpoint evaluation uses `shuffle=False`,
and `evaluate_new_phase1_ensemble.py` rejects mismatched label sequences; that
check cannot detect permutations of rows within the same label. The public
runner differs from the historical protocol: historical runs used a
constant learning rate, fixed five epochs (three for no-weight XLM-R), best
validation macro-F1 checkpoint selection, and test evaluation in the same
script; the current runner adds linear LR decay (optional `lr_schedule:
constant`), early stopping (`early_stopping_patience: 3`; set 0 to disable),
and separate test evaluation. Fine-tuned weights are not available, so exact
historical runs remain non-bitwise reproducible.

## Data and weights

Raw KazSAnDRA data and fine-tuned weights are not committed. Download the
official SC splits with `scripts/download_data.py`. The Kaggle reproduction
kernel is under `kaggle/xlmr-repro/`; the token is read from
`KAGGLE_API_TOKEN` and is never committed.

## Documentation

- [Results log](docs/RESULTS_LOG.md) — all experiments, metrics and negative results in one place
- [Review response](docs/REVIEW_RESPONSE.md) — mapping of senior/teacher review requests to code, experiments and artifacts
- [Plan to maximize grade](docs/MAX_SCORE_PLAN.md) — base-rubric fixes and the optional SotA evidence path
- [Dataset card](docs/DATASET_CARD.md)
- [Model card](docs/MODEL_CARD.md)
- [Research summary](docs/RESEARCH_SUMMARY.md)
- [Phase 2 experiment protocol](docs/EXPERIMENT_PROTOCOL.md) and [protocol config](configs/phase2_protocol.yaml), [Phase 4 protocol](docs/PHASE4_PROTOCOL.md)
- [Tokenization statistics](docs/tokenization_stats.json) and [domain statistics](docs/domain_stats.json)
- [Phase 2 ensemble results](results/metrics/phase2_ensemble.json), [primary-versus-XLM-R comparison](results/metrics/primary_vs_xlmr.json), [raw/calibrated test comparisons](results/metrics/test_mode_comparisons.json), and [primary error analysis](results/metrics/error_analysis_primary.json)
- [Experiment index (CSV)](results/metrics/experiment_log.csv) — compact Phase 1 view; `journal_ref` points to the closest journal section or experiment (best-by-valid references section 7.6).

- [Report](report/) — final PDF (`KazSAnDRA_report.pdf`), pdfLaTeX source, and bibliography; the section structure follows the course template.

## Repository layout

```text
configs/            experiment configs and the Phase 2 protocol
docs/               dataset card, model card, research summary, protocol
kaggle/             Kaggle kernel metadata and standalone training scripts
report/             final PDF, LaTeX source and bibliography
results/            frozen metrics, predictions and experiment index
scripts/            data download, audit, evaluation, baselines, training
src/kazsandra/      reusable data, metrics, ensemble and baseline code
tests/              unit, integration and repository-hygiene tests
```

## Phase 2 snapshot (exploratory results)

The primary result remains the validation-selected Phase 1 best-by-valid
ensemble at 0.41250, while all6 and the extended ensembles are sensitivity
results.

| Experiment | Valid tuned macro-F1 | Test raw macro-F1 | Test tuned macro-F1 |
|---|---:|---:|---:|
| Local official-recipe XLM-R reproduction | 0.41357 | 0.39461 | 0.40861 |
| Kaz-RoBERTa conversational | 0.41190 | 0.37944 | 0.39782 |
| KazBERT | 0.40152 | 0.37081 | 0.37933 |
| MLM 3 epochs + XLM-R | 0.41704 | 0.39307 | 0.41071 |
| sqrt class weights, XLM-R | 0.41421 | 0.40704 | 0.40975 |
| Independent threshold-BCE (native decode; legacy artifact prefix `corn`) | 0.39255 | 0.39195 | — |
| all6 + local XLM-R reproduction | 0.42718 | 0.40907 | 0.41773 |
| all6 + KazBERT | 0.42651 | 0.40307 | 0.41903 |
| all6 + local XLM-R + KazBERT | 0.42883 | 0.40542 | 0.41893 |
| all6 + sqrt + MLM + XLM-R | 0.42796 | 0.41274 | **0.42177** |
| weighted all6 + XLM-R + KazBERT | 0.42830 | 0.40361 | 0.42043 |

The best Phase 2 point estimate is **0.42177** from all6 + sqrt + MLM + local
XLM-R reproduction, with a 95% row-bootstrap interval of [0.41129, 0.43231].
Its paired difference from all6 is +0.00547 with a paired row-bootstrap 95%
interval of [-0.00124, 0.01242], so the gain over all6 is not statistically
significant. A retrospective paired group-bootstrap comparison with the primary
ensemble gives +0.00926 (95% CI [0.00210, 0.01650]); because the Phase 2
candidate was selected after earlier test inspection, that comparison is
retrospective and does not replace the primary result. The primary conservative
Phase 1 result remains best-by-valid at **0.41250**; all6 is **0.41630**. Full
diagnostics are in `results/metrics/new_models_ensemble.json`; the evaluation is
reproducible with `scripts/evaluate_new_ensemble.py`.

## Phase 4 snapshot (exploratory test)

Phase 4 selected a five-model subset from a fixed pool of 16 already-trained
models using repeated nested group-aware validation CV. The selection procedure
scored **0.42701** mean macro-F1 versus **0.41893** for all6, with a repeated
paired group-bootstrap delta of **+0.00808** and 95% CI
**[0.00125, 0.01493]**; all predeclared acceptance guards passed. The frozen
subset is `xlmr_repro, kazbert, hierarchical, mdeberta_raw_domain, xlmr_sqrt`.

The final one-shot test evaluation is exploratory because the test has already
been reused in earlier phases. Raw macro-F1 is **0.42336** (accuracy 0.74589);
validation-only calibration gives **0.41770**, i.e. calibration hurt on test.
Without calibration, Phase 4 exceeds raw all6 by **+0.01989** (paired group
bootstrap 95% CI [0.01068, 0.02945]); the Phase 2 ensemble exceeds raw all6 by
**+0.00927** ([0.00184, 0.01694]); Phase 4 raw also exceeds the local
official-recipe XLM-R reproduction raw by **+0.02876** ([0.01817, 0.03954]). With
calibration the Phase 4 difference falls to **+0.00140** and its interval
includes zero. The raw score is the highest
point estimate in the project, but these official-test comparisons are
exploratory, not a confirmed SotA claim. See
[docs/PHASE4_PROTOCOL.md](docs/PHASE4_PROTOCOL.md) for the protocol, commands,
acceptance criteria, and artifact paths.

## Status

Phase 1: frozen audit and reproducible foundation. Phase 2: Kazakh-specific
encoders, independent threshold-BCE diagnostic, and ensemble extensions are
complete. The best Phase 2 ensemble is not statistically significantly better
than all6 (paired row-bootstrap CI includes zero); its retrospective comparison
with the primary ensemble is +0.00926 (group-bootstrap CI [0.00210, 0.01650]),
but remains retrospective. Phase 4: nested ensemble selection accepted on
validation; the final test result is exploratory and does not establish a
confirmed state of the art. The error analysis and the report are prepared;
the report follows the course section structure and is compiled with pdfLaTeX
under `report/`.
