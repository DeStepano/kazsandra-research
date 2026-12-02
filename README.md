# KazSAnDRA five-class score classification

Reproducible research on five-class score classification for KazSAnDRA
(Kazakh user reviews, ratings 1-5).

- Dataset: official SC splits 140,126 / 17,516 / 17,516; CC-BY-4.0.
- Primary metric: macro-F1 on the official 17,516-row test split.
- Published five-class reference: 0.39 macro-F1 (LREC-COLING 2024).
- Status: Phase 1 audit and reproducible foundation.

Requires Python 3.10+.

This repository does not ship raw data or model weights. Run
`python scripts/download_data.py` to obtain the three official CSV files.

## Install and test

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/download_data.py
python -m pytest
```
