# Dataset Card: KazSAnDRA

## Task

Five-class score classification of Kazakh user reviews. Input: review text.
Output: `class_id` in 0-4, mapped to original ratings 1-5.

## Official splits

| Split | Rows |
|---|---:|
| train | 140,126 |
| valid | 17,516 |
| test | 17,516 |
| total SC | 175,158 |

The full corpus has 180,064 rows. The difference of 4,906 rows is explained by
the authors' removal of exact duplicates (same text and same rating).

## Label mapping

| `class_id` | Original rating | Test share |
|---|---:|---:|
| 0 | 1 | 14.30% |
| 1 | 2 | 2.80% |
| 2 | 3 | 4.11% |
| 3 | 4 | 6.50% |
| 4 | 5 | 72.29% |

## Domain composition

Official SC corpus (175,158 rows); test rows and rating shares are shown for context.

| Domain | Full SC rows | Test rows | Rating 1 | Rating 2 | Rating 3 | Rating 4 | Rating 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Appstore | 132,573 | 13,257 | 16.90% | 3.16% | 4.32% | 5.91% | 69.71% |
| Bookstore | 4,996 | 500 | 13.19% | 2.08% | 4.38% | 6.81% | 73.54% |
| Mapping | 8,492 | 849 | 11.09% | 3.14% | 4.19% | 5.86% | 75.71% |
| Market | 29,097 | 2,910 | 3.54% | 1.19% | 3.08% | 9.33% | 82.86% |

Market is the most class-skewed domain; Bookstore has only 500 test rows, so its
macro-F1 is high-variance and must not be interpreted as a stable domain estimate.
The full aggregate and per-split tables are in `docs/domain_stats.json`.

## Duplicates and normalization

The authors define a duplicate as **same text and same rating**; their cleaning
removed 4,906 such rows from the 180,064-row corpus. Our audit additionally
normalizes text by lowercasing, replacing non-word characters with spaces, and
collapsing whitespace; it does not stem or lemmatize. On normalized text we find
2,833 duplicate groups in the full corpus; all 2,833 conflict by label (they
contain at least two distinct ratings). Inside the test split, 68 duplicate
groups are all label-conflicting and cover 139 rows. In addition, 1,112 groups
cross train/valid/test and 662 test rows match a normalized text in train or
valid. The 16,854-row cross-split audit removes test rows whose normalized text
occurs in train/valid; the 16,829-row strict audit first removes those rows and
then keeps only the first occurrence among the remaining within-test duplicate
groups. These are robustness views,
not a claim that duplicates cannot leak information. Model input uses the
authors' `text_cleaned` column; normalization is only for duplicate/group audits.

## Tokenization and truncation

Actual subword lengths were measured with the fast tokenizers for the three
Phase 1/Phase 2 candidates. The test-split results are:

| Tokenizer | Mean tokens | p99 | >128 tokens | >192 tokens |
|---|---:|---:|---:|---:|
| XLM-R | 17.79 | 96 | 64 / 17,516 (0.37%) | 8 / 17,516 (0.05%) |
| Kaz-RoBERTa conversational | 14.40 | 75 | 25 / 17,516 (0.14%) | 5 / 17,516 (0.03%) |
| KazBERT | 15.69 | 83 | 30 / 17,516 (0.17%) | 2 / 17,516 (0.01%) |

At `max_len=128`, coverage is 99.63% (XLM-R), 99.86% (Kaz-RoBERTa), and 99.83%
(KazBERT); at 192 it exceeds 99.95% for all three. Therefore the earlier
XLM-R-192 collapse is not explained by missing long examples. Full train/valid/
test statistics are in `docs/tokenization_stats.json`.

## License and provenance

KazSAnDRA is distributed under CC-BY-4.0. Raw texts are not committed to this
repository; `scripts/download_data.py` downloads the three official CSV files.
Cite Yeshpanov and Varol, LREC-COLING 2024.

## Known limitations

- Strong class imbalance.
- Duplicate texts can occur across splits with different ratings.
- Some reviews contain explicit rating hints such as "5 stars".
- Ratings are subjective and can conflict with review text.
- Four domains (Appstore, Bookstore, Mapping, Market) have different class mixes.
