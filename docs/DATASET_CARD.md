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

The rarest class is rating 2 (`class_id=1`), not `class_id=2`.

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
