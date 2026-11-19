# Local data directory

Dataset files are not stored in Git or Git LFS. Download them from their original
sources and preserve them unchanged.

Expected layout:

```text
data/raw/
  b2b_parts_rec_v1/
    2024_full_anonymus_v2_final.csv
    2025_full_anonymus_v2_final.csv
    2026_full_anonymus_v2_final.csv
    2027_full_anonymus_v2_final.csv
    2028_full_anonymus_v2_final.csv
    2029_full_anonymus_v2_final.csv
  prime_pantry/
    Prime_Pantry.json.gz
```

Sources:

- B2B-Parts-Rec v1: https://zenodo.org/records/19492687
- Amazon Review Data 2018: https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/

The loaders never overwrite these files. Derived data and synthetic releases are
written below `results/` and are also excluded from Git.
