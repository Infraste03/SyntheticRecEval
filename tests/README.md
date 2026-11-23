# Tests

Tests use small artificial datasets; no downloaded dataset is required. They cover:

- raw duplicate preservation and optional deduplication;
- order and multi-item basket integrity;
- same-day events and cutoff boundaries;
- returning, non-returning, and next-item-evaluable users;
- leakage rejection and deterministic generation;
- temporal, repeat, catalog, and relational invariants;
- post-freeze behavioral cohorts, popularity, repeat denominators, and leakage guards;
- G3-P parameter isolation, marginal candidate weighting, schema preservation, and metadata;
- partial pooling and empirical privacy metrics.
- Phase-D release schema, temporal, identifier, count, and content-hash invariants.
- temporal known-pair support and basket-denominator definitions for Phase E1.

Run from the repository root:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
```
