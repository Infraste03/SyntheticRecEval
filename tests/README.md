# Tests

Tests use small artificial datasets; no downloaded dataset is required. They cover:

- raw duplicate preservation and optional deduplication;
- order and multi-item basket integrity;
- same-day events and cutoff boundaries;
- returning, non-returning, and next-item-evaluable users;
- leakage rejection and deterministic generation;
- temporal, repeat, catalog, and relational invariants;
- partial pooling and empirical privacy metrics.
- Phase-D release schema, temporal, identifier, count, and content-hash invariants.

Run from the repository root:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
```
