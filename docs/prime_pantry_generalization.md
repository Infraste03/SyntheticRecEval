# Prime Pantry cross-domain generalization

Prime Pantry is a secondary cross-domain study.  The B2B domain remains the main
setting for basket-aware generation, privacy--utility ablations, and recommender
evaluation.  Amazon rows are reviews with ratings and timestamps; they are never
interpreted as orders or baskets.

## Frozen protocol

- Training ends at `2016-10-02T23:59:59Z`.
- Validation runs from 2016-10-03 through 2017-10-02 UTC.
- Test runs from 2017-10-03 through 2018-10-02 UTC.
- Only the training window is used to fit or audit generators.
- Raw reviews are the primary preprocessing choice.  Complete-record
  deduplication is a sensitivity analysis.
- The positive-interaction threshold is deliberately deferred to the downstream
  recommender protocol.

G1 (aggregate) and G2 (behavior aware) are the official comparison.  G3-T is an
exploratory review-day transition model.  It is not the B2B basket-aware G3 and is
not promoted as a basket generator.

## Consolidation and fidelity

`consolidate_prime_pantry_generalization.py` audits ten registered seeds, validates
schema and temporal invariants, records artifact hashes, and exactly replays G1 and
G2 for one registered seed.  It reports raw-versus-deduplicated sensitivity,
distributional fidelity, transition fidelity, and descriptive copy indicators.

`audit_prime_pantry_extended.py` adds KS and one-dimensional Wasserstein distances,
inter-event-gap quantiles, monthly activity, rating behavior by activity stratum,
seed-by-seed G2-versus-G1 stability, and activity-stratified exact and near item-set
matches.  Nearest-history metrics use deterministic samples and an item-indexed
candidate search.  High exact-match rates for single-event histories are treated as
a catalog/base-rate effect, not by themselves as evidence of memorization.

## Membership audit

`audit_prime_pantry_membership.py` partitions real users into member and non-member
sets, fits G1 and G2 only on members, and evaluates attacks based on standardized
behavioral-profile distance and nearest item-set Jaccard similarity.  Sampling is
balanced separately within the following activity strata:

- one event;
- 2--5 events;
- 6--20 events;
- at least 21 events.

The pooled `all` result therefore represents a stratified balanced audit, not the
natural Prime Pantry activity prevalence.  Five-fold results and their between-fold
variation must be reported; isolated fold maxima are not interpreted as stable
attacks.

All privacy outputs are empirical disclosure-risk diagnostics.  They do not provide
formal anonymity, differential privacy, or proof that membership inference is
impossible.

## Reproduction

Generate the registered artifacts before consolidation:

```powershell
& ".\.venv\Scripts\python.exe" scripts\generate_synthetic.py `
  --config configs\experiments\prime_pantry_generators.yaml
```

Run consolidation and the extended audit:

```powershell
& ".\.venv\Scripts\python.exe" scripts\consolidate_prime_pantry_generalization.py `
  --config configs\experiments\prime_pantry_generalization.yaml

& ".\.venv\Scripts\python.exe" scripts\audit_prime_pantry_extended.py `
  --config configs\experiments\prime_pantry_generalization.yaml `
  --max-privacy-users 2000
```

Run the confirmatory stratified membership audit:

```powershell
& ".\.venv\Scripts\python.exe" scripts\audit_prime_pantry_membership.py `
  --config configs\experiments\prime_pantry_generalization.yaml `
  --folds 5 --repeats 1 --seed 23100 --max-users 200 `
  --output-dir results\releases\prime_pantry\generalization_v1\membership_5fold
```

Generated releases and audit tables remain under `results/` and are excluded from
Git.  The manifests record that no generator selection or tuning uses the real test
window.
