# SyntheticRecEval

SyntheticRecEval is a reproducible research pipeline for studying whether synthetic
interaction data preserve the behavioral signals needed to evaluate recommender
systems. The project separates aggregate fidelity, user-level behavioral fidelity,
item/basket structure, temporal generalization, and empirical disclosure risk.

The repository contains source code, configurations, tests, and documentation. Raw
datasets, normalized data, synthetic releases, and generated results are deliberately
excluded from Git and must be reproduced locally.

## Research scope

The current implementation supports two domains:

- **B2B-Parts-Rec:** order data with multi-item baskets. Orders, baskets, and
  customer-item interactions remain distinct analytical units.
- **Amazon Reviews 2018, Prime Pantry:** review events with ratings and timestamps.
  Reviews are never treated as orders; positive-feedback thresholds and
  deduplication are explicit sensitivity choices.

All generator fitting uses only the training window. Validation and real test events
are excluded from generator calibration, privacy auditing, and model selection.

## Generators

The generators are transparent empirical models designed for controlled ablations:

- **G1 : aggregate matching:** preserves population-level quantities such as sample
  size, catalog, activity counts, basket-size distribution, aggregate timing,
  popularity, and global repeat behavior, while breaking user-specific dependencies.
- **G2 : behavior aware:** adds activity-conditioned recency, history span,
  inter-event gaps, repeat propensity, repeat intervals, and other within-user
  behavioral heterogeneity.
- **G3 : structure aware:** extends G2 with an item-item co-occurrence model for
  coherent baskets and repeat/explore selection. `G3-U1` admits edges observed for at
  least one user; `G3-U2` requires support from at least two distinct users.
- **G3-U2S : experimental privacy ablation:** adds partial pooling of repeat
  propensity, recency, and history span for short histories. It is evaluated as a
  separate ablation and is not silently substituted for G3-U2.

These mechanisms provide empirical risk reduction, not formal differential-privacy
guarantees.

## Repository layout

```text
configs/        Dataset and experiment YAML configurations
data/           Local dataset placement instructions; raw data are ignored
docs/           Methodology, generator design, metrics, and privacy protocol
results/        Generated outputs; ignored except for documentation placeholders
scripts/        Reproduction and audit entry points
src/            Installable synthetic_rec_eval Python package
tests/          Artificial-data unit and invariant tests
```

Each directory contains a README describing its role.

## Installation

Python 3.11 or newer is required.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -e ".[test]"
```

### Linux or macOS

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[test]'
```

Alternatively, install the packages listed in `requirements.txt`.

## Obtain the datasets

No dataset is distributed by this repository.

### B2B-Parts-Rec v1

Download the six original CSV files from
[Zenodo record 19492687](https://zenodo.org/records/19492687) and place them unchanged
in:

```text
data/raw/b2b_parts_rec_v1/
  2024_full_anonymus_v2_final.csv
  2025_full_anonymus_v2_final.csv
  2026_full_anonymus_v2_final.csv
  2027_full_anonymus_v2_final.csv
  2028_full_anonymus_v2_final.csv
  2029_full_anonymus_v2_final.csv
```

The loader requires exactly six matching files and reads the `;` separator.

### Amazon Prime Pantry

Download the complete Prime Pantry review file from the
[Amazon Review Data (2018) page](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/)
and place the compressed file at:

```text
data/raw/prime_pantry/Prime_Pantry.json.gz
```

The pipeline preserves the compressed source and never overwrites it.

## Reproduce preprocessing and reference statistics

Windows commands are shown below; replace the executable with
`.venv/bin/python` on Linux or macOS.

```powershell
& ".\.venv\Scripts\python.exe" scripts\verify_b2b.py --config configs\b2b.yaml
& ".\.venv\Scripts\python.exe" scripts\verify_prime_pantry.py --config configs\prime_pantry.yaml
```

These commands create normalized events, temporal cohorts, summary JSON files, and
neutral `reference_comparison.csv` tables under `results/`. Reference values are
controls only: calculations are independent and mismatches are reported rather than
corrected.

## Generate synthetic histories

Run a single pilot seed:

```powershell
& ".\.venv\Scripts\python.exe" scripts\generate_synthetic.py `
  --config configs\experiments\b2b_generators.yaml --seed 1101

& ".\.venv\Scripts\python.exe" scripts\generate_synthetic.py `
  --config configs\experiments\prime_pantry_generators.yaml --seed 2101
```

Omit `--seed` to run every preregistered seed. Use `--resume` to reuse completed
Parquet releases after adding an ablation. Aggregate results with:

```powershell
& ".\.venv\Scripts\python.exe" scripts\summarize_generators.py `
  --input-dir results\synthetic\b2b
& ".\.venv\Scripts\python.exe" scripts\summarize_generators.py `
  --input-dir results\synthetic\prime_pantry
```

## Fidelity and structural evaluation

The pipeline reports, where applicable:

- users, items, orders/interactions, and history-length distributions;
- recency, history span, activity, return rates, and popularity divergence;
- aggregate, mean-user, and standard-deviation repeat rates;
- repeat-interval mean, median, and quantiles;
- basket-size statistics and item-transition hit rates;
- basket neighbor hit, order-mean hit, any-neighbor hit;
- weighted edge-mass recall, weighted neighbor recall, and top-k macro recall;
- results per random seed plus mean, standard deviation, and empirical quantiles.

Structural out-of-sample ceilings are evaluated separately from in-sample fidelity:

```powershell
& ".\.venv\Scripts\python.exe" scripts\audit_basket_structure.py
& ".\.venv\Scripts\python.exe" scripts\audit_generators.py
```

## Empirical privacy evaluation

Privacy auditing uses complete customer histories as the protected unit. It includes:

- exact and near basket-copy rates, including basket-size strata;
- maximum trajectory/item-set Jaccard similarity;
- nearest standardized behavioral-profile distance;
- exact trajectory-set matches and unique behavioral fingerprints;
- user-level shadow membership inference;
- unweighted and inverse-frequency-weighted item Jaccard attacks;
- nearest-neighbor distance-ratio (NNDR) attacks;
- activity-stratified results and repeated cross-validation;
- paired U1/U2/U2S privacy–utility comparisons.

Run the release audit:

```powershell
& ".\.venv\Scripts\python.exe" scripts\audit_privacy_b2b.py `
  --config configs\experiments\b2b_generators.yaml
```

Run cross-user support sensitivity:

```powershell
& ".\.venv\Scripts\python.exe" scripts\run_b2b_privacy_utility_sensitivity.py `
  --config configs\experiments\b2b_generators.yaml `
  --seeds 1101 1102 1103 1104 1105 1106 1107 1108 1109 1110 `
  --supports 1 2
```

Run repeated membership auditing:

```powershell
& ".\.venv\Scripts\python.exe" scripts\audit_b2b_membership_support_sensitivity.py `
  --config configs\experiments\b2b_generators.yaml `
  --folds 5 --repeats 5 --supports 1 2
```

The manifests explicitly state that these are empirical disclosure-risk diagnostics,
not formal anonymity or differential-privacy guarantees.

## Prime Pantry generalization audit

Prime Pantry is used as a secondary cross-domain check of the G1/G2 distinction.
G3-T models review-day transitions only and is not interpreted as a basket model.
The registered B2C release is audited for exact replay, distributional and temporal
fidelity, rating behavior, preprocessing sensitivity, activity-stratified history
similarity, and balanced five-fold membership inference.  See
[`docs/prime_pantry_generalization.md`](docs/prime_pantry_generalization.md) for the
fixed protocol and reproduction commands.

## Phase-D recommender-input release

After the Phase-C privacy--utility decision is frozen, build the local B2B release
used by downstream recommender experiments:

```powershell
& ".\.venv\Scripts\python.exe" scripts\release_b2b_phase_d.py build `
  --config configs\experiments\b2b_phase_d_release.yaml --resume
```

The release contains a documented real analytical training view plus paired G1, G2,
and G3-U2S artifacts for ten fixed seeds. It records source, configuration, Phase-C,
environment, Git, file, and content hashes. Raw and generated artifacts remain below
`results/` and are not committed.

Audit every artifact and independently replay one registered seed:

```powershell
& ".\.venv\Scripts\python.exe" scripts\release_b2b_phase_d.py audit `
  --config configs\experiments\b2b_phase_d_release.yaml --replay-seed 3101
```

The audit checks normalized schema, cutoff compliance, order/basket integrity,
catalog and event counts, synthetic identifier separation, artifact hashes, clean
provenance, and exact deterministic replay. Recommender experiments should start
only from a Phase-D release whose audit status is `PASS`.
The shared schema keeps an explicit provenance label: real events use `domain=b2b`,
whereas generated events use `domain=b2b_synthetic`.

## Post-freeze temporal structure validation

Phase E1 fits unordered item pairs exclusively on real B2B training orders, then
compares their presence in later real validation baskets and in the frozen G1, G2,
and G3-U2S releases. It reports one- and two-user pair support, all and returning
validation customers, multi-item and catalog-eligible basket denominators, and
paired summaries over the ten registered release seeds. This is descriptive
post-freeze validation: it cannot change generator parameters or use the real test.
The stability analysis repeats the primary comparison within fixed basket-size
strata (`2-3`, `4-10`, and `11+` items) so that any-neighbor rates are not interpreted
without accounting for the number of possible within-basket pairs.

```powershell
& ".\.venv\Scripts\python.exe" scripts\evaluate_b2b_phase_e1.py `
  --config configs\experiments\b2b_phase_e1.yaml
```

## Post-freeze behavioral characterization

Phase E2 compares the frozen real training view with G1, G2, and G3-U2S across
the ten registered release seeds. It predeclares all-user, 1-5-order, 6-20-order,
and 21+-order cohorts and reports history length, recent activity, item popularity,
and repeat behavior. Item-popularity comparisons use the fixed real-training
catalog, including zero counts. Identity-sensitive robustness checks report exact
top-1%, top-5%, and top-10% item overlap, rank correlation among items exceeding
fixed real-frequency thresholds, and a real-frequency-weighted rank correlation.
E2 is descriptive: it does not access validation or test events, change generator
parameters, or select a release.

G3-P is maintained as a separate, unreleased development candidate. It multiplies
relational candidate scores by a square-root marginal-deficit factor learned from
real training item frequencies. The default generator parameter is zero, preserving
the frozen G3-U2S behavior; the pilot explicitly sets the factor strength to `0.5`.
G3-P can replace G3 only after paired temporal, relational, popularity, and privacy
checks, followed by a new versioned release.

```powershell
& ".\.venv\Scripts\python.exe" scripts\evaluate_b2b_g3p.py `
  --config configs\experiments\b2b_g3p_pilot.yaml
```

The confirmatory protocol uses ten new paired seeds. Its fixed gates bound increases
in Phase-A absolute error and decreases in Phase-B structure, while requiring
positive popularity improvements whose paired 95% confidence intervals exclude
zero. A separate 5x5-fold user-level membership audit compares G3-P directly with
G3-U2S for the 1-5-order cohort. The final decision requires both stages to pass.

Before recommender experiments, the final generator freeze verifies the historical
Phase-D audit and artifact hashes, E1/E2 leakage declarations, and the rejected G3-P
decision. It never rebuilds or mutates the official release.

```powershell
& ".\.venv\Scripts\python.exe" scripts\freeze_b2b_generators.py `
  --config configs\experiments\b2b_generator_freeze.yaml
```

```powershell
& ".\.venv\Scripts\python.exe" scripts\evaluate_b2b_phase_e2.py `
  --config configs\experiments\b2b_phase_e2.yaml
```

## Tests

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
```

Tests use artificial data and cover duplicate preservation, multi-item baskets,
same-day events, cutoff boundaries, non-returning users, leakage prevention,
generator reproducibility, temporal calibration, catalog coverage, relational
metrics, partial pooling, and privacy metrics.

## Reproducibility conventions

- Original files are read-only inputs and excluded from Git.
- Every experiment uses explicit YAML configuration and fixed seeds.
- Synthetic identifiers are deterministic and distinct from real user/order IDs.
- Source hashes, fit windows, held-out counts, and parameters are stored in manifests.
- The real test window is not used for generator fitting or privacy calibration.
- Generated outputs are written below `results/` and can be recreated from source.

See [docs/methodology.md](docs/methodology.md),
[docs/generator_design.md](docs/generator_design.md), and
[docs/privacy_evaluation.md](docs/privacy_evaluation.md) for detailed definitions.
