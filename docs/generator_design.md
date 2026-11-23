# Generator design and controlled ablations

All generators are fitted on the training window only and share the same experiment
size, catalog, time window, and fixed random seeds. Validation and test interactions
are held out. The design is empirical and interpretable because the B2B training
cohort is too small to justify a high-capacity neural generator without substantial
memorization and instability risk.

## G1: aggregate matching

G1 preserves population-level controls while disrupting behavioral dependencies:

- number of users, items, orders/events, and interactions;
- activity-count and basket-size distributions;
- global catalog popularity and time intensity;
- aggregate repeat rate;
- Prime Pantry item and rating marginals.

G1 is the null model for the hypothesis that matching global statistics alone is
sufficient for recommender evaluation.

## G2: behavior aware

G2 preserves the G1 controls and adds user-level heterogeneity:

- activity/history-length strata (`1`, `2–5`, `6–20`, `21+`);
- recency and history span;
- inter-order and repeat-item intervals;
- user repeat propensity with partial pooling;
- repeat/explore decisions and maturity across the history;
- basket size conditional on activity.

The G1–G2 comparison isolates the value of behavioral heterogeneity while keeping
aggregate targets controlled.

## G3: structure aware

G3 extends G2 with item-item relations learned from real multi-item baskets. It uses
weighted co-occurrence neighbors during exploration and repeated-item selection while
retaining catalog coverage and distinct-item basket constraints.

Two support variants separate fidelity and disclosure risk:

- `G3-U1`: an item-item edge may be supported by one distinct user;
- `G3-U2`: an edge must be supported by at least two distinct users.

U2 suppresses single-user relations. It is a privacy-aware sensitivity mechanism,
not a formal anonymity rule or differential-privacy guarantee. Higher thresholds are
evaluated only as ablations because they can remove substantial long-tail structure.

## G3-U2S: short-history pooling ablation

U2S retains the U2 relation graph and shrinks three behavioral parameters for users
with at most five orders toward their activity-stratum median:

```text
individual_weight = n_orders / (n_orders + strength)
pooled_value = individual_weight * individual_value
             + (1 - individual_weight) * stratum_median
```

The implemented strength is explicit in experiment metadata. Order counts, basket
sizes, identifiers, and users with longer histories are not modified. U2S is kept as
a separate ablation so any privacy improvement and fidelity cost remain attributable.

## Identifiers and catalog

Synthetic users, orders, baskets, and events receive new deterministic identifiers.
Real item identifiers are retained deliberately for later train-synthetic/test-real
recommender experiments over a common catalog. Therefore the output is synthetic
interaction data over a retained item universe, not a synthetic product database.

## Temporal calibration

Behavior-aware variants preserve activity-conditioned dates and repeat intervals.
Repeat-gap bins are fixed in advance. Feasible repeat candidates are selected using
the generated calendar, and maturity multipliers are normalized within each user so
temporal calibration does not inadvertently change that user's expected repeat rate.

## Structural calibration

Relational fidelity is measured against the fitted neighbor graph and against an
out-of-sample real ceiling. Metrics include neighbor hit rates, weighted edge-mass
recall, weighted neighbor recall, and top-k macro recall. The goal is not to copy real
baskets; it is to reproduce reusable relational structure with diverse synthetic
baskets.

## Ablation logic

```text
G1 -> G2: contribution of user-level behavioral heterogeneity
G2 -> G3-U1: contribution of item/basket relational structure
U1 -> U2: effect of cross-user edge support
U2 -> U2S: effect of short-history behavioral pooling
```

Every comparison uses paired seeds where possible. Results are aggregated across
predeclared seeds rather than selecting a favorable run.

## Final generator decision

The recommender-facing release retains G1, G2, and G3-U2S. An experimental G3-P
variant multiplied structural candidate scores by a square-root marginal-frequency
deficit. Across ten new paired seeds it improved item-identity popularity and most
relational metrics without materially degrading temporal fidelity. It was not
promoted, because the repeated short-history membership audit did not demonstrate
non-inferiority for the behavioral NNDR attack under the pre-specified `0.02` margin.

G3-P is therefore a documented utility-privacy ablation, not a released generator.
The decision margin, attack set, or random seeds were not changed after observing the
result. The original G3-U2S Phase-D artifacts and hashes remain the official inputs.

## Scope and limitations

- Generators cover histories; real future targets remain untouched.
- No generator provides a formal privacy guarantee.
- Retaining real item identifiers is required for downstream catalog alignment and
  must be considered when interpreting item-level disclosure metrics.
- Small activity strata yield uncertain privacy estimates and are reported with
  repeated partitions and dispersion measures.
