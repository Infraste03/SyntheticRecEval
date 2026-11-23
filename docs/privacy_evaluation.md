# Empirical privacy evaluation

## Research question

Can synthetic interaction data preserve behavior and relational utility while
reducing direct and inferential disclosure risks?

The evaluation treats privacy as a measured trade-off. It does not claim that
synthetic data are automatically anonymous.

## Protected unit and attacker knowledge

The protected unit is a complete customer history in the generator training window.
Audits assume an attacker can inspect the released synthetic histories and knows the
generation protocol. Validation and test events are never used to construct attacks.

## Release-level copying diagnostics

- exact basket copy rate;
- maximum real-basket Jaccard similarity for each synthetic basket;
- fractions above 0.50, 0.80, and 0.95 similarity;
- basket-size strata (`2–3`, `4–10`, `11+` items);
- maximum user item-set/trajectory Jaccard similarity;
- exact trajectory-set matches at minimum item-count thresholds;
- standardized behavioral distance to the nearest real profile;
- comparison with real leave-one-out nearest-neighbor distance;
- unique behavioral-fingerprint rate.

These diagnostics distinguish trivial short matches from complex history copying.

## User-level shadow membership inference

Users are assigned deterministically to repeated folds. For each fold, a generator is
fitted without the held-out users. Real member and non-member histories are scored
against the resulting synthetic release. AUC is reported for four predeclared attacks:

1. negative nearest standardized behavioral distance;
2. negative nearest/second-nearest distance ratio (NNDR);
3. maximum item-set Jaccard similarity;
4. maximum inverse-frequency-weighted item-set Jaccard similarity.

The weighted attack learns item weights from the synthetic release only and emphasizes
rare items. Results are reported overall and for `1–5`, `6–20`, and `21+` historical
orders. Repeated-partition uncertainty is calculated across repeat-level means to
avoid treating overlapping cross-validation folds as independent observations.

## Privacy-aware ablations

- U1 versus U2 measures the effect of excluding single-user item relations.
- U2 versus U2S measures the effect of partial pooling for short histories.
- Paired differences use the same partition and generation seed.

The decision rule considers privacy and fidelity jointly. A mechanism is not selected
solely for lowering one attack metric; it must preserve temporal, repeat, catalog, and
relational behavior across multiple seeds.

## Interpretation

An AUC of 0.5 indicates chance-level discrimination; values above 0.5 indicate
increasing membership signal. A small but reproducible AUC above 0.5 is reported as
weak leakage, not as absence of risk. Activity-stratified estimates can be unstable
when groups are small and must be interpreted with their dispersion.

Exact-copy reductions and membership AUC address different threats. A variant may
reduce local copying while leaving behavior-based membership risk unchanged. Such
mixed results are reported rather than collapsed into a single privacy score.

## Marginal-popularity ablation

G3-P improved marginal item-identity fidelity and relational utility, but its
behavioral-NNDR AUC increase for users with 1-5 orders did not satisfy the
pre-specified privacy non-inferiority margin. Absolute AUCs remained close to chance,
and item-set attacks did not increase; the result is interpreted as failure to
demonstrate non-inferiority, not as proof of a privacy breach. G3-P was consequently
rejected for release and retained as an empirical trade-off analysis.

## Claims that are not supported

The current implementation does not provide differential privacy, k-anonymity,
cryptographic protection, or a legal anonymization assessment. Results are empirical
for the specified datasets, releases, attacks, seeds, and threat model.
