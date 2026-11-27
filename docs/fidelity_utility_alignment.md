# Exploratory fidelity--utility alignment

## Purpose and status

This analysis asks whether synthetic releases that reproduce a predefined family of
training-data statistics more closely also produce recommender performance closer to
the real-training reference. It connects the already frozen generator diagnostics to
the already frozen final-test results; it does not refit a generator or recommender,
rebuild a query, select a model, or reopen the test protocol.

The analysis is explicitly **exploratory and post hoc**. It was specified after the
confirmatory B2B and Prime Pantry programs had been completed. Consequently, it is
used to characterize the relationship between fidelity and downstream utility, not
to make a causal claim or retrospectively select a generator.

## Analysis unit

The independent release-level unit is:

```text
domain x generator x generator seed x recommender
```

For stochastic BPR models, performance is first averaged across the registered model
seeds. The generator seed is retained as the unit of variation. Real-training utility
is the corresponding model-specific reference.

For each synthetic release and model, the utility outcome is the absolute gap:

```text
absolute utility gap = |synthetic-trained score - real-trained score|
```

Recall@10 and NDCG@10 are analyzed separately on the `repeat_allowed` task. B2B pools
the per-user activity strata only after selecting the task; Prime Pantry uses the
frozen condition-level table.

## Fidelity-family scores

Metrics are assigned to families before inspecting alignment results. B2B families
cover activity, temporal behavior, repeat behavior, basket scale, item popularity,
and basket relations. Prime Pantry families cover activity, temporal behavior,
rating behavior, and review-transition structure.

Each metric is converted to the bounded symmetric discrepancy

```text
|real - synthetic| / (|real| + |synthetic|)
```

with zero assigned when both values are zero. The family score is the unweighted
mean of the available predefined discrepancies. No fidelity metric receives a weight
estimated from recommender outcomes.

## Controlling generator identity

A pooled correlation could merely rediscover that G1, G2, and G3 have different
average fidelity and utility. The primary statistic therefore ranks fidelity errors
and utility gaps **within each generator**, then correlates those within-generator
percentile ranks. It asks whether seed-to-seed fidelity variation within the same
generator is aligned with seed-to-seed utility variation.

Uncertainty and robustness are evaluated with:

- stratified bootstrap resampling within generator;
- permutation of utility gaps within generator;
- two-sided permutation p-values;
- Benjamini--Hochberg FDR correction within domain and utility metric;
- a variation gate requiring at least two informative generators and non-constant
  fidelity and utility within each retained generator.

Comparisons failing the variation gate are reported as
`INSUFFICIENT_WITHIN_SOURCE_VARIATION`, not assigned artificial evidence.

## Results

The corrected analysis contains 2,440 joined observations and 92 model--metric--family
comparisons across B2B and Prime Pantry:

| Status | Comparisons |
|---|---:|
| Informative (`OK`) | 74 |
| Insufficient within-generator variation | 18 |
| FDR q-value below 0.10 | 0 |

No informative comparison survives FDR correction. The smallest observed q-values
are approximately 0.636 for B2B and 0.713 for Prime Pantry. Thus, this study does not
find a stable, cross-model association between lower error in an individual fidelity
family and a smaller downstream utility gap.

This is not evidence that fidelity and utility are universally independent. With ten
generator seeds, within-generator tests have limited power, correlated fidelity
metrics reduce the effective information, and the analysis covers only the registered
datasets, generators, recommenders, tasks, and metrics.

## Interpretation

The supported conclusion is:

> Descriptive fidelity was not a reliable standalone proxy for downstream
> recommendation utility under the evaluated conditions. Synthetic data should be
> evaluated directly with multiple recommender families on common future real data.

The unsupported conclusions include:

- fidelity never matters;
- all fidelity families are equivalent;
- a non-significant association proves independence;
- generator parameters should be retuned using the final-test alignment results.

The result reinforces the study design rather than creating a new generator: fidelity,
privacy risk, and downstream utility are complementary evaluation axes.

## Reproduction

Run the unit tests:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest `
  tests\test_fidelity_utility_alignment.py -q
```

Run the complete analysis from frozen artifacts:

```powershell
& ".\.venv\Scripts\python.exe" `
  scripts\analyze_fidelity_utility_alignment.py `
  --config configs\experiments\fidelity_utility_alignment.yaml
```

After one verified derivation of B2B relational fidelity, repeat only the statistical
stage with:

```powershell
& ".\.venv\Scripts\python.exe" `
  scripts\analyze_fidelity_utility_alignment.py `
  --config configs\experiments\fidelity_utility_alignment.yaml `
  --reuse-derived-fidelity
```

Outputs are written to `results/paper/fidelity_utility_alignment/`. The principal
files are `alignment_results.csv`, `alignment_observations.csv`,
`fidelity_family_scores.csv`, `utility_gaps.csv`, `alignment_manifest.json`, and the
B2B and Prime Pantry alignment heatmaps. The `results/` directory remains ignored by
Git because it can contain derived record-level artifacts.
