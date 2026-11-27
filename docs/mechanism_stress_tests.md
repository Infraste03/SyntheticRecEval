# B2B mechanism stress tests

## Scientific role

This validation-only analysis probes which structures in the frozen G3-U2S releases
are used by different recommender families. It was designed after completion of the
main experiment and is therefore exploratory and post hoc. It cannot select or retune
a generator, change a recommender, or modify any final-test conclusion.

The analysis uses G3-U2S because it is the only official release containing user-level,
temporal, and basket-relational structure simultaneously. The unchanged release is
compared with three controlled perturbations.

## Controlled perturbations

### User-profile decoupling

Complete basket payloads are reassigned among same-size user/time order slots. This
preserves exactly:

- row, user, order, and item counts;
- per-user order counts and timestamps;
- basket sizes;
- global item frequencies;
- the multiset of complete basket signatures.

It changes the association between a user's temporal activity profile and the items
contained in their baskets. Baskets are never split or invented.

### Temporal permutation

Complete-order timestamps are permuted globally. All rows of an order retain one
timestamp. Order-item pairs, baskets, users, global item frequencies, and the global
timestamp multiset remain exact. The user/item-to-time association is disrupted.

### Basket rewiring

Item tokens are swapped between different orders of the **same user** through a
degree-preserving Markov chain. A swap is accepted only when it creates no duplicate
item inside either basket. This preserves users, timestamps, basket sizes, global item
frequencies, and the complete user-item frequency matrix exactly, while disrupting
which items co-occur in individual baskets.

The number of swap attempts is fixed before model evaluation and is not selected from
utility results.

## Evaluation protocol

- Source: ten frozen G3-U2S releases, seeds 3101--3110.
- Development split: the existing real validation protocol.
- Queries: the frozen R0 validation queries.
- Inference histories: real histories strictly preceding each validation query.
- Models: Global Popularity, Recency-Popularity, Basket Item-kNN, BPR-MF, and
  TIFU-KNN with already frozen hyperparameters.
- Task: `repeat_allowed`.
- Primary metrics: Recall@10 and NDCG@10.
- Contrasts: each perturbation minus its unchanged, seed-matched G3-U2S control.
- Uncertainty: paired generator-seed/user bootstrap intervals; BPR model seeds are
  averaged within each release before resampling.
- Inference: exact two-sided sign-flip randomization at generator-seed level, so the
  ten independently generated releases--not repeated users--define the p-value unit.
- Multiplicity: Benjamini--Hochberg correction within each metric.

The real final-test queries and final-test result files are not inputs to the runner.
The terms `pilot` and `multi_seed` are used deliberately: this is not a new
confirmatory experiment.

## Interpretation

A negative perturbation-minus-control delta indicates that destroying the targeted
association reduced recommendation utility. It is evidence that the model uses
information removed by that particular operation, subject to the operation's stated
invariants. It is not full causal identification: each perturbation can alter several
higher-order dependencies not captured by the invariants.

Null differences do not prove that a mechanism is irrelevant. They can reflect limited
validation users, insufficient perturbation, metric insensitivity, or redundancy with
other preserved signals.

## Multi-seed results

Across the ten frozen generator seeds, within-user basket rewiring reduced Basket
Item-kNN performance in every paired comparison:

| Metric | Control, mean ± SD | Rewired, mean ± SD | Paired delta, mean ± SD | Relative change | 95% CI | FDR q |
|---|---:|---:|---:|---:|---:|---:|
| Recall@10 | 0.04373 ± 0.00588 | 0.00987 ± 0.00489 | −0.03387 ± 0.00854 | −77.4% | [−0.06016, −0.01248] | 0.0293 |
| NDCG@10 | 0.04993 ± 0.00448 | 0.02133 ± 0.00443 | −0.02860 ± 0.00596 | −57.3% | [−0.05320, −0.00686] | 0.0293 |

The SD describes variation across the ten independently generated releases. The
confidence interval and FDR-adjusted value answer different questions and are
therefore reported separately. These results are exploratory validation evidence,
not a second final-test analysis.

## Execution

First run the artificial-data tests:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests\test_mechanism_stress.py -q
```

Audit the real pilot release without fitting recommenders:

```powershell
& ".\.venv\Scripts\python.exe" `
  scripts\run_b2b_mechanism_stress.py audit `
  --config configs\experiments\b2b_mechanism_stress.yaml
```

Run the pilot seed:

```bash
python scripts/run_b2b_mechanism_stress.py pilot \
  --config configs/experiments/b2b_mechanism_stress.yaml \
  --resume
```

Only after inspecting the transformation audits and technical pilot checks, run:

```bash
python scripts/run_b2b_mechanism_stress.py multi_seed \
  --config configs/experiments/b2b_mechanism_stress.yaml \
  --resume
```

Outputs are written under `results/mechanism_stress/b2b/v1/` and remain excluded
from Git.
