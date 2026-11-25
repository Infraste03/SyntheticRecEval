# Final-test implementation change log

## 2026-11-25 — TIFU inference history catalog filtering

The first B2B final-test execution stopped before completion when TIFU-KNN
encountered items that first appeared in the real validation history and were
therefore absent from the catalog frozen at the real-training cutoff.

This is a mechanical representation error, not a model-selection decision.
The final-test protocol fixes the candidate catalog at real training. The
runner now retains out-of-catalog events in the query audit and coverage
statistics, while omitting them only from catalog-indexed TIFU history vectors.
This matches the existing BPR fold-in treatment. No generator, hyperparameter,
metric, task, seed, target, or eligibility rule changed. The failed execution
did not produce a final manifest or completed test analysis.

## 2026-11-25 — Dependency-free rank-correlation reporting

All 279 final conditions completed, after which reporting stopped because
Pandas delegates Spearman and Kendall correlations to the optional SciPy
package, which is not a declared project dependency. The runner now computes
Spearman correlation and Kendall tau-b directly with NumPy. This changes only
the final model-order agreement table. Completed condition artifacts are reused
only when all scientific metadata fields match; solely the runner file hash may
differ for this audited reporting-only correction. No model is refitted and no
metric, target, seed, hyperparameter, or statistical comparison changes.
