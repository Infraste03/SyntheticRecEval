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
