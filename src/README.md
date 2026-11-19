# Python package

`synthetic_rec_eval` is organized into four modules:

- `data`: configurable loaders and leakage-safe temporal splitting;
- `analysis`: behavioral and cohort statistics;
- `generators`: aggregate-, behavior-, and structure-aware generators;
- `evaluation`: fidelity, relational, and empirical privacy metrics.

Install the package in editable mode with `python -m pip install -e ".[test]"`.
Public functions must not read validation or test data implicitly; all fitted state
must be derived from the training frame passed by the caller.
