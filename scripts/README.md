# Reproduction scripts

Main entry points:

- `verify_b2b.py`: load, normalize, split, and calculate B2B reference statistics.
- `verify_prime_pantry.py`: corresponding review analysis and deduplication
  sensitivity.
- `generate_synthetic.py`: generate G1/G2/G3 histories for one or all configured
  seeds.
- `summarize_generators.py`: aggregate per-seed fidelity results.
- `audit_generators.py`: validate schemas, manifests, leakage barriers, and margins.
- `audit_basket_structure.py`: estimate relational fidelity and out-of-sample ceiling.
- `audit_privacy_b2b.py`: release-level copying, linkability, and membership audit.
- `run_b2b_privacy_utility_sensitivity.py`: U1/U2/U2S privacy–utility ablations.
- `freeze_b2b_phase_c.py`: apply the predeclared U2S-versus-U2 Phase-A,
  Phase-B, and privacy gates and create the final combined freeze report.
- `release_b2b_phase_d.py`: build and audit immutable local B2B releases for
  recommender experiments, including provenance, hashes, leakage guards,
  schema/order invariants, and an exact replay check for one registered seed.
- `evaluate_b2b_phase_e1.py`: post-freeze temporal validation of whether real
  validation baskets and frozen synthetic baskets contain item pairs learned
  exclusively from real training orders.
- `audit_b2b_membership_support_sensitivity.py`: repeated, activity-stratified
  membership attacks.

Run scripts from the repository root so relative configuration paths resolve
correctly. Use `--help` for arguments. Long-running scripts print progress and write
their parameters to manifests.
