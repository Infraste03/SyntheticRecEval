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
- `evaluate_b2b_phase_e2.py`: post-freeze comparison of history length, recent
  activity, popularity, and repeat behavior across real training and the frozen
  G1/G2/G3-U2S releases, including the 1-5-order cohort.
- `evaluate_b2b_g3p.py`: paired pilot of frozen-design G3-U2S and experimental
  G3-P, which regularizes structural item selection toward real marginal item
  frequencies without changing temporal or basket-size generation. Its
  `--confirmatory` mode runs ten predeclared paired seeds and applies fixed gates.
- `finalize_b2b_g3p.py`: combines the confirmatory fidelity/utility decision with
  the repeated membership audit; only a joint PASS authorizes a versioned release.
- `freeze_b2b_generators.py`: verifies immutable Phase-D artifacts and all post-freeze
  evidence, records the rejected G3-P candidate, and authorizes recommender work only
  from the official G1/G2/G3-U2S release.
- `audit_b2b_membership_support_sensitivity.py`: repeated, activity-stratified
  membership attacks.
- `consolidate_prime_pantry_generalization.py`: validate and exactly replay the
  registered Prime Pantry G1/G2 artifacts; G3-T remains exploratory.
- `audit_prime_pantry_extended.py`: distributional, temporal, rating, seed-stability,
  and activity-stratified history-similarity diagnostics for the B2C study.
- `audit_prime_pantry_membership.py`: balanced activity-stratified shadow membership
  audit for Prime Pantry G1/G2.

Run scripts from the repository root so relative configuration paths resolve
correctly. Use `--help` for arguments. Long-running scripts print progress and write
their parameters to manifests.

# Paper reporting

`build_b2b_paper_artifacts.py` reads only the frozen B2B final-test outputs,
verifies their SHA-256 register, and creates publication tables and figures.
It never fits models, rebuilds queries, recomputes test metrics, or performs
hyperparameter selection.

`build_prime_pantry_paper_artifacts.py` applies the same reporting-only rule to
the frozen Prime Pantry program. It verifies the final lock and scientific
artifact hashes before exporting population, performance, ranking, bootstrap,
secondary-task, and validation-to-test drift tables and figures.

`analyze_fidelity_utility_alignment.py` performs the explicitly exploratory,
post-hoc alignment analysis. It joins fidelity families to absolute Recall@10 and
NDCG@10 gaps at the generator-seed level, estimates within-generator rank
correlations, stratified bootstrap intervals, permutation p-values, and FDR-adjusted
q-values. It reads frozen releases and final-test outputs but never refits or selects
a generator or recommender. `--reuse-derived-fidelity` skips the expensive relational
feature derivation only after validating complete domain/source/seed coverage.

`run_b2b_mechanism_stress.py` applies three fixed, invariant-checked perturbations to
the frozen G3-U2S releases and evaluates the already frozen recommender configurations
on R0 real-validation queries. Use `pilot` first and `multi_seed` only after the pilot
audits pass. The runner never consumes final-test queries or final-test results.

`build_b2b_mechanism_stress_artifacts.py` verifies the transferred multi-seed
validation artifacts, recomputes aggregate means from the per-user table, writes
publication CSV/Markdown/LaTeX tables, and renders paired-seed and model-mechanism
figures. It is reporting-only and never fits a model.

`analyze_b2b_mechanism_specificity.py` tests whether basket rewiring harms Basket
Item-kNN more than each comparator model. It consumes only the frozen multi-seed
validation outputs, averages BPR model seeds within each release, and applies paired
hierarchical bootstrap intervals, exact release-level sign-flip tests, and FDR
correction. It never refits a model or reads final-test artifacts.
