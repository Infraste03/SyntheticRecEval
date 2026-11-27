# Configurations

`experiments/b2b_phase_d_release.yaml` freezes the final local B2B artifacts
used as recommender inputs. It registers the common seeds, G1, G2, G3-U2S,
the temporal protocol, the Phase-C decision, and the release output directory.
Changing this file after building a release invalidates its audit hash.

`experiments/b2b_phase_e1.yaml` registers the post-freeze temporal pair analysis.
It fixes training and validation windows, pair-support definitions, the returning-
customer reference cohort, and the Phase-D release used for comparison.

`experiments/b2b_phase_e2.yaml` registers the post-freeze behavioral
characterization. It fixes the activity cohorts, recent-activity windows, temporal
protocol, popularity-identity thresholds, and frozen Phase-D artifacts; changing
these definitions creates a new analysis rather than silently replacing E2.

`experiments/b2b_g3p_pilot.yaml` registers the separate G3-P development pilot.
The original Phase-D release remains immutable; G3-P has no release status until
it passes the temporal, relational, popularity, and privacy comparisons.

`experiments/b2b_generator_freeze.yaml` records the final evidence chain and the
official recommender-facing variants. It does not rebuild Phase D or overwrite its
historical audit.

YAML files define dataset locations, schema mappings, temporal cutoffs, generator
parameters, output directories, and fixed random seeds.

- `b2b.yaml`: B2B loader and history/follow-up protocol.
- `prime_pantry.yaml`: Prime Pantry loader and review protocol.
- `experiments/b2b_generators.yaml`: leakage-safe B2B train/validation/test windows
  and generator settings.
- `experiments/prime_pantry_generators.yaml`: corresponding B2C experiment.
- `experiments/prime_pantry_generalization.yaml`: frozen cross-domain role,
  registered artifacts, preprocessing sensitivity, and leakage-safe B2C protocol.
- `experiments/fidelity_utility_alignment.yaml`: predefined metric families and
  resampling settings for the exploratory post-hoc link between frozen fidelity
  errors and frozen downstream utility gaps. It cannot authorize generator tuning.
- `experiments/b2b_mechanism_stress.yaml`: fixed validation-only perturbations,
  invariants, seeds, frozen model references, and resampling plan for the exploratory
  B2B mechanism stress tests.

Paths are relative to the repository root. New experiments should receive a new YAML file rather than silently changing the parameters of a completed experiment.
