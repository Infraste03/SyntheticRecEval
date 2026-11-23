# Configurations

`experiments/b2b_phase_d_release.yaml` freezes the final local B2B artifacts
used as recommender inputs. It registers the common seeds, G1, G2, G3-U2S,
the temporal protocol, the Phase-C decision, and the release output directory.
Changing this file after building a release invalidates its audit hash.

`experiments/b2b_phase_e1.yaml` registers the post-freeze temporal pair analysis.
It fixes training and validation windows, pair-support definitions, the returning-
customer reference cohort, and the Phase-D release used for comparison.

YAML files define dataset locations, schema mappings, temporal cutoffs, generator
parameters, output directories, and fixed random seeds.

- `b2b.yaml`: B2B loader and history/follow-up protocol.
- `prime_pantry.yaml`: Prime Pantry loader and review protocol.
- `experiments/b2b_generators.yaml`: leakage-safe B2B train/validation/test windows
  and generator settings.
- `experiments/prime_pantry_generators.yaml`: corresponding B2C experiment.

Paths are relative to the repository root. New experiments should receive a new YAML file rather than silently changing the parameters of a completed experiment.
