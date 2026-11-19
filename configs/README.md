# Configurations

YAML files define dataset locations, schema mappings, temporal cutoffs, generator
parameters, output directories, and fixed random seeds.

- `b2b.yaml`: B2B loader and history/follow-up protocol.
- `prime_pantry.yaml`: Prime Pantry loader and review protocol.
- `experiments/b2b_generators.yaml`: leakage-safe B2B train/validation/test windows
  and generator settings.
- `experiments/prime_pantry_generators.yaml`: corresponding B2C experiment.

Paths are relative to the repository root. Do not add machine-specific absolute paths
or credentials. New experiments should receive a new YAML file rather than silently
changing the parameters of a completed experiment.
