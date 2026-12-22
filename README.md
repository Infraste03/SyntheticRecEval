# Can Synthetic Data Bridge the Data Gap in B2B Recommendation? A Study of Fidelity, Utility, and Disclosure Risk

## A Controlled Cross-Domain Study of Fidelity, Utility, and Disclosure Risk

SyntheticRecEval is the reproducible experimental implementation of a controlled
cross-domain empirical study testing whether synthetic interaction data preserve the
evidence needed to evaluate recommender systems. It goes beyond matching descriptive
statistics: the same recommenders are trained on real and synthetic data and
evaluated on the same future real interactions.

The repository contains the complete implementation, experiment configurations,
tests, audit logic, and deterministic paper-reporting code. Raw datasets, synthetic
releases, and record-level results are intentionally excluded from Git.

The B2B domain is the primary study and exposes genuine order and basket structure;
Prime Pantry provides a B2C generalization setting based on timestamped review
events. The cross-domain design does not assume that reviews are orders and does not
transfer the basket-specific generator to a domain where baskets are unobserved.

Public recommender-system datasets and synthetic-data studies predominantly concern
consumer-facing interactions such as ratings, reviews, clicks, or media consumption.
Evidence is more limited for B2B environments, where one customer may place repeated
multi-item orders and where recency, repeat purchasing, customer heterogeneity, and
part co-occurrence have distinct operational meanings. This study therefore starts
from a real B2B parts-order dataset and uses B2C review data as a deliberately
different domain in which to test which conclusions generalize.

## Why this project

Synthetic data can reproduce global quantities while losing user heterogeneity,
temporal behavior, item relationships, or model rankings. SyntheticRecEval studies
three linked questions:

1. **Fidelity:** which aggregate, behavioral, temporal, and relational patterns are
   preserved?
2. **Downstream utility:** do models trained on synthetic data reach the same
   conclusions as models trained on real data?
3. **Privacy:** can useful structure be retained while reducing empirical disclosure
   signals?

The study uses a controlled generator ablation:

```mermaid
flowchart LR
    R[Real training data] --> G1[G1 Aggregate matching]
    G1 --> G2[G2 Behavior aware]
    G2 --> G3[G3 Structure aware]
    G3 --> U2S[G3 U2S Privacy-aware pooling]
    G1 --> M[Train identical recommenders]
    G2 --> M
    U2S --> M
    R --> M
    M --> T[Evaluate on the same future real data]
    T --> C[Compare utility ranking and uncertainty]
```

## Datasets and scientific roles

| Domain | Dataset | Observed unit | Role in the study |
|---|---|---|---|
| B2B | B2B-Parts-Rec | Orders with observed multi-item baskets | Main generator, relational, privacy, and recommender study |
| B2C | Amazon Reviews 2018 Prime Pantry | Timestamped reviews with ratings | Cross-domain generalization of G1 and G2 |

Prime Pantry reviews are never converted into artificial orders or baskets. The B2C
study uses positive review events and user-item co-interactions only.

## Generators

| Generator | Information preserved | Scientific purpose |
|---|---|---|
| **G1 Aggregate** | Population size, activity counts, global timing, popularity, aggregate repeat behavior | Tests whether matching marginal statistics is sufficient |
| **G2 Behavior aware** | G1 plus user heterogeneity, recency, history span, repeat propensity, and temporal intervals | Isolates the value of individual behavioral structure |
| **G3 Structure aware** | G2 plus item-item relationships learned from observed B2B baskets | Tests whether relational structure is needed downstream |
| **G3-U2S** | Multi-user-supported edges plus partial pooling for short histories | Evaluates an empirical privacy-utility trade-off |

G3 is used only in the B2B domain, where baskets are genuinely observed. G3-U2S is
an empirical risk-mitigation mechanism; it is **not** differential privacy and does
not provide a formal anonymity guarantee.

## Main findings

### B2B

- Matching aggregate distributions alone did not preserve recommender conclusions.
- G2 improved behavioral and temporal fidelity but did not reproduce all relational
  signals required by Item-kNN and BPR.
- G3-U2S substantially improved Basket Item-kNN and BPR relative to G1/G2.
- G3-U2S preserved the real model ranking with Spearman correlation **1.00 for
  NDCG@10** and **0.90 for Recall@10**.
- The privacy-aware pooling step passed the preregistered temporal, relational, and
  empirical membership-risk gates.
- Non-significant synthetic-real differences are reported as absence of detected
  difference, not as proof of equivalence.

Final-test NDCG@10 is reported as mean ± standard deviation across the registered
conditions. Synthetic sources use ten generator seeds; BPR additionally reflects
its registered model seeds. Deterministic real-training conditions are shown as a
single value.

| Model | Real | G1 | G2 | G3-U2S |
|---|---:|---:|---:|---:|
| Popularity | 0.03881 | 0.03917 ± 0.00111 | 0.04028 ± 0.00173 | 0.04184 ± 0.00224 |
| Recency–Popularity | 0.04584 | 0.03661 ± 0.00873 | 0.02747 ± 0.00931 | 0.04221 ± 0.00203 |
| Basket Item-kNN | 0.05656 | 0.01300 ± 0.00427 | 0.01385 ± 0.00315 | 0.05170 ± 0.00386 |
| BPR-MF | 0.09243 ± 0.00528 | 0.02446 ± 0.01105 | 0.03026 ± 0.00580 | 0.05406 ± 0.01254 |
| TIFU-KNN | 0.19325 | 0.19330 ± 0.00232 | 0.19365 ± 0.00276 | 0.19218 ± 0.00154 |

<p align="center">
  <img src="docs/assets/b2b_primary_performance.png" width="48%">
  <img src="docs/assets/b2b_ranking_agreement.png" width="48%">
</p>

The privacy analysis protects the complete customer history as the membership unit.
It combines copying diagnostics, item-set attacks, behavioral distances, NNDR, and
repeated activity-stratified shadow membership evaluation.

![B2B privacy and relational-fidelity trade-off](docs/assets/b2b_privacy_structure_tradeoff.png)

### B2C Prime Pantry

The B2C experiment trains Global Popularity, Time-Decayed Popularity, Item-kNN, and
BPR separately on real training data and on ten G1/G2 releases. All models are
evaluated on the same future real review events.

| Model | Real NDCG@10 | G1 mean ± SD | G2 mean ± SD |
|---|---:|---:|---:|
| BPR | 0.01428 ± 0.00153 | 0.01275 ± 0.00133 | 0.01267 ± 0.00150 |
| Item-kNN | 0.01211 | 0.01056 ± 0.00101 | 0.01045 ± 0.00110 |
| Time-Decayed Popularity | 0.01192 | 0.01147 ± 0.00008 | 0.01147 ± 0.00004 |
| Global Popularity | 0.01126 | 0.01144 ± 0.00011 | 0.01143 ± 0.00011 |

- G1 and G2 both preserved BPR as the NDCG@10 winner on the final test.
- They did not preserve the full ranking: Spearman was **0.40**, Kendall was
  **0.33**, and pairwise agreement was **4/6**.
- G1 preserved the Recall@10 winner; G2 did not.
- No primary source contrast remained significant after Holm correction. This does
  not establish equivalence because no equivalence margin was preregistered.
- G2 showed no systematic downstream advantage over G1.
- Item-kNN ranked first on real validation, while BPR ranked first on real test,
  showing meaningful temporal drift.

<p align="center">
  <img src="docs/assets/b2c_primary_performance.png" width="48%">
  <img src="docs/assets/b2c_validation_test_drift.png" width="48%">
</p>

### Exploratory mechanism stress test

A validation-only post-hoc experiment perturbed one preserved mechanism at a time in
the ten frozen G3-U2S releases. Within-user basket rewiring preserved user-item
frequencies, item marginals, timestamps, and basket sizes, but disrupted item
co-occurrence inside baskets. Basket Item-kNN deteriorated in every generator seed:

| Metric | G3-U2S control, mean ± SD | Basket rewiring, mean ± SD | Paired delta, mean ± SD | Relative change | 95% CI | FDR q |
|---|---:|---:|---:|---:|---:|---:|
| Recall@10 | 0.04373 ± 0.00588 | 0.00987 ± 0.00489 | −0.03387 ± 0.00854 | −77.4% | [−0.06016, −0.01248] | 0.0293 |
| NDCG@10 | 0.04993 ± 0.00448 | 0.02133 ± 0.00443 | −0.02860 ± 0.00596 | −57.3% | [−0.05320, −0.00686] | 0.0293 |

To distinguish mechanism-specific damage from generic data degradation, an additional
paired analysis compared the rewiring effect on Basket Item-kNN with its effect on
each other model:

```text
specificity = (rewired − control)Item-kNN − (rewired − control)comparator
```

A negative value means that rewiring harms Basket Item-kNN more than the comparator.
Model seeds for BPR were averaged within each release before inference. All eight
contrasts were negative in all ten releases and remained significant after
Benjamini–Hochberg correction within metric:

| Comparator | Recall specificity, mean ± SD | Recall 95% CI | NDCG specificity, mean ± SD | NDCG 95% CI | FDR q |
|---|---:|---:|---:|---:|---:|
| Popularity | −0.03387 ± 0.00854 | [−0.05957, −0.01255] | −0.02860 ± 0.00596 | [−0.05327, −0.00646] | 0.00195 |
| Recency–Popularity | −0.03321 ± 0.00775 | [−0.05766, −0.01138] | −0.02833 ± 0.00592 | [−0.05309, −0.00655] | 0.00195 |
| BPR-MF | −0.03387 ± 0.00854 | [−0.05891, −0.01318] | −0.02860 ± 0.00596 | [−0.05451, −0.00692] | 0.00195 |
| TIFU-KNN | −0.03495 ± 0.00851 | [−0.06130, −0.01297] | −0.02999 ± 0.00578 | [−0.05527, −0.00889] | 0.00195 |

<p align="center">
  <img src="docs/assets/b2b_itemknn_mechanism_stress.png" width="48%">
  <img src="docs/assets/b2b_model_mechanism_effects.png" width="48%">
</p>

This strengthens the interpretation of G3: the relational basket structure is not
merely descriptively closer to the real data; removing it selectively damages the
recommender designed to exploit item co-occurrence significantly more than all four
comparators. The experiment is exploratory, uses validation only, does not establish
complete causal identification, and did not authorize generator retuning.

### Exploratory fidelity--utility alignment

After freezing both domain-specific programs, a separate post-hoc analysis connected
predefined fidelity families to absolute Recall@10 and NDCG@10 gaps at the generator-
seed level. Ranks were computed within each generator to prevent average differences
between G1, G2, and G3 from creating a spurious association. Inference used stratified
bootstrap intervals, within-generator permutations, and Benjamini--Hochberg FDR
correction.

Of 92 comparisons, 74 had sufficient within-generator variation and 18 were marked
non-informative. None of the 74 informative comparisons survived FDR at q < 0.10.
Therefore, descriptive fidelity was not a reliable standalone proxy for downstream
utility in the evaluated conditions. This does not prove that fidelity and utility
are independent; it supports evaluating synthetic data directly through multiple
recommenders on common future real interactions. The complete method and limitations
are documented in
[`docs/fidelity_utility_alignment.md`](docs/fidelity_utility_alignment.md).

## Experimental safeguards

- Generator fitting uses training data only.
- Hyperparameters are selected only on real training to real validation.
- Synthetic results cannot influence hyperparameter selection.
- Final test populations, metrics, models, seeds, contrasts, bootstrap levels, and
  multiplicity correction are locked before test access.
- Real and synthetic models are evaluated on identical future real queries.
- Manifests and SHA-256 registers detect changed code and artifacts.
- Reporting scripts read frozen aggregate results and never refit models or rebuild
  test queries.

## Repository structure

```text
SyntheticRecEval/
├── configs/          Dataset and experiment YAML files
├── data/             Local dataset placement instructions
├── docs/             Public methodology and selected publication figures
├── results/          Generated locally and ignored by Git
├── scripts/          Reproduction, audit, freeze, evaluation, and reporting CLIs
├── src/              Installable synthetic_rec_eval package
├── tests/            Artificial-data unit and invariant tests
├── pyproject.toml     Package metadata and dependencies
└── requirements.txt  Direct environment requirements
```

More detailed entry-point documentation is available in
[`scripts/README.md`](scripts/README.md), while configuration conventions are
described in [`configs/README.md`](configs/README.md).

## Clone and install

Python 3.11 or newer is required.

### Windows PowerShell

```powershell
git clone https://github.com/anonymous/SyntheticRecEval.git
cd SyntheticRecEval

py -3.11 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -e ".[test,reporting]"
```

### Linux or macOS

```bash
git clone https://github.com/anonymous/SyntheticRecEval.git
cd SyntheticRecEval

python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[test,reporting]'
```

The direct alternative is `pip install -r requirements.txt`.

## Obtain the datasets

The datasets are not redistributed by this repository.

### B2B-Parts-Rec

Download the six original CSV files from
[Zenodo record 19492687](https://zenodo.org/records/19492687) and place them unchanged
under:

```text
data/raw/b2b_parts_rec_v1/
  2024_full_anonymus_v2_final.csv
  2025_full_anonymus_v2_final.csv
  2026_full_anonymus_v2_final.csv
  2027_full_anonymus_v2_final.csv
  2028_full_anonymus_v2_final.csv
  2029_full_anonymus_v2_final.csv
```

### Amazon Prime Pantry

Download `Prime_Pantry.json.gz` from the
[Amazon Review Data 2018 page](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/)
and place it at:

```text
data/raw/prime_pantry/Prime_Pantry.json.gz
```

The loaders never modify the original files. See [`data/README.md`](data/README.md)
for the complete local layout.

## Quick verification

Run all artificial-data tests:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
```

Verify and normalize the two raw datasets:

```powershell
& ".\.venv\Scripts\python.exe" scripts\verify_b2b.py --config configs\b2b.yaml
& ".\.venv\Scripts\python.exe" scripts\verify_prime_pantry.py --config configs\prime_pantry.yaml
```

Linux and macOS users can replace `& ".\.venv\Scripts\python.exe"` with
`.venv/bin/python`.

## Generate synthetic data

Run one B2B and one Prime Pantry pilot seed:

```powershell
& ".\.venv\Scripts\python.exe" scripts\generate_synthetic.py `
  --config configs\experiments\b2b_generators.yaml --seed 3101

& ".\.venv\Scripts\python.exe" scripts\generate_synthetic.py `
  --config configs\experiments\prime_pantry_generators.yaml --seed 2101
```

Omit `--seed` to execute every seed registered in the configuration. Use `--resume`
only to reuse already validated local artifacts.

## Reproduce the experiment stages

The full study is intentionally staged so that later evidence cannot modify earlier
decisions.

### B2B sequence

1. Generate G1, G2, and G3 releases with `generate_synthetic.py`.
2. Run fidelity and relational audits with `audit_generators.py` and
   `audit_basket_structure.py`.
3. Run privacy analyses with `audit_privacy_b2b.py`,
   `run_b2b_privacy_utility_sensitivity.py`, and
   `audit_b2b_membership_support_sensitivity.py`.
4. Freeze the privacy-utility decision with `freeze_b2b_phase_c.py`.
5. Build and audit recommender inputs with `release_b2b_phase_d.py`.
6. Run E1/E2 characterization and the locked recommender protocols.
7. Open the final test only from the frozen final-test runner.

### Prime Pantry sequence

1. Consolidate the G1/G2 release with
   `consolidate_prime_pantry_generalization.py`.
2. Prepare and lock the development protocol with
   `prepare_prime_pantry_recommender_r0.py` and
   `lock_prime_pantry_recommender_r0.py`.
3. Select and lock R1, Item-kNN, and BPR using only real validation.
4. Lock the R2-R3 comparison and the final-test protocol.
5. Execute the final test once and freeze it with
   `lock_prime_pantry_b2c_final.py`.

Exact configuration paths and stage-specific commands are documented next to the
scripts and in `configs/experiments/`.

## Rebuild publication tables and figures

These commands require the corresponding frozen local results. They verify the
registered hashes before generating CSV, Markdown, LaTeX, PNG, and PDF artifacts.

```powershell
& ".\.venv\Scripts\python.exe" scripts\build_b2b_paper_artifacts.py
& ".\.venv\Scripts\python.exe" scripts\build_prime_pantry_paper_artifacts.py
```

Outputs are written to:

```text
results/paper/b2b/
results/paper/prime_pantry/
```

## Reproducibility and result storage

- Raw and processed data, Parquet releases, condition-level outputs, and local
  manifests remain under ignored directories.
- Fixed seeds, configurations, code hashes, source hashes, and temporal windows are
  recorded in the experiment artifacts.
- Selected aggregate figures in `docs/assets/` contain no record-level data and are
  committed for transparent result inspection.
- The B2B generator freeze is tagged `b2b-generators-v1`.
- The final Prime Pantry program is tagged `b2c-final-v1`.

## Limitations

- The B2B dataset is small at the user level, especially in short-history cohorts.
- Prime Pantry reviews represent feedback events, not purchases or baskets.
- The B2C evaluable population is much smaller than the full positive-test
  population, and target catalog coverage is 89.40%.
- Privacy results concern the specified empirical attacks and do not imply formal
  privacy guarantees.
- Non-significant differences do not establish equivalence.
- Preserving shared item identifiers supports controlled downstream evaluation but
  is itself a release-design consideration.

## Documentation

- [Methodology](docs/methodology.md)
- [Generator design](docs/generator_design.md)
- [Privacy evaluation](docs/privacy_evaluation.md)
- [Prime Pantry generalization protocol](docs/prime_pantry_generalization.md)
- [Exploratory fidelity--utility alignment](docs/fidelity_utility_alignment.md)
- [Configuration guide](configs/README.md)
- [Script reference](scripts/README.md)
