# Data and frozen splits

## Upstream sources and rights

- CycPeptMPDB: http://cycpeptmpdb.com/download/ ; https://doi.org/10.1021/acs.jcim.2c01573
- MultiCycPermea: https://doi.org/10.1186/s12915-025-02166-2 ; obtain distributed data through the article's data/code availability links.

Assay labels remain subject to upstream terms. The code ZIP contains split membership IDs and integrity metadata, not the upstream structures/labels. The separate asset archive contains prepared data for authorized reproduction and must not be assumed to have a blanket open-data license. Obtain upstream data rights before publicly mirroring it. Code-rights decisions do not override data rights.

`metadata/assets_sha256.json` fixes exact companion-file bytes. `metadata/source_manifest.json` records their project-relative origin. The research-code manifests retain their original historical terminology to preserve identity; prose explanations are in these docs.

## Prepared paired data

The companion archive supplies:

| Directory | Train / validation / test pairs | Separation |
|---|---:|---|
| `data/paired_overlap` | 560 / 187 / 187 | Molecular connected components; rules may recur |
| `data/paired_strict` | 280 / 55 / 143 | Molecular endpoints, structures and undirected transformation rules disjoint |
| `data/paired_local_strict` | 280 / 55 / 143 | Same strict membership with saved edit mappings |

The strict train/validation/test sets contain 18/9/12 rules. Public membership-only CSVs are under `splits/`. Sources and repeated molecular endpoints within a set can create dependence; rule-macro and pair-averaged metrics answer different questions.

Paired `train.csv`, `val.csv`, `test.csv` require `smiles_a`, `smiles_b`, `delta`, and associated identifiers. Frozen prepared files also retain original label names and mapping fields. `delta = PAMPA_B - PAMPA_A`, in existing log units. `manifest.json` records normalization, RDKit version, membership checks, and the SHA256 of every prepared file. Verification reads all manifest-listed CSVs, including auxiliary aliases; do not copy only three split files.

`--allow-unverified` is required because a common publication source is not proof of identical membrane, pH or batch conditions. It preserves, rather than removes, the experimental-protocol qualification. Hash validation and leakage checks remain active.

### Local atom mappings

Local-Edit requires `graph_edit_mappings_json` and the exact corresponding SMILES atom ordering. Recanonicalizing SMILES without rebuilding mappings invalidates atom indices. Do not edit or renumber these fields in the frozen asset files.

### New paired datasets

```bash
python paired_global/run.py inspect --molecules YOUR_MOLECULES.csv --pairs YOUR_PAIRS.csv
python paired_global/run.py prepare --molecules YOUR_MOLECULES.csv --pairs YOUR_PAIRS.csv \
  --out data/custom_prepared --split-mode components --folds 5 --test-fold 0 --val-fold 1 \
  --split-seed 2026 --allow-unverified
```

Use `--columns-json` for explicit column mapping; inspect `paired_global/cdd/data.py` for accepted fields. This command creates a **new dataset**, not the manuscript's frozen balanced strict split. Reproducing the manuscript starts from the shipped frozen preparation, not a new split search.

## Public absolute tasks

Prepared public tables contain `row_id`, `smiles`, `target` and, for cliff evaluation, `is_cliff`.

| Task | Training molecules | Validation molecules | Test molecules | Reported evaluation |
|---|---:|---:|---:|---|
| ID | 5619 | 730 | 743 | All members |
| Scaffold OOD v2 | 5554 | 816 | 722 | All members |
| ApproxCliffOR v2 | 5649 | 720 | 723 | 461 validation / 463 test marked cliff molecules |

All 5,649 cliff training molecules are used for training. Cliff-family membership may cross splits; this tests marked difficult molecules rather than unseen cliff-family extrapolation. Public OOD/cliff results use study-specific frozen membership rather than an official leaderboard split. The distributed labels are already log transformed and must not be logged again.

The external source retains 291 unique PAMPA molecules (266 train / 25 validation), after overlap/conflict filtering. Source construction and exclusion records are supplied in the asset directories and scripts `absolute/id/prepare_external.py` and `absolute/ood_cliff/prepare_sources.py`. These scripts reject overwriting existing source preparations: preserve the frozen version and run regeneration in a separate copy if auditing it. The core release supports reproduction from prepared frozen tables; database-to-pair mining and complete raw-database split-search provenance are outside its scope.

## Input and output for inference

`examples/new_pairs.csv` is a synthetic schema example with `pair_id,smiles_a,smiles_b`, without measured targets. Inference writes CSV summaries and a compressed NPZ matrix. Evaluation outputs additionally include targets, metrics and group summaries. Do not treat raw NPZ rows as independent experiments across seeds.
