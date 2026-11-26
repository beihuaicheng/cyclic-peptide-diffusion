# Cyclic Peptide Conditional Diffusion

Core implementations for **Conditional diffusion for cyclic peptide permeability prediction and local structural prioritization**.

[中文说明](README_zh-CN.md) · [Reproduction protocol](docs/REPRODUCIBILITY.md) · [Data](docs/DATA.md) · [Model](docs/MODEL.md) · [Publication and GitHub release](docs/RELEASE.md)

This repository learns scalar predictive distributions for cyclic peptide PAMPA permeability. It provides two separately trained tasks:

* **Absolute prediction:** a molecular graph conditions a distribution of log PAMPA values.
* **Paired prediction:** two molecular graphs condition the distribution of Δy = y(B) − y(A). An antisymmetric velocity network enforces endpoint exchange by reflection about zero.

The auxiliary Local-Edit branch additionally reads the edited side chain, Cα anchor, and two-hop context. Candidate prioritization in the manuscript uses differences between **absolute-model predictions**. The diffusion models generate scalar property samples; they do not generate molecular structures or perform quantum-chemical geometry optimization.

## Contents

```text
paired\\\_global/       Frozen strict implementation: graph encoder + antisymmetric v-diffusion
paired\\\_local/        Auxiliary Local-Edit implementation and synthetic checks
absolute/id/         Supervised full-model pretraining, fine-tuning, continuation, ID test
absolute/ood\\\_cliff/  Scaffold-OOD-v2 / ApproxCliffOR-v2 training and evaluation
configs/             Frozen strict reference configuration
scripts/             Verification, smoke tests, frozen strict replay
splits/              Frozen paired membership IDs, without structures or assay values
metadata/            Source/asset SHA256, checkpoint identities, paper reference metrics
examples/            Synthetic input schema example
docs/                Scientific protocol, data, release and availability notes
.github/workflows/   CPU synthetic CI
```

The `data/`, `models/`, and `absolute/\\\*\\\*/data/` directories are provided separately in `reproduction\\\_assets.zip`. Unpack its **contents** into this repository root, preserving paths. This keeps third-party assay data and binary weights out of routine Git commits. The asset archive is a companion for authorized reproduction; its inclusion here does not assign a new license to upstream data.

## Environment

Reference inference environment: Linux, Python 3.9.12, PyTorch 2.8.0+cu129, NumPy 1.26.4, pandas 2.2.2, RDKit 2022.09.5. The manuscript compute platform includes an NVIDIA GeForce RTX 5090 OC. Strict final replay uses CPU. New installations below use Python 3.10, which is supported by these package versions; exact historical environment equivalence is not implied.

No PyTorch Geometric, OpenMM, ORCA, PepLand, or image/text encoder is required for these core models. MD, QM, and third-party comparator implementations are outside this core release.

```bash
conda env create -f environment.yml
conda activate cyclic-diffusion
# CPU installation (sufficient for smoke tests and frozen strict replay)
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

For RTX 5090 / CUDA 12.9, replace the CPU installation command with:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
```

Alternatively create a Python 3.10 virtual environment, install the appropriate PyTorch wheel, then `python -m pip install -r requirements.txt`. The GPU wheel requires a compatible NVIDIA driver. CUDA hardware is optional for CPU execution. Do not change RDKit for frozen evaluation: atom/stereo features and graph mappings depend on it. pandas is pinned because CSV serialization participates in data hashes.

## Quick start without benchmark data

Run from the repository root:

```bash
python scripts/verify\\\_release.py
python scripts/run\\\_smoke.py
```

These tests use **synthetic labels only**. They check CRPS, velocity inversion, graph/stereo behavior, denoiser antisymmetry, reflected DDIM sampling, end-to-end training, test locking, checkpoint reload, and full-state transfer. `checks/` contains machine-readable reports. Passing these tests is a software check, not a PAMPA performance result.

## Replay the frozen strict result

After unpacking `reproduction\\\_assets.zip`:

```bash
python scripts/verify\\\_release.py --assets
python scripts/replay\\\_strict.py --out outputs/strict\\\_replay --device cpu
```

This verifies four checkpoint SHA256 identities and evaluates the same 143 test pairs, using 256 draws per pair/model, sampling seed 1729, and 50 time-grid points (49 DDIM updates). Expected four-seed MAE is approximately **0.511942 ± 0.104110**; CRPS is **0.368266 ± 0.072175**. SD is the sample SD over training seeds. The strict summary is **not** a four-model mixture or 572 independent pairs.

`summary.json` reports numerical agreement with each frozen checkpoint reference (absolute tolerance 3×10⁻⁶ for MAE and CRPS). Bitwise agreement is not promised across PyTorch/BLAS/hardware versions. A mismatch exits nonzero and preserves the outputs for diagnosis.

For a faster one-seed check:

```bash
python scripts/replay\\\_strict.py --out outputs/strict\\\_seed7 --seeds 7 --device cpu
```

## Train the paired model

```bash
for SEED in 7 42 123 2026; do
  python paired\\\_global/run.py train \\\\
    --prepared data/paired\\\_strict --run outputs/strict\\\_seed${SEED} \\\\
    --config paired\\\_global/configs/v1.json --seed ${SEED} \\\\
    --device cpu --allow-unverified
done
```

`--allow-unverified` acknowledges that shared publication source does not certify identical experimental protocols; it does not disable hash or split checks. Use `--device cuda` for a separate training run when available. A retrained checkpoint need not have the same hash as a historical checkpoint. Training selects on validation CRPS and never evaluates test labels.

After freezing model settings and checkpoint selection:

```bash
python paired\\\_global/run.py evaluate \\\\
  --prepared data/paired\\\_strict --checkpoint outputs/strict\\\_seed7/best.pt \\\\
  --out outputs/strict\\\_seed7\\\_test --subset test --unlock-test \\\\
  --allow-unverified --samples 256 --seed 1729 --device cpu
```

The rule-overlap experiment uses `data/paired\\\_overlap` with the same global command. For the auxiliary local branch:

```bash
python paired\\\_local/run.py train --prepared data/paired\\\_local\\\_strict \\\\
  --run outputs/local\\\_seed7 --config paired\\\_local/configs/v2\\\_local\\\_edit.json \\\\
  --seed 7 --device cpu --allow-unverified
```

Preserve exact SMILES atom ordering when using local mappings. See [DATA.md](docs/DATA.md).

## Public absolute-permeability experiments

The following commands reproduce the full training protocol and matched target-only control. They are substantial training jobs, not smoke tests. Use new output directories for every run.

### ID

```bash
cd absolute/id
python run\\\_task\\\_pretrain.py --out experiments/full --device cuda
python run\\\_continue.py --previous-root experiments/full --out experiments/continued --device cuda
python run\\\_test.py --run-root experiments/continued --test-csv test\\\_data/test.csv \\\\
  --out experiments/test --device cuda
cd ../..
```

### Scaffold OOD and cliff

```bash
cd absolute/ood\\\_cliff
python run\\\_benchmarks.py --scenario both --out experiments/full --device cuda
python evaluate\\\_test.py --scenario both --run-root experiments/full \\\\
  --out experiments/test --device cuda
cd ../..
```

Defaults: seeds 7/42/123/2026; source pretraining up to 100 epochs, target training up to 200 epochs, continuation up to 50 epochs with a fresh AdamW optimizer at 3×10⁻⁵. All model parameters are fine-tuned. Public checkpoints are not included in the initial asset bundle: these commands train them. The four included historical checkpoints are the strict **paired** models only.

The public four-model predictive mixture reference MAEs are ID **0.250632**, OOD **0.311526**, cliff **0.239430**. Full reference metrics are in `metadata/paper\\\_reference\\\_metrics.csv`. Training and sampling variability can change rerun values. A newly trained result should be reported as a new run, without replacing the frozen reference automatically.

## Predict new molecule pairs

```bash
python paired\\\_global/run.py predict --checkpoint models/paired\\\_strict/seed7/best.pt \\\\
  --input examples/new\\\_pairs.csv --out outputs/new\\\_pair \\\\
  --samples 256 --seed 1729 --device cpu
```

Replace the synthetic example with valid isomeric SMILES. Predictions include the mean, median, empirical quantiles, and probability of positive Δy. These are raw model predictive intervals, without post-hoc conformal calibration.

## Reproducibility and release status

Core model/data/engine files are copied byte-for-byte from the research implementations; `metadata/source\\\_manifest.json` records their provenance and SHA256. Repository wrapper scripts and documentation are new. See `docs/VALIDATION.md` for executed checks and their environment. GitHub Actions is supplied but has not run on GitHub until the repository is uploaded.

The repository intentionally contains no credentials, MD trajectories, rendered manuscripts, full experimental work directories, or benchmark comparator binaries. Publication still requires entering the actual author list, repository URL and release/archive DOI, and choosing the code license. No DOI, author, or open-source permission has been fabricated. See [release instructions](docs/RELEASE.md) and [rights](RIGHTS.md).

## Citation and data sources

Complete `CITATION.cff.example` with real author/repository/DOI fields and rename it to `CITATION.cff` before release. The manuscript publication metadata has not yet been assigned.

* CycPeptMPDB: https://doi.org/10.1021/acs.jcim.2c01573 ; http://cycpeptmpdb.com/download/
* MultiCycPermea: https://doi.org/10.1186/s12915-025-02166-2
* DDIM: https://openreview.net/forum?id=St1giarCHLP
* Velocity parameterization: https://openreview.net/forum?id=TIdIXIpzhoI

The absolute scaffold/cliff splits are this study's frozen splits; the original multimodal comparator was rerun on matching members. These results should not be presented as official leaderboard scores.



# Code and data rights

The repository is prepared for author review and upload. No code license has been selected on the authors' behalf. Until the rights holder selects and adds an appropriate LICENSE, no blanket open-source reuse permission is asserted. Public visibility on GitHub alone is not an open-source license.

Upstream data and dependencies retain their respective rights and licenses. Prepared assay data in the companion resource archive is not relicensed by this repository. Check upstream terms before redistributing those resources. PyTorch, RDKit, NumPy and pandas are installed as dependencies; their source distributions are not vendored here. No third-party pretrained image/text/Gin weights are included.

After the authors decide the code license, add its exact text as LICENSE and update CITATION metadata. The author list and repository/archive identifiers must come from the authors and publication records.
