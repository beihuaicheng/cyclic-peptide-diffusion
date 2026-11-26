# Reproduction protocol

## Levels of reproduction

1. **Software correctness:** `python scripts/run_smoke.py` requires only the environment and source code. Tests use synthetic labels and temporary checkpoints.
2. **Frozen inference:** `python scripts/replay_strict.py --out outputs/replay` requires companion assets and evaluates all four historical strict checkpoints without retraining. SHA256 identities are fixed in `metadata/strict_checkpoint_identity.json`.
3. **Training reproduction:** the README commands reconstruct the specified optimization and evaluation procedures from frozen prepared tables. Different hardware/software can yield different selected weights and metrics. A training rerun is not expected to regenerate a byte-identical checkpoint.

Always run `python scripts/verify_release.py --assets` before a benchmark run. Keep output directories immutable and record `python -m pip freeze` together with CPU/GPU, OS and driver details.

## Parameters that define the paper protocols

| Setting | Strict paired global | Public absolute |
|---|---:|---:|
| Encoder / depth | 96 / 3 | 96 / 3 |
| Denoiser width / hidden layers | 128 / 2 | 128 / 2 |
| Time embedding | 32 | 32 |
| Diffusion grid points | 200 | 200 |
| DDIM grid points / updates | 50 / 49 | 50 / 49 |
| Batch size | 16 | 32 |
| Initial learning rate | 0.0003 | 0.0003 |
| Weight decay | 0.0001 | 0.0001 |
| Gradient clip | 1.0 | 5.0 |
| Validation selection | CRPS | MSE |
| Validation draws during training | 128 | 128 |
| Validation interval / patience | 5 epochs / 12 checks | 5 epochs / 12 checks |
| Training normalization | Train RMS, no centering | Target-train mean and population SD |
| Target epochs, maximum | 200 | 200 + 50 continuation |
| Source pretraining | None for global strict v1 | Up to 100 epochs |
| Final draws/model | 256 | 256 |
| Sampling seed | 1729 | 1729 |
| Training seeds | 7, 42, 123, 2026 | 7, 42, 123, 2026 |

Frozen strict inference uses CPU with two threads and the checkpoint's batch size. Do not alter evaluation batch size, member ordering, sample count or seed when testing numerical agreement: random-number consumption depends on batching. A GPU and CPU generator do not produce identical draws merely because their integer seed agrees.

## Statistical aggregation

- Public ensembles concatenate aligned equal-size per-model draw matrices. Check row IDs, targets and SMILES before mixture construction.
- Strict paired metrics are averaged over four individual models; SD uses `ddof=1`.
- Rule-macro MAE first averages within a rule and then equally over rules. Pair MAE weights large rules more heavily.
- The manuscript's 12-rule bootstrap intervals are exploratory. The core release provides model predictions and group summaries, but does not bundle the complete comparator/bootstrap or MD/QM analysis pipelines. The published macro significance claims cannot be regenerated from core diffusion code alone.

## Expected strict inference

| Training seed | MAE | CRPS |
|---|---:|---:|
| 7 | 0.415604 | 0.290780 |
| 42 | 0.531531 | 0.379086 |
| 123 | 0.450550 | 0.341247 |
| 2026 | 0.650084 | 0.461950 |
| Mean ± sample SD | 0.511942 ± 0.104110 | 0.368266 ± 0.072175 |

Exact reference values and checkpoint hashes are machine-readable. Replay exits nonzero if MAE/CRPS differ by more than 3×10⁻⁶. A successful status confirms this numerical gate, not every property of a separately trained model.

## Computational cost

CPU is sufficient for the synthetic checks and frozen strict replay. Complete public training includes multiple source/target/control/continuation runs and benefits substantially from a CUDA GPU. No wall-time or memory requirement is fabricated for an unmeasured installation; measure the first run on the target machine. Epoch budgets are maxima subject to early stopping. The code does not implement optimizer-state resume; continuation is a new optimizer initialized from selected model weights.

## Common errors

- Missing `models/` or `data/`: unpack the companion archive into the repository root.
- RDKit mismatch: install the pinned 2022.09.5 build; do not bypass the graph-feature guard.
- Frozen CSV mismatch: restore original bytes; avoid Excel resaving, delimiter changes or newline conversions.
- Existing output directory: use a fresh path to preserve prior outputs.
- CUDA unavailable: select CPU or install the matching PyTorch wheel and driver.
- Unsupported optional GIN/fusion setup: use the original encoder and supplied full-model configurations. Those comparator families are excluded from this core release.
