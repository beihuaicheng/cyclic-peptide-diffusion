# Executed release validation

Validation date: 2026-11-26. These are executed checks of this assembled release, not proposed commands or a claim that complete public training was rerun.

## Environment used for package checks

Windows, Python 3.8.20, PyTorch 2.4.1+cu121, NumPy 1.24.4, pandas 1.4.4 and RDKit 2022.09.5. Checks ran on CPU. This is an additional compatibility environment, distinct from the pinned Linux reference environment documented in README. Installation of a fresh Python 3.10 / PyTorch 2.8 environment and online GitHub Actions execution were not performed in this packaging task.

## Results

| Check | Executed outcome |
|---|---|
| Source and resource identity | 113 copied code/asset files passed SHA256 verification |
| Python syntax | All exported core, CLI, wrapper and test files compiled |
| Global paired synthetic tests | Passed, including train/evaluate/predict and test lock |
| Local-Edit synthetic tests | Passed, including mappings, pretraining and gradients |
| Absolute synthetic test | Passed one-epoch training, complete-state transfer and sampling |
| Absolute real-data subset transfer | Passed strict full-state equality, sampled prediction equality and normalization/architecture rejection |
| Strict frozen inference | All four checkpoints passed reference comparison on 143 pairs × 256 draws each |

Frozen replay MAE mean / SD: **0.5119421538048248 / 0.10411045456312641**. CRPS mean / SD: **0.3682656797891029 / 0.07217517841483406**. Mean 90% coverage: **0.9318181818181819**; mean interval width: **2.375725107037314**. The paired replay is four single-model evaluations, not a predictive mixture.

Machine-readable reports are supplied in `metadata/validation/`. Synthetic test reports explicitly identify synthetic data. The real-data subset transfer test is a small software/transfer check, not a new complete benchmark result.

## Not rerun during packaging

Complete 100/200/50-epoch public model training, historical Local-Edit benchmark training, public final-checkpoint replay, full baseline/bootstrap analysis, and MD/QM simulations were not rerun. Public final weights are not bundled. Their historical manuscript reference metrics are retained separately from release-test results. Numerical agreement of strict frozen inference does not establish agreement of new full training runs.
