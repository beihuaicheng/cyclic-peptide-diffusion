# Model and implementation map

## Molecular representation

The core bond-aware graph encoder uses 43-dimensional atom features and 14-dimensional directed bond features. Atom features include element, degree, formal charge, hybridization, CIP assignment, aromaticity, ring membership, hydrogen count, and scaled mass. Each chemical bond becomes two directed edges. Message-passing depth is 3 with hidden dimension 96. Neighbor messages are scaled by the square root of destination degree, updated by a GRU cell, and layer-normalized.

Readout concatenates mean pooling, a square-root-size-scaled sum, and log(1+n); a small MLP maps this concatenation to the representation. The global implementation is `paired_global/cdd/model.py`. The corresponding absolute implementation is `absolute/*/mcdb/model.py`.

## Paired diffusion

For shared encoder outputs hA and hB:

```text
d = hB - hA
s = concat(hA + hB, abs(hB - hA), hA * hB)
vθ(x,t,A,B) = 0.5 * [gθ(x,t,d,s) - gθ(-x,t,-d,s)]
```

Consequently vθ(-x,t,B,A) = -vθ(x,t,A,B). Given reflected initial noise, DDIM draws reflect about zero under endpoint exchange. Identical-pair draws need not individually be zero. This construction does not impose difference additivity over three distinct molecules.

The training difference is divided by the training-only RMS without centering. For T=200 time-grid points:

```text
θt = πt / [2(T-1)]
αt = cos(θt), σt = sin(θt)
xt = αt x0 + σt ε
vt = αt ε - σt x0
```

The denoiser minimizes squared velocity error. It has two 128-dimensional SiLU hidden layers and a 32-dimensional sine/cosine time embedding. DDIM uses η=0 and random Gaussian initial noise. At each update:

```text
x0_hat = αt xt - σt v_hat
ε_hat  = σt xt + αt v_hat
xt'    = αt' x0_hat + σt' ε_hat
```

The 50 selected time points give 49 denoiser updates. Sampling does not silently clip property values.

## Local-Edit auxiliary model

`paired_local/cdd/model.py` adds edited side-chain, Cα-anchor and two-hop-context readouts. The edited side chain is excluded from context. Symmetry-equivalent saved graph mappings are averaged. The auxiliary local model is reported separately from global v1 and is not assumed to improve every split.

## Absolute prediction and pretraining

The absolute model conditions on one graph and omits paired antisymmetrization. Targets use the target-training mean and population SD. Supervised source pretraining transfers the **entire** state dictionary, including encoder and denoiser, with all parameters subsequently trainable. The auxiliary MSE-head weight is 0.05; checkpoint selection uses validation MSE. Fine-tuning and continuation construct fresh optimizers. The absolute gradient clipping threshold is 5.0; the paired threshold is 1.0. These settings must not be conflated.

The source phase adds supervised updates, so its contribution is not a computation-matched causal isolation of pretraining. The core package excludes optional GIN/fusion initializers; use `encoder_kind='original'` and the supplied full-model training recipes.

## Prediction and uncertainty

Public results concatenate four equally weighted per-model distributions (256 draws each) into a 1,024-draw mixture. Strict paired results first compute each model's metrics, then report the mean and sample SD across seeds. These are different estimands. Raw quantiles describe model predictive dispersion and are not certified experimental noise or conformal coverage guarantees.
