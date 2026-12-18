# Design — GAN from Scratch (Lite)

## Overview

A vanilla GAN (Goodfellow et al., 2014) for 2D points, written in
pure Node.js with zero dependencies. Everything a framework would
normally hide — backpropagation, Adam, the alternating minimax
update, gradient flow through a frozen discriminator — is explicit,
small, and unit-tested (including numerical gradient checks).

```
noise z ~ N(0, I) ──► Generator MLP ──► fake point ──┐
                                                      ├──► Discriminator MLP ──► logit
real point ~ Gaussian mixture ───────────────────────┘
```

- **Generator**: `8 → 32 → 32 → 2` (tanh hidden, linear output),
  1,410 parameters.
- **Discriminator**: `2 → 32 → 32 → 1` (tanh hidden, linear logit),
  1,185 parameters.
- **Target**: mixture of 4 isotropic Gaussians (std 0.30) on a ring
  of radius 2: modes at `(2,0)`, `(0,2)`, `(-2,0)`, `(0,-2)`.

## Modules

| File | Responsibility |
| --- | --- |
| `src/prng.js` | mulberry32 PRNG + Box–Muller Gaussian sampling. One seeded stream drives init, data and noise, so runs are bit-for-bit reproducible. |
| `src/mlp.js` | MLP over nested arrays: forward with cache, manual backward, gradient accumulation, optional frozen-parameter mode. |
| `src/adam.js` | Adam optimizer over MLP layer objects (bias-corrected, `beta1 = 0.5` for GAN training). |
| `src/data.js` | Ring Gaussian mixture, analytic moments, mode coverage, nearest-mode shares. |
| `src/gan.js` | Losses (BCE from logits, non-saturating G), alternating `trainStep`, `train` with loss history, distribution-level `evaluate`. |
| `src/ascii.js` | ASCII density scatter with mode centres overlaid. |
| `src/cli.js` | Argument parsing + demo report (loss curve, metrics, scatter). |
| `src/index.js` | Public API re-exports. |

## Training step

One `trainStep(batch)` performs the classic alternating update:

1. **Discriminator step.** Sample real points and generate fake ones
   (treated as constants). Loss
   `L_D = 0.5 · (BCE(D(real), 1) + BCE(D(fake), 0))`.
   Gradients from the real and fake halves *accumulate* into the same
   layer gradient buffers before a single Adam step — this is why
   `MLP.backward` accumulates instead of overwriting, and why
   `zeroGrad()` is explicit.
2. **Generator step.** Fresh noise → fake points → discriminator.
   Loss `L_G = BCE(D(fake), 1)` (non-saturating). Backprop runs
   through the discriminator with `accumulateParams = false`, so D's
   weights receive no gradient from G's loss (a test asserts the
   discriminator gradient buffers stay exactly zero), then continues
   into the generator, which takes its own Adam step.

Losses are computed from logits as `softplus(logit) − y·logit`.
Materialising `sigmoid` and then `log` would overflow/underflow for
confident logits; the softplus form is finite for any finite logit
(also covered by a test at logit ±500).

## Determinism

A single `Random` (mulberry32) instance per `GAN` feeds weight
initialisation, real-batch sampling, and latent noise, in that order.
Same seed + same configuration ⇒ identical loss trajectory and
identical metrics (asserted in tests). This makes the numbers in the
README and `examples/sample-output.txt` exactly reproducible.

## Evaluation

`evaluate(n)` draws fresh generated and real samples and reports:

- generated mean/std vs the analytic mixture moments, as Euclidean
  error norms;
- mode coverage (modes with ≥ 5 samples within radius 0.75) and the
  raw per-mode counts;
- nearest-mode shares (mode-collapse guard);
- discriminator accuracy at logit threshold 0 (0.5 = fooled).

These are distribution-level metrics with analytic ground truth,
chosen because per-sample inspection cannot detect mode collapse.

## Complexity and performance

Plain nested-array matrix multiply: each step costs
`O(batch · (G + D) parameters)` multiply-adds — about
`64 · 2,595 ≈ 166k` per forward pass, times a small constant for the
four forward/backward passes per step. The default demo
(2,000 steps, batch 64, hidden 32) runs in a few seconds on one CPU
core. No typed-array or BLAS optimisation: readability wins at this
scale, and the CLI exposes `--hidden`, `--batch`, `--steps` for
anyone who wants to trade time for capacity.

## Testing strategy

`node --test` (built-in runner, no dependencies), 25 tests:

- **Numerical gradient checks** for the MLP, the discriminator loss,
  and the generator loss *through* the frozen discriminator
  (central differences, tolerance 1e-6).
- **Invariants**: frozen-D gradient buffers stay zero during G's
  step; BCE at logit 0 equals `ln 2`; extreme logits stay finite;
  shares sum to 1; collapsed samples score coverage 0.25.
- **Determinism**: same seed ⇒ identical losses; different seed ⇒
  different trajectory.
- **Learning**: D alone (G frozen) drives its loss below 0.1; after
  1,500 alternating steps the generator covers ≥ 3 of 4 modes with
  mean error < 0.35, std error < 0.4, and no mode above 60% share.
  Thresholds were set from real runs (the default configuration
  reaches coverage 1.00, mean error ≈ 0.08, std error ≈ 0.06), with
  margin for the shorter test schedule — not loosened to pass.

## Decisions and trade-offs

- **tanh hidden units** over ReLU: smooth everywhere, so gradient
  checks are exact and the 2D decision surface is well-behaved;
  saturation is managed by Xavier-scale init.
- **Latent dim 8** for a 2D output: over-complete noise makes it
  easier for different noise regions to claim different modes,
  reducing collapse pressure.
- **`lrG = 0.002 > lrD = 0.001`**: the generator gets the larger
  step so it can keep up with the discriminator; empirically this
  reaches coverage 1.00 for seeds 42, 7 and 123 at the default size.
- **No WGAN / gradient penalty**: kept vanilla on purpose; see
  `docs/RESEARCH.md` §5 for the extension path.
- **No persistence/checkpointing**: training is seconds long and
  deterministic, so a seed *is* the checkpoint.
