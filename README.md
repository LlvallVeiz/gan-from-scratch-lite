# GAN from Scratch (Lite)

A vanilla Generative Adversarial Network (Goodfellow et al., 2014)
implemented from scratch in pure Node.js — manual backpropagation,
hand-written Adam, zero dependencies. The generator learns to imitate
a 2D mixture of four Gaussians arranged on a ring, and the result is
judged with distribution-level metrics: moment match, mode coverage,
nearest-mode shares, and discriminator accuracy.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Summary

- **Generator** MLP `8 → 32 → 32 → 2` (1,410 parameters) maps Gaussian
  noise to 2D points; **discriminator** MLP `2 → 32 → 32 → 1`
  (1,185 parameters) outputs a real/fake logit. Hidden units are tanh,
  outputs are linear.
- **Losses**: binary cross-entropy computed from logits
  (`softplus(logit) − y·logit`), with the **non-saturating** generator
  loss `BCE(D(fake), 1)` so gradients stay strong while the
  discriminator is winning.
- **Optimizer**: Adam implemented by hand, `beta1 = 0.5` (the DCGAN
  recipe), `lrG = 0.002`, `lrD = 0.001`.
- **Target distribution**: 4 isotropic Gaussians (std 0.30) at
  `(2,0)`, `(0,2)`, `(-2,0)`, `(0,-2)` — multimodal, with analytic
  mean `(0, 0)` and per-axis std `≈ 1.446`, so every metric has
  ground truth.
- **Deterministic**: one seeded mulberry32 PRNG drives weight init,
  data sampling, and latent noise. Same seed ⇒ identical run.

Default run (seed 42, 2,000 steps, batch 64) reaches **mode coverage
1.00** (all four modes populated), generated mean error **0.0798**,
std error **0.0587**, and discriminator accuracy **0.5140** — close
to the 0.5 of a perfectly fooled discriminator. Both losses hover
near `ln 2 ≈ 0.693`, the theoretical equilibrium value.

## Background

A GAN pits two networks against each other: the discriminator learns
to tell real data from generated samples, and the generator learns to
produce samples the discriminator accepts. At the optimum of this
minimax game the generated distribution matches the data distribution
and the discriminator can do no better than chance. The interesting
engineering is in the dynamics — alternating updates, gradients
flowing through a frozen discriminator into the generator, vanishing
gradients when one player dominates, and *mode collapse*, where the
generator covers only part of the distribution while every individual
sample still looks plausible.

This repo keeps the problem 2D on purpose: the whole game becomes
visible in an ASCII scatter plot, the target's modes and moments are
known analytically, and training finishes in seconds on one CPU core
with no dependencies. Background, literature, and the reasoning
behind each choice are in [`docs/RESEARCH.md`](docs/RESEARCH.md);
architecture and trade-offs in [`docs/DESIGN.md`](docs/DESIGN.md).

## Project structure

```
gan-from-scratch-lite/
├── README.md
├── LICENSE                  # MIT
├── package.json             # no dependencies; npm test / npm run demo
├── docs/
│   ├── RESEARCH.md          # literature, formulation, references
│   └── DESIGN.md            # architecture, decisions, testing
├── src/
│   ├── prng.js              # mulberry32 PRNG + Box–Muller randn
│   ├── mlp.js               # MLP with manual backprop
│   ├── adam.js              # Adam optimizer
│   ├── data.js              # Gaussian-mixture target + metrics
│   ├── gan.js               # losses, alternating training, evaluate()
│   ├── ascii.js             # ASCII scatter plot
│   ├── cli.js               # command-line demo
│   └── index.js             # public API
├── examples/
│   ├── demo.js              # programmatic API example
│   └── sample-output.txt    # captured real CLI output (seed 42)
└── tests/
    ├── prng-mlp.test.js     # PRNG, MLP shapes, MLP gradcheck, Adam
    ├── data-metrics.test.js # mixture moments, coverage, shares, ASCII
    └── gan.test.js          # BCE, G/D gradchecks, determinism, learning
```

## How to run

Requires Node.js ≥ 18. No install step (zero dependencies).

```bash
# Train and print loss curve, metrics, ASCII scatter
node src/cli.js
# or: npm run demo

# Options (all optional)
node src/cli.js --seed 7 --steps 3000 --batch 128 --modes 8 \
                --hidden 64 --latent 8 --lr-g 0.002 --lr-d 0.001 --samples 2000

# Programmatic example (before/after training via the API)
node examples/demo.js

# Tests (25 tests, built-in node:test runner)
node --test
# or: npm test
```

Library use:

```js
const { GAN } = require('./src/index');

const gan = new GAN({ seed: 42, latentDim: 8, hidden: 32, modeCount: 4 });
const history = gan.train(2000, 64, 200);   // [{step, lossD, lossG}, ...]
const ev = gan.evaluate(2000);
console.log(ev.coverage, ev.meanError, ev.stdError, ev.discriminatorAccuracy);
const samples = gan.generate(100);          // [[x, y], ...]
```

## Example output (real run, seed 42)

Captured from `node src/cli.js` with default settings; the full
capture, including the ASCII scatter, is in
[`examples/sample-output.txt`](examples/sample-output.txt).

```
GAN from scratch (pure Node.js, manual backprop)
seed=42 steps=2000 batch=64 modes=4 latent=8 hidden=32 lrG=0.002 lrD=0.001
parameters: generator=1410 discriminator=1185

step    lossD    lossG
 200    0.6912   0.6966
 400    0.6906   0.6972
 600    0.6879   0.7038
 800    0.6912   0.6981
1000    0.6930   0.6969
1200    0.6930   0.6961
1400    0.6938   0.6967
1600    0.6941   0.6950
1800    0.6941   0.6935
2000    0.6946   0.6958

generated mean  = (-0.0791, -0.0108)  target (-0.0000, 0.0000)  |error| = 0.0798
generated std   = (1.4461, 1.5044)  target (1.4457, 1.4457)  |error| = 0.0587
mode coverage   = 1.00  (counts within r=0.75: 396, 463, 483, 489)
nearest-mode shares = 0.228, 0.243, 0.253, 0.276
discriminator accuracy = 0.5140  (0.5 = perfectly fooled)
```

The generated samples form four clusters centred on the true modes
(`O` in the ASCII scatter in `examples/sample-output.txt`), with
nearest-mode shares between 0.228 and 0.276 — no mode is dropped or
dominant. The losses staying near `ln 2 ≈ 0.693` is the equilibrium
signature: the discriminator alone can drive its loss below 0.1
against a frozen generator (proven in the tests), so a flat curve
here means the generator is genuinely keeping up.

Robustness check from real runs at the default size
(hidden 32, batch 64, 2,000 steps): seeds 42, 7 and 123 all reach
coverage 1.00, with mean error 0.080–0.158, std error 0.059–0.096,
and discriminator accuracy 0.493–0.514.

## Design decisions

- **Non-saturating generator loss** instead of the original minimax
  `log(1 − D(G(z)))`: same fixed point, far stronger gradients early
  in training (as suggested in the original paper).
- **BCE from logits** via softplus: finite for any finite logit, no
  `log(0)` blow-ups.
- **Gradient accumulation in the MLP**: the discriminator's real and
  fake loss halves sum into one gradient before a single Adam step;
  the generator step backpropagates through the discriminator with
  parameter gradients disabled, so D is truly frozen during G's
  update (asserted in tests).
- **tanh hidden units + Xavier init**: smooth activations make
  numerical gradient checks exact; the init scale keeps units out of
  saturation.
- **Adam `beta1 = 0.5`, `lrG > lrD`**: DCGAN's recipe for the
  non-stationary game; the generator gets the larger step so it can
  keep pace.
- **Distribution-level metrics with analytic ground truth** (moment
  match, coverage, shares) instead of eyeballing samples — the only
  way to detect mode collapse.
- **One seeded PRNG for everything**: a seed is a complete,
  reproducible checkpoint; no model files needed.

## Limitations

- **2D toy distribution only.** No images, no convolutions, no
  conditioning — this is the vanilla formulation made visible, not a
  production generative model.
- **Plain nested-array math.** Readable, but `O(batch · parameters)`
  with a large constant; bigger `--hidden`/`--steps` values get slow
  quickly. No typed arrays, GPU, or parallelism.
- **Vanilla GAN pathologies are mitigated, not solved.** Mode
  collapse and oscillation can still appear with other
  hyperparameters or more modes (try `--modes 8`); there is no
  Wasserstein critic, gradient penalty, label smoothing, or
  minibatch discrimination (see `docs/RESEARCH.md` §5).
- **Metrics are necessary, not sufficient.** Matching mean/std and
  covering all modes does not prove the full distribution matches —
  e.g. within-mode shape is only checked visually via the scatter.
- **No persistence.** Trained weights are not saved; retraining from
  the seed is the intended workflow.

## Tests

25 tests with the built-in `node:test` runner (`node --test`),
including numerical gradient checks for the MLP, the discriminator
loss, and the generator loss through the frozen discriminator;
determinism checks; mode-collapse metric checks; and an end-to-end
learning test (coverage ≥ 0.75, mean error < 0.35, std error < 0.4
after 1,500 steps — thresholds set from real runs, which reach
coverage 1.00 at the default schedule).

## References

Full discussion in [`docs/RESEARCH.md`](docs/RESEARCH.md).

1. Goodfellow, I. J., et al. (2014). *Generative Adversarial Nets.* NeurIPS 2014. https://arxiv.org/abs/1406.2661
2. Radford, A., Metz, L., & Chintala, S. (2015). *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.* ICLR 2016. https://arxiv.org/abs/1511.06434
3. Arjovsky, M., Chintala, S., & Bottou, L. (2017). *Wasserstein GAN.* ICML 2017. https://arxiv.org/abs/1701.07875
4. Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic Optimization.* ICLR 2015. https://arxiv.org/abs/1412.6980

## License

MIT — see [`LICENSE`](LICENSE).
