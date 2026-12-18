# Research Notes — GAN from Scratch (Lite)

Why this project is shaped the way it is, and the literature behind
each choice. This is a study implementation: the goal is to expose the
mechanics of adversarial training (alternating updates, gradients
flowing through a frozen discriminator, equilibrium losses, mode
coverage), not to compete with modern generative models.

## 1. The original GAN formulation

Goodfellow et al. (2014) frame generative modelling as a two-player
minimax game. A generator `G` maps noise `z ~ N(0, I)` to samples,
and a discriminator `D` outputs the probability that a sample came
from the data distribution:

```
min_G max_D  E[log D(x)] + E[log(1 - D(G(z)))]
```

With unlimited capacity and optimal play, `D` converges to
`p_data / (p_data + p_g)` and the generator minimises the
Jensen–Shannon divergence between the two distributions. At the
global optimum `p_g = p_data` and `D(x) = 0.5` everywhere — the
discriminator is perfectly fooled, and both losses sit at `ln 2 ≈
0.693`. That is exactly the regime the demo's loss curve hovers in
(`lossD ≈ 0.688–0.695`, `lossG ≈ 0.694–0.704`): a flat loss near
`ln 2` is the signature of equilibrium here, not of a broken model.
The test suite separately proves the discriminator *can* drive its
loss below 0.1 when the generator is frozen, so the flat curve really
means the generator is keeping up.

## 2. Non-saturating generator loss

The paper itself notes that early in training, when `D` easily
rejects generated samples, `log(1 - D(G(z)))` saturates and gives `G`
almost no gradient. The practical fix — used here — is to maximise
`log D(G(z))` instead, i.e. binary cross-entropy of `D(fake)` against
label 1. Same fixed point, much stronger gradients when `G` is losing.
All losses are computed from logits via `softplus(logit) - y·logit`,
never `log(sigmoid(·))`, so extreme logits cannot produce `log(0)`.

## 3. Optimizer and architecture lessons from DCGAN

Radford, Metz & Chintala (2015) turned GAN training from folklore
into a recipe for convolutional image models. Two of their findings
transfer directly to this MLP version and are adopted here:

- **Adam with `beta1 = 0.5`** (instead of the usual 0.9) and a small
  learning rate — the non-stationary game punishes long gradient
  memory. We use `lrG = 0.002`, `lrD = 0.001`.
- **Bounded hidden activations** (tanh here; LeakyReLU/ReLU in
  DCGAN) with a linear output layer for the generator coordinates and
  the discriminator logit.

Weight initialisation uses the Xavier/Glorot scale
`sqrt(2 / (fanIn + fanOut))` (Glorot & Bengio, 2010) so tanh units
start out of saturation. Adam itself is implemented by hand following
Kingma & Ba (2014), including bias correction.

## 4. Mode collapse and why coverage is measured

The best-known GAN failure mode is *mode collapse*: the generator
finds one output the discriminator likes and produces near-copies of
it, ignoring the rest of the distribution (discussed extensively by
Salimans et al., 2016). Per-sample quality cannot detect this — every
sample looks fine — so this project measures distribution-level
quantities instead:

- **Mode coverage**: fraction of the 4 ring modes with at least 5 of
  2000 generated samples within radius 0.75 of the mode centre. A
  fully collapsed generator scores 0.25.
- **Nearest-mode shares**: what fraction of samples belongs to each
  mode (ideal ≈ 0.25 each).
- **Moment match**: generated mean/std vs the analytic mixture
  moments (mean `(0, 0)`, std `≈ 1.446` per axis).
- **Discriminator accuracy** on fresh real vs generated samples
  (0.5 = perfectly fooled).

The 2D Gaussian-mixture target is chosen precisely because its modes
and moments are known analytically, so these metrics have ground
truth — something image benchmarks cannot offer.

## 5. What is deliberately not implemented

- **Wasserstein GAN** (Arjovsky, Chintala & Bottou, 2017) replaces
  the JS divergence with the Earth-mover distance, giving a critic
  loss that correlates with sample quality and mitigates vanishing
  gradients. It is the natural next step from this codebase: the
  discriminator head and loss are isolated in `src/gan.js`, so
  swapping BCE for a Wasserstein critic (plus weight clipping or a
  gradient penalty) is a contained change. It is left out here to
  keep the vanilla formulation — the one every later variant reacts
  to — fully visible.
- **Convolutional generators/discriminators** (DCGAN) and image data:
  out of scope for a zero-dependency, CPU-only teaching repo.
- **Minibatch discrimination, feature matching, label smoothing**
  (Salimans et al., 2016): unnecessary at this scale; coverage is
  already 1.00 across the seeds tried (42, 7, 123).

## References

1. Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). *Generative Adversarial Nets.* Advances in Neural Information Processing Systems 27 (NeurIPS 2014). https://arxiv.org/abs/1406.2661
2. Radford, A., Metz, L., & Chintala, S. (2015). *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.* ICLR 2016. https://arxiv.org/abs/1511.06434
3. Arjovsky, M., Chintala, S., & Bottou, L. (2017). *Wasserstein GAN.* Proceedings of the 34th International Conference on Machine Learning (ICML 2017). https://arxiv.org/abs/1701.07875
4. Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic Optimization.* ICLR 2015. https://arxiv.org/abs/1412.6980
5. Salimans, T., Goodfellow, I., Zaremba, W., Cheung, V., Radford, A., & Chen, X. (2016). *Improved Techniques for Training GANs.* NeurIPS 2016. https://arxiv.org/abs/1606.03498
6. Glorot, X., & Bengio, Y. (2010). *Understanding the Difficulty of Training Deep Feedforward Neural Networks.* Proceedings of the 13th International Conference on Artificial Intelligence and Statistics (AISTATS 2010). http://proceedings.mlr.press/v9/glorot10a.html
