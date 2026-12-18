'use strict';

const { Random } = require('./prng');
const { MLP } = require('./mlp');
const { Adam } = require('./adam');
const { GaussianMixture2D, sampleMean, sampleStd, modeCoverage, nearestModeShares } = require('./data');

/** Numerically stable sigmoid. */
function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

/** softplus(x) = log(1 + e^x), stable for large |x|. */
function softplus(x) {
  if (x > 30) return x;
  if (x < -30) return Math.exp(x);
  return Math.log1p(Math.exp(x));
}

/**
 * Binary cross-entropy from a logit, for label y in {0, 1}:
 *   BCE = softplus(logit) - y * logit
 * Working with logits (never materialising log(sigmoid)) avoids the
 * log(0) blow-ups that plague naive implementations early in training.
 */
function bceWithLogits(logit, y) {
  return softplus(logit) - y * logit;
}

/**
 * A vanilla GAN (Goodfellow et al., 2014) for 2D points.
 *
 * Generator:     noise (latentDim) -> hidden -> hidden -> 2D point
 * Discriminator: 2D point -> hidden -> hidden -> 1 logit
 *
 * Losses (means over the batch):
 *   L_D = 0.5 * ( BCE(D(real), 1) + BCE(D(fake), 0) )
 *   L_G = BCE(D(fake), 1)          <- non-saturating variant
 *
 * The non-saturating generator loss is the practical fix suggested in
 * the original paper: the minimax form log(1 - D(G(z))) has vanishing
 * gradients exactly when D is confident, i.e. when G needs signal most.
 */
class GAN {
  constructor({
    seed = 42,
    latentDim = 8,
    hidden = 32,
    modeCount = 4,
    radius = 2,
    modeStd = 0.3,
    lrG = 0.002,
    lrD = 0.001,
  } = {}) {
    this.rng = new Random(seed);
    this.latentDim = latentDim;
    this.data = new GaussianMixture2D({ modeCount, radius, std: modeStd });
    this.generator = new MLP([latentDim, hidden, hidden, 2], this.rng);
    this.discriminator = new MLP([2, hidden, hidden, 1], this.rng);
    this.optG = new Adam(this.generator.layers, { lr: lrG, beta1: 0.5 });
    this.optD = new Adam(this.discriminator.layers, { lr: lrD, beta1: 0.5 });
    this.stepCount = 0;
  }

  sampleNoise(n) {
    return this.rng.randnMatrix(n, this.latentDim, 1);
  }

  generate(n) {
    return this.generator.forward(this.sampleNoise(n)).output;
  }

  /** Discriminator logits for a batch of points. */
  discriminate(points) {
    return this.discriminator.forward(points).output.map((row) => row[0]);
  }

  /**
   * Discriminator loss + gradient accumulation for one batch.
   * fake points are treated as constants (no gradient into G here).
   * Returns the scalar loss; gradients sit in discriminator layers.
   */
  discriminatorLossAndGrad(real, fake) {
    const batch = real.length;
    const realFwd = this.discriminator.forward(real);
    const fakeFwd = this.discriminator.forward(fake);
    let loss = 0;
    const gradReal = realFwd.output.map(([logit]) => {
      loss += 0.5 * bceWithLogits(logit, 1) / batch;
      return [0.5 * (sigmoid(logit) - 1) / batch];
    });
    const gradFake = fakeFwd.output.map(([logit]) => {
      loss += 0.5 * bceWithLogits(logit, 0) / batch;
      return [0.5 * sigmoid(logit) / batch];
    });
    this.discriminator.backward(realFwd.cache, gradReal);
    this.discriminator.backward(fakeFwd.cache, gradFake);
    return loss;
  }

  /**
   * Generator loss + gradient accumulation for one noise batch.
   * Backpropagates through the discriminator without touching its
   * parameter gradients (accumulateParams = false), then into G.
   */
  generatorLossAndGrad(noise) {
    const batch = noise.length;
    const genFwd = this.generator.forward(noise);
    const discFwd = this.discriminator.forward(genFwd.output);
    let loss = 0;
    const gradLogits = discFwd.output.map(([logit]) => {
      loss += bceWithLogits(logit, 1) / batch;
      return [(sigmoid(logit) - 1) / batch];
    });
    const gradFake = this.discriminator.backward(discFwd.cache, gradLogits, false);
    this.generator.backward(genFwd.cache, gradFake);
    return loss;
  }

  /** One alternating update: D step, then G step. Returns both losses. */
  trainStep(batchSize = 128) {
    const real = this.data.sample(this.rng, batchSize);
    const fake = this.generate(batchSize);
    this.discriminator.zeroGrad();
    const lossD = this.discriminatorLossAndGrad(real, fake);
    this.optD.step();

    this.generator.zeroGrad();
    const lossG = this.generatorLossAndGrad(this.sampleNoise(batchSize));
    this.optG.step();

    this.stepCount++;
    return { lossD, lossG };
  }

  /**
   * Train for `steps` alternating updates, recording a loss curve
   * (window-averaged every `logEvery` steps) for reporting.
   */
  train(steps = 3000, batchSize = 128, logEvery = 250) {
    const history = [];
    let sumD = 0;
    let sumG = 0;
    let count = 0;
    for (let s = 1; s <= steps; s++) {
      const { lossD, lossG } = this.trainStep(batchSize);
      sumD += lossD;
      sumG += lossG;
      count++;
      if (s % logEvery === 0 || s === steps) {
        history.push({ step: this.stepCount, lossD: sumD / count, lossG: sumG / count });
        sumD = 0;
        sumG = 0;
        count = 0;
      }
    }
    return history;
  }

  /**
   * Distribution-level evaluation on fresh samples:
   * moment match vs the analytic target, mode coverage, nearest-mode
   * shares, and discriminator accuracy (real vs generated, logit > 0).
   */
  evaluate(n = 2000) {
    const fake = this.generate(n);
    const real = this.data.sample(this.rng, n);
    const mean = sampleMean(fake);
    const std = sampleStd(fake);
    const trueMean = this.data.trueMean();
    const trueStd = this.data.trueStd();
    const { coverage, counts } = modeCoverage(fake, this.data.modes);
    const shares = nearestModeShares(fake, this.data.modes);
    const realLogits = this.discriminate(real);
    const fakeLogits = this.discriminate(fake);
    let correct = 0;
    for (const l of realLogits) if (l > 0) correct++;
    for (const l of fakeLogits) if (l <= 0) correct++;
    return {
      mean,
      std,
      trueMean,
      trueStd,
      meanError: Math.hypot(mean[0] - trueMean[0], mean[1] - trueMean[1]),
      stdError: Math.hypot(std[0] - trueStd[0], std[1] - trueStd[1]),
      coverage,
      modeCounts: counts,
      modeShares: shares,
      discriminatorAccuracy: correct / (2 * n),
      samples: fake,
    };
  }
}

module.exports = { GAN, sigmoid, softplus, bceWithLogits };
