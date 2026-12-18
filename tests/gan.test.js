'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { GAN, sigmoid, softplus, bceWithLogits } = require('../src/gan');

test('sigmoid, softplus and BCE hit known values and stay finite', () => {
  assert.equal(sigmoid(0), 0.5);
  assert.ok(Math.abs(sigmoid(2) - 0.880797) < 1e-6);
  assert.ok(Math.abs(softplus(0) - Math.LN2) < 1e-12);
  // BCE at logit 0 is ln(2) for either label — the equilibrium loss.
  assert.ok(Math.abs(bceWithLogits(0, 1) - Math.LN2) < 1e-12);
  assert.ok(Math.abs(bceWithLogits(0, 0) - Math.LN2) < 1e-12);
  // Extreme logits must not overflow to NaN/Infinity.
  assert.ok(Number.isFinite(bceWithLogits(500, 0)));
  assert.ok(Number.isFinite(bceWithLogits(-500, 1)));
  assert.ok(bceWithLogits(500, 1) < 1e-9);
});

test('generator maps noise to 2D points, discriminator to one logit', () => {
  const gan = new GAN({ seed: 42, latentDim: 8, hidden: 32 });
  const fake = gan.generate(10);
  assert.equal(fake.length, 10);
  assert.equal(fake[0].length, 2);
  const logits = gan.discriminate(fake);
  assert.equal(logits.length, 10);
  assert.ok(logits.every((l) => Number.isFinite(l)));
});

test('discriminator loss gradient matches numerical gradient', () => {
  const gan = new GAN({ seed: 5, latentDim: 4, hidden: 16 });
  const real = gan.data.sample(gan.rng, 8);
  const fake = gan.generate(8);
  const lossOf = () => {
    gan.discriminator.zeroGrad();
    return gan.discriminatorLossAndGrad(real, fake);
  };
  lossOf();
  const layer = gan.discriminator.layers[1];
  const [i, j] = [3, 5];
  const analytic = layer.gradW[i][j];
  const original = layer.W[i][j];
  const eps = 1e-5;
  layer.W[i][j] = original + eps;
  const plus = lossOf();
  layer.W[i][j] = original - eps;
  const minus = lossOf();
  layer.W[i][j] = original;
  const numeric = (plus - minus) / (2 * eps);
  assert.ok(
    Math.abs(analytic - numeric) < 1e-6,
    `analytic=${analytic} numeric=${numeric}`
  );
});

test('generator loss gradient (through frozen D) matches numerical gradient', () => {
  const gan = new GAN({ seed: 5, latentDim: 4, hidden: 16 });
  const noise = gan.sampleNoise(8);
  const lossOf = () => {
    gan.generator.zeroGrad();
    return gan.generatorLossAndGrad(noise);
  };
  lossOf();
  const layer = gan.generator.layers[2]; // output layer
  const [i, j] = [2, 1];
  const analytic = layer.gradW[i][j];
  const original = layer.W[i][j];
  const eps = 1e-5;
  layer.W[i][j] = original + eps;
  const plus = lossOf();
  layer.W[i][j] = original - eps;
  const minus = lossOf();
  layer.W[i][j] = original;
  const numeric = (plus - minus) / (2 * eps);
  assert.ok(
    Math.abs(analytic - numeric) < 1e-6,
    `analytic=${analytic} numeric=${numeric}`
  );
});

test('generator step does not accumulate discriminator gradients', () => {
  const gan = new GAN({ seed: 5, latentDim: 4, hidden: 16 });
  gan.discriminator.zeroGrad();
  gan.generator.zeroGrad();
  gan.generatorLossAndGrad(gan.sampleNoise(8));
  for (const layer of gan.discriminator.layers) {
    for (const row of layer.gradW) for (const g of row) assert.equal(g, 0);
    for (const g of layer.gradb) assert.equal(g, 0);
  }
  // ...while the generator itself does receive gradient.
  let gradNorm = 0;
  for (const layer of gan.generator.layers) {
    for (const row of layer.gradW) for (const g of row) gradNorm += g * g;
  }
  assert.ok(gradNorm > 0);
});

test('training is deterministic: same seed, same losses', () => {
  const a = new GAN({ seed: 42, hidden: 32 });
  const b = new GAN({ seed: 42, hidden: 32 });
  for (let s = 0; s < 5; s++) {
    const la = a.trainStep(32);
    const lb = b.trainStep(32);
    assert.equal(la.lossD, lb.lossD);
    assert.equal(la.lossG, lb.lossG);
  }
});

test('different seeds give different training trajectories', () => {
  const a = new GAN({ seed: 42, hidden: 32 });
  const b = new GAN({ seed: 43, hidden: 32 });
  assert.notEqual(a.trainStep(32).lossD, b.trainStep(32).lossD);
});

test('discriminator alone learns to separate real from untrained fake', () => {
  const gan = new GAN({ seed: 42, hidden: 32 });
  let loss = Infinity;
  for (let s = 0; s < 500; s++) {
    const real = gan.data.sample(gan.rng, 64);
    const fake = gan.generate(64);
    gan.discriminator.zeroGrad();
    loss = gan.discriminatorLossAndGrad(real, fake);
    gan.optD.step();
  }
  assert.ok(loss < 0.1, `lossD after D-only training=${loss}`);
});

test('short training covers the modes and matches target moments', () => {
  const gan = new GAN({ seed: 42, hidden: 32 });
  const before = gan.evaluate(2000);
  const history = gan.train(1500, 64, 500);
  const after = gan.evaluate(2000);

  // Loss curve is recorded and finite.
  assert.equal(history.length, 3);
  for (const h of history) {
    assert.ok(Number.isFinite(h.lossD) && Number.isFinite(h.lossG));
  }
  // The untrained generator is a blob near the origin: std far too small.
  assert.ok(before.stdError > 0.8, `before stdError=${before.stdError}`);
  // After training it must actually cover at least 3 of the 4 modes...
  assert.ok(after.coverage >= 0.75, `coverage=${after.coverage} counts=${after.modeCounts}`);
  // ...with moments close to the analytic target (mean 0, std ~1.446).
  assert.ok(after.meanError < 0.35, `meanError=${after.meanError}`);
  assert.ok(after.stdError < 0.4, `stdError=${after.stdError}`);
  // No single mode may swallow almost everything (mode collapse guard).
  assert.ok(Math.max(...after.modeShares) < 0.6, `shares=${after.modeShares}`);
});

test('evaluate reports a discriminator accuracy in [0, 1]', () => {
  const gan = new GAN({ seed: 42, hidden: 32 });
  const ev = gan.evaluate(500);
  assert.ok(ev.discriminatorAccuracy >= 0 && ev.discriminatorAccuracy <= 1);
  assert.equal(ev.modeCounts.length, 4);
  assert.equal(ev.samples.length, 500);
});
