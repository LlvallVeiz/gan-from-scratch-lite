'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { Random, mulberry32 } = require('../src/prng');
const { MLP } = require('../src/mlp');
const { Adam } = require('../src/adam');

test('mulberry32 is deterministic for the same seed', () => {
  const a = mulberry32(42);
  const b = mulberry32(42);
  const seqA = Array.from({ length: 100 }, () => a());
  const seqB = Array.from({ length: 100 }, () => b());
  assert.deepEqual(seqA, seqB);
});

test('mulberry32 differs across seeds and stays in [0, 1)', () => {
  const a = mulberry32(1);
  const b = mulberry32(2);
  let differ = false;
  for (let i = 0; i < 100; i++) {
    const va = a();
    const vb = b();
    assert.ok(va >= 0 && va < 1);
    if (va !== vb) differ = true;
  }
  assert.ok(differ);
});

test('randn has approximately zero mean and unit std', () => {
  const rng = new Random(7);
  const n = 20000;
  let mean = 0;
  let sq = 0;
  for (let i = 0; i < n; i++) {
    const v = rng.randn();
    mean += v / n;
    sq += (v * v) / n;
  }
  const std = Math.sqrt(sq - mean * mean);
  assert.ok(Math.abs(mean) < 0.03, `mean=${mean}`);
  assert.ok(Math.abs(std - 1) < 0.03, `std=${std}`);
});

test('MLP forward returns the requested output shape', () => {
  const mlp = new MLP([8, 16, 16, 2], new Random(42));
  const X = new Random(1).randnMatrix(5, 8);
  const { output } = mlp.forward(X);
  assert.equal(output.length, 5);
  assert.equal(output[0].length, 2);
  assert.equal(mlp.inputSize, 8);
  assert.equal(mlp.outputSize, 2);
});

test('MLP parameter count matches hand calculation', () => {
  // [8,16,16,2]: 8*16+16 + 16*16+16 + 16*2+2 = 144 + 272 + 34 = 450
  const mlp = new MLP([8, 16, 16, 2], new Random(42));
  assert.equal(mlp.parameterCount(), 450);
});

test('MLP init is deterministic given the same seed', () => {
  const a = new MLP([4, 8, 2], new Random(99));
  const b = new MLP([4, 8, 2], new Random(99));
  assert.deepEqual(a.layers[0].W, b.layers[0].W);
  assert.deepEqual(a.layers[1].W, b.layers[1].W);
});

test('MLP backward matches numerical gradients (gradcheck)', () => {
  const rng = new Random(3);
  const mlp = new MLP([3, 5, 2], rng);
  const X = rng.randnMatrix(4, 3);
  const weights = [0.7, -1.3];
  // Scalar loss L = sum over batch of weights . output
  const lossOf = () => {
    const { output } = mlp.forward(X);
    let loss = 0;
    for (const row of output) loss += weights[0] * row[0] + weights[1] * row[1];
    return loss;
  };
  mlp.zeroGrad();
  const { cache } = mlp.forward(X);
  const gradOut = X.map(() => weights.slice());
  const gradInput = mlp.backward(cache, gradOut);
  assert.equal(gradInput.length, 4);
  assert.equal(gradInput[0].length, 3);

  const eps = 1e-5;
  const checks = [
    { layer: 0, i: 1, j: 2 },
    { layer: 0, i: 2, j: 4 },
    { layer: 1, i: 3, j: 0 },
    { layer: 1, i: 0, j: 1 },
  ];
  for (const { layer, i, j } of checks) {
    const analytic = mlp.layers[layer].gradW[i][j];
    const original = mlp.layers[layer].W[i][j];
    mlp.layers[layer].W[i][j] = original + eps;
    const plus = lossOf();
    mlp.layers[layer].W[i][j] = original - eps;
    const minus = lossOf();
    mlp.layers[layer].W[i][j] = original;
    const numeric = (plus - minus) / (2 * eps);
    assert.ok(
      Math.abs(analytic - numeric) < 1e-6,
      `layer ${layer} W[${i}][${j}]: analytic=${analytic} numeric=${numeric}`
    );
  }
});

test('Adam moves parameters against the gradient and shrinks a quadratic', () => {
  // Single "layer" shaped like an MLP layer: loss = 0.5 * (w - 3)^2
  const layer = { W: [[0]], b: [0], gradW: [[0]], gradb: [0] };
  const opt = new Adam([layer], { lr: 0.1, beta1: 0.9 });
  for (let s = 0; s < 200; s++) {
    layer.gradW[0][0] = layer.W[0][0] - 3;
    layer.gradb[0] = 0;
    opt.step();
  }
  assert.ok(Math.abs(layer.W[0][0] - 3) < 0.05, `w=${layer.W[0][0]}`);
});
