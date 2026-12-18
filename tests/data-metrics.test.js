'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { Random } = require('../src/prng');
const {
  ringModes,
  GaussianMixture2D,
  sampleMean,
  sampleStd,
  modeCoverage,
  nearestModeShares,
} = require('../src/data');
const { asciiScatter } = require('../src/ascii');

test('ring modes sit on the circle at cardinal points', () => {
  const modes = ringModes(4, 2);
  assert.equal(modes.length, 4);
  const expected = [[2, 0], [0, 2], [-2, 0], [0, -2]];
  modes.forEach((mode, i) => {
    assert.ok(Math.abs(mode[0] - expected[i][0]) < 1e-12);
    assert.ok(Math.abs(mode[1] - expected[i][1]) < 1e-12);
  });
});

test('analytic mixture mean is the origin and std matches the formula', () => {
  const data = new GaussianMixture2D({ modeCount: 4, radius: 2, std: 0.3 });
  const mean = data.trueMean();
  assert.ok(Math.abs(mean[0]) < 1e-12 && Math.abs(mean[1]) < 1e-12);
  // Per axis: E[mode^2] = (4+0+4+0)/4 = 2, so std = sqrt(2 + 0.09)
  const std = data.trueStd();
  assert.ok(Math.abs(std[0] - Math.sqrt(2.09)) < 1e-12);
  assert.ok(Math.abs(std[1] - Math.sqrt(2.09)) < 1e-12);
});

test('sampled moments approximate the analytic moments', () => {
  const data = new GaussianMixture2D({ modeCount: 4, radius: 2, std: 0.3 });
  const points = data.sample(new Random(123), 20000);
  assert.equal(points.length, 20000);
  assert.equal(points[0].length, 2);
  const mean = sampleMean(points);
  const std = sampleStd(points);
  assert.ok(Math.abs(mean[0]) < 0.05 && Math.abs(mean[1]) < 0.05, `mean=${mean}`);
  assert.ok(Math.abs(std[0] - Math.sqrt(2.09)) < 0.05, `std=${std}`);
  assert.ok(Math.abs(std[1] - Math.sqrt(2.09)) < 0.05, `std=${std}`);
});

test('mode coverage is 1 for points at every mode and 0.25 when collapsed', () => {
  const modes = ringModes(4, 2);
  const spread = [];
  for (const mode of modes) for (let i = 0; i < 10; i++) spread.push(mode.slice());
  assert.equal(modeCoverage(spread, modes).coverage, 1);

  const collapsed = Array.from({ length: 40 }, () => modes[0].slice());
  const result = modeCoverage(collapsed, modes);
  assert.equal(result.coverage, 0.25);
  assert.deepEqual(result.counts, [40, 0, 0, 0]);
});

test('mode coverage respects the minCount threshold', () => {
  const modes = ringModes(4, 2);
  const few = modes.map((m) => m.slice()); // exactly 1 point per mode
  assert.equal(modeCoverage(few, modes, 0.75, 5).coverage, 0);
  assert.equal(modeCoverage(few, modes, 0.75, 1).coverage, 1);
});

test('nearest-mode shares sum to 1 and reflect the assignment', () => {
  const modes = ringModes(4, 2);
  const points = [
    ...Array.from({ length: 30 }, () => [2, 0]),
    ...Array.from({ length: 10 }, () => [0, 2]),
  ];
  const shares = nearestModeShares(points, modes);
  assert.ok(Math.abs(shares.reduce((a, b) => a + b, 0) - 1) < 1e-12);
  assert.equal(shares[0], 0.75);
  assert.equal(shares[1], 0.25);
  assert.equal(shares[2], 0);
});

test('ascii scatter has the requested dimensions and marks modes', () => {
  const modes = ringModes(4, 2);
  const points = modes.flatMap((m) => Array.from({ length: 20 }, () => m.slice()));
  const art = asciiScatter(points, modes, { width: 41, height: 15, range: 3.2 });
  const lines = art.split('\n');
  assert.equal(lines.length, 15);
  for (const line of lines) assert.equal(line.length, 41);
  assert.equal((art.match(/O/g) || []).length, 4);
});
