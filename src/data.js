'use strict';

/**
 * Target distribution: a mixture of isotropic 2D Gaussians whose means
 * sit on a ring. The default has 4 modes at radius 2 (cardinal points)
 * with per-mode std 0.30 — multimodal enough that mode collapse is
 * visible, small enough that a tiny MLP generator can cover it.
 *
 * Metrics here are deliberately distribution-level, not per-sample:
 * a GAN has no paired ground truth, so we compare moments (mean/std),
 * mode coverage, and nearest-mode assignment shares.
 */
function ringModes(count = 4, radius = 2) {
  const modes = [];
  for (let i = 0; i < count; i++) {
    const angle = (2 * Math.PI * i) / count;
    modes.push([radius * Math.cos(angle), radius * Math.sin(angle)]);
  }
  return modes;
}

class GaussianMixture2D {
  constructor({ modeCount = 4, radius = 2, std = 0.3 } = {}) {
    this.modes = ringModes(modeCount, radius);
    this.std = std;
    this.radius = radius;
  }

  /** Analytic mean of the mixture (symmetric ring -> origin). */
  trueMean() {
    const m = [0, 0];
    for (const mode of this.modes) {
      m[0] += mode[0] / this.modes.length;
      m[1] += mode[1] / this.modes.length;
    }
    return m;
  }

  /** Analytic per-axis std: sqrt(E[mode^2] + std^2) per axis. */
  trueStd() {
    const mean = this.trueMean();
    const out = [0, 0];
    for (let axis = 0; axis < 2; axis++) {
      let second = 0;
      for (const mode of this.modes) second += (mode[axis] * mode[axis]) / this.modes.length;
      out[axis] = Math.sqrt(second - mean[axis] * mean[axis] + this.std * this.std);
    }
    return out;
  }

  sample(rng, n) {
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const mode = this.modes[rng.int(this.modes.length)];
      out[i] = [mode[0] + rng.randn() * this.std, mode[1] + rng.randn() * this.std];
    }
    return out;
  }
}

function sampleMean(points) {
  const m = [0, 0];
  for (const p of points) {
    m[0] += p[0] / points.length;
    m[1] += p[1] / points.length;
  }
  return m;
}

function sampleStd(points) {
  const mean = sampleMean(points);
  const out = [0, 0];
  for (const p of points) {
    out[0] += (p[0] - mean[0]) ** 2 / points.length;
    out[1] += (p[1] - mean[1]) ** 2 / points.length;
  }
  return [Math.sqrt(out[0]), Math.sqrt(out[1])];
}

/**
 * Mode coverage: fraction of modes that have at least `minCount`
 * generated samples within `radius` of the mode centre. A collapsed
 * generator that only paints one mode scores 1/modeCount here even if
 * its samples look individually perfect.
 */
function modeCoverage(points, modes, radius = 0.75, minCount = 5) {
  let covered = 0;
  const counts = modes.map((mode) => {
    let c = 0;
    for (const p of points) {
      const dx = p[0] - mode[0];
      const dy = p[1] - mode[1];
      if (dx * dx + dy * dy <= radius * radius) c++;
    }
    return c;
  });
  for (const c of counts) if (c >= minCount) covered++;
  return { coverage: covered / modes.length, counts };
}

/** Share of samples whose nearest mode is each mode (sums to 1). */
function nearestModeShares(points, modes) {
  const counts = new Array(modes.length).fill(0);
  for (const p of points) {
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < modes.length; i++) {
      const dx = p[0] - modes[i][0];
      const dy = p[1] - modes[i][1];
      const d = dx * dx + dy * dy;
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    counts[best]++;
  }
  return counts.map((c) => c / points.length);
}

module.exports = {
  ringModes,
  GaussianMixture2D,
  sampleMean,
  sampleStd,
  modeCoverage,
  nearestModeShares,
};
