'use strict';

/**
 * Deterministic PRNG (mulberry32) + Gaussian sampling (Box-Muller).
 * A seeded generator makes every training run in this repo reproducible:
 * same seed -> same weight init, same batches, same final metrics.
 */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Random {
  constructor(seed = 42) {
    this.next = mulberry32(seed);
    this.spare = null;
  }

  uniform() {
    return this.next();
  }

  /** Integer in [0, n). */
  int(n) {
    return Math.floor(this.next() * n);
  }

  /** Standard normal via Box-Muller, caching the spare value. */
  randn() {
    if (this.spare !== null) {
      const v = this.spare;
      this.spare = null;
      return v;
    }
    let u = 0;
    let v = 0;
    let s = 0;
    do {
      u = this.next() * 2 - 1;
      v = this.next() * 2 - 1;
      s = u * u + v * v;
    } while (s >= 1 || s === 0);
    const mul = Math.sqrt((-2 * Math.log(s)) / s);
    this.spare = v * mul;
    return u * mul;
  }

  /** Matrix of shape [rows][cols] filled with N(0, scale^2). */
  randnMatrix(rows, cols, scale = 1) {
    const out = new Array(rows);
    for (let i = 0; i < rows; i++) {
      out[i] = new Array(cols);
      for (let j = 0; j < cols; j++) out[i][j] = this.randn() * scale;
    }
    return out;
  }
}

module.exports = { mulberry32, Random };
