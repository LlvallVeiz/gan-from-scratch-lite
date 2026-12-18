'use strict';

/**
 * Adam optimizer (Kingma & Ba, 2014) implemented by hand over the
 * layer objects of an MLP. State (first/second moment estimates) is
 * kept in arrays with exactly the same shape as W and b.
 *
 * beta1 = 0.5 is the value recommended for GAN training in the DCGAN
 * paper (Radford et al., 2015); it makes the optimizer react faster
 * to the non-stationary gradients of the minimax game.
 */
class Adam {
  constructor(layers, { lr = 0.001, beta1 = 0.5, beta2 = 0.999, eps = 1e-8 } = {}) {
    this.layers = layers;
    this.lr = lr;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.eps = eps;
    this.t = 0;
    this.state = layers.map((layer) => ({
      mW: layer.W.map((row) => row.map(() => 0)),
      vW: layer.W.map((row) => row.map(() => 0)),
      mb: layer.b.map(() => 0),
      vb: layer.b.map(() => 0),
    }));
  }

  step() {
    this.t += 1;
    const { lr, beta1, beta2, eps } = this;
    const biasCorr1 = 1 - Math.pow(beta1, this.t);
    const biasCorr2 = 1 - Math.pow(beta2, this.t);
    for (let l = 0; l < this.layers.length; l++) {
      const layer = this.layers[l];
      const s = this.state[l];
      for (let i = 0; i < layer.W.length; i++) {
        for (let j = 0; j < layer.W[i].length; j++) {
          const g = layer.gradW[i][j];
          s.mW[i][j] = beta1 * s.mW[i][j] + (1 - beta1) * g;
          s.vW[i][j] = beta2 * s.vW[i][j] + (1 - beta2) * g * g;
          const mHat = s.mW[i][j] / biasCorr1;
          const vHat = s.vW[i][j] / biasCorr2;
          layer.W[i][j] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
        }
      }
      for (let j = 0; j < layer.b.length; j++) {
        const g = layer.gradb[j];
        s.mb[j] = beta1 * s.mb[j] + (1 - beta1) * g;
        s.vb[j] = beta2 * s.vb[j] + (1 - beta2) * g * g;
        const mHat = s.mb[j] / biasCorr1;
        const vHat = s.vb[j] / biasCorr2;
        layer.b[j] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
      }
    }
  }
}

module.exports = { Adam };
