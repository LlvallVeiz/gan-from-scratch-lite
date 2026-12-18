'use strict';

/**
 * Minimal MLP with manual backpropagation over plain nested arrays.
 *
 * Architecture: sizes = [in, hidden..., out]. Hidden layers use tanh
 * (smooth everywhere, which keeps numerical gradient checks clean);
 * the output layer is linear. The generator uses the linear output as
 * 2D coordinates, the discriminator uses it as a single logit.
 *
 * Weights are stored as W[input][output] so forward is x . W.
 * Gradients accumulate into layer.gradW / layer.gradb between
 * zeroGrad() calls, which lets the GAN sum the real+fake halves of
 * the discriminator loss before one optimizer step.
 */
class MLP {
  constructor(sizes, rng) {
    if (!Array.isArray(sizes) || sizes.length < 2) {
      throw new Error('MLP needs at least [input, output] sizes');
    }
    this.sizes = sizes.slice();
    this.layers = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const fanIn = sizes[l];
      const fanOut = sizes[l + 1];
      // Xavier/Glorot scale keeps tanh activations out of saturation.
      const scale = Math.sqrt(2 / (fanIn + fanOut));
      this.layers.push({
        W: rng.randnMatrix(fanIn, fanOut, scale),
        b: new Array(fanOut).fill(0),
        gradW: Array.from({ length: fanIn }, () => new Array(fanOut).fill(0)),
        gradb: new Array(fanOut).fill(0),
      });
    }
  }

  get inputSize() {
    return this.sizes[0];
  }

  get outputSize() {
    return this.sizes[this.sizes.length - 1];
  }

  parameterCount() {
    let n = 0;
    for (const layer of this.layers) n += layer.W.length * layer.W[0].length + layer.b.length;
    return n;
  }

  zeroGrad() {
    for (const layer of this.layers) {
      for (const row of layer.gradW) row.fill(0);
      layer.gradb.fill(0);
    }
  }

  /**
   * Forward pass for a batch X: [batch][input].
   * Returns { output, cache } where cache holds per-layer inputs and
   * post-activations needed by backward().
   */
  forward(X) {
    let current = X;
    const cache = [];
    for (let l = 0; l < this.layers.length; l++) {
      const { W, b } = this.layers[l];
      const isLast = l === this.layers.length - 1;
      const batch = current.length;
      const fanOut = b.length;
      const out = new Array(batch);
      for (let i = 0; i < batch; i++) {
        const row = new Array(fanOut);
        for (let j = 0; j < fanOut; j++) {
          let sum = b[j];
          for (let k = 0; k < current[i].length; k++) sum += current[i][k] * W[k][j];
          row[j] = isLast ? sum : Math.tanh(sum);
        }
        out[i] = row;
      }
      cache.push({ input: current, output: out });
      current = out;
    }
    return { output: current, cache };
  }

  /**
   * Backward pass. gradOutput: [batch][output] = dLoss/dOutput.
   * Accumulates parameter gradients (unless accumulateParams=false,
   * used when backpropagating through the frozen discriminator into
   * the generator) and returns dLoss/dInput: [batch][input].
   */
  backward(cache, gradOutput, accumulateParams = true) {
    let grad = gradOutput;
    for (let l = this.layers.length - 1; l >= 0; l--) {
      const layer = this.layers[l];
      const { input, output } = cache[l];
      const isLast = l === this.layers.length - 1;
      const batch = input.length;
      const fanIn = input[0].length;
      const fanOut = output[0].length;

      // Through the activation: tanh' = 1 - tanh^2 (output layer: identity).
      const gradPre = new Array(batch);
      for (let i = 0; i < batch; i++) {
        gradPre[i] = new Array(fanOut);
        for (let j = 0; j < fanOut; j++) {
          gradPre[i][j] = isLast ? grad[i][j] : grad[i][j] * (1 - output[i][j] * output[i][j]);
        }
      }

      if (accumulateParams) {
        for (let i = 0; i < batch; i++) {
          for (let j = 0; j < fanOut; j++) {
            layer.gradb[j] += gradPre[i][j];
            for (let k = 0; k < fanIn; k++) {
              layer.gradW[k][j] += input[i][k] * gradPre[i][j];
            }
          }
        }
      }

      const gradInput = new Array(batch);
      for (let i = 0; i < batch; i++) {
        gradInput[i] = new Array(fanIn).fill(0);
        for (let k = 0; k < fanIn; k++) {
          let sum = 0;
          for (let j = 0; j < fanOut; j++) sum += gradPre[i][j] * layer.W[k][j];
          gradInput[i][k] = sum;
        }
      }
      grad = gradInput;
    }
    return grad;
  }
}

module.exports = { MLP };
