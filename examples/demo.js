'use strict';

/**
 * Programmatic example: train via the library API (not the CLI),
 * then inspect the learned distribution. Deterministic (seed 42).
 *
 * Run: node examples/demo.js
 * Captured real output: examples/sample-output.txt (from the CLI demo,
 * same seed/configuration family).
 */
const { GAN, asciiScatter } = require('../src/index');

const gan = new GAN({ seed: 42, latentDim: 8, hidden: 32, modeCount: 4 });

console.log('Before training (untrained generator = blob near origin):');
let ev = gan.evaluate(2000);
console.log(
  `  coverage=${ev.coverage.toFixed(2)} meanError=${ev.meanError.toFixed(4)} ` +
  `stdError=${ev.stdError.toFixed(4)} discriminatorAccuracy=${ev.discriminatorAccuracy.toFixed(4)}`
);

const history = gan.train(2000, 64, 500);
console.log('\nLoss curve (window averages):');
for (const h of history) {
  console.log(`  step ${h.step}: lossD=${h.lossD.toFixed(4)} lossG=${h.lossG.toFixed(4)}`);
}

ev = gan.evaluate(2000);
console.log('\nAfter training:');
console.log(`  generated mean = (${ev.mean[0].toFixed(4)}, ${ev.mean[1].toFixed(4)})`);
console.log(`  generated std  = (${ev.std[0].toFixed(4)}, ${ev.std[1].toFixed(4)})`);
console.log(`  mode coverage  = ${ev.coverage.toFixed(2)} (counts: ${ev.modeCounts.join(', ')})`);
console.log(`  mode shares    = ${ev.modeShares.map((s) => s.toFixed(3)).join(', ')}`);
console.log(`  discriminator accuracy = ${ev.discriminatorAccuracy.toFixed(4)}`);
console.log('\nGenerated samples (O = true mode centre):');
console.log(asciiScatter(ev.samples.slice(0, 800), gan.data.modes));
