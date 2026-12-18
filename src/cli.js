#!/usr/bin/env node
'use strict';

/**
 * CLI demo: train the GAN on the 4-mode ring and report loss curve,
 * moment match, mode coverage, discriminator accuracy and an ASCII
 * scatter of generated samples ('O' = true mode centre).
 *
 * Usage:
 *   node src/cli.js  [--seed 42] [--steps 2000] [--batch 64]
 *                   [--modes 4] [--hidden 32] [--latent 8]
 *                   [--lr-g 0.002] [--lr-d 0.001] [--samples 2000]
 */
const { GAN } = require('./gan');
const { asciiScatter } = require('./ascii');

function parseArgs(argv) {
  const opts = {
    seed: 42, steps: 2000, batch: 64, modes: 4,
    hidden: 32, latent: 8, lrG: 0.002, lrD: 0.001, samples: 2000,
  };
  const map = {
    '--seed': 'seed', '--steps': 'steps', '--batch': 'batch',
    '--modes': 'modes', '--hidden': 'hidden', '--latent': 'latent',
    '--lr-g': 'lrG', '--lr-d': 'lrD', '--samples': 'samples',
  };
  for (let i = 0; i < argv.length; i++) {
    const key = map[argv[i]];
    if (!key) throw new Error(`unknown argument: ${argv[i]}`);
    const value = Number(argv[++i]);
    if (!Number.isFinite(value)) throw new Error(`bad value for ${argv[i - 1]}`);
    opts[key] = value;
  }
  return opts;
}

function fmt(v, digits = 4) {
  return v.toFixed(digits);
}

function main(argv = process.argv.slice(2)) {
  const opts = parseArgs(argv);
  const gan = new GAN({
    seed: opts.seed,
    latentDim: opts.latent,
    hidden: opts.hidden,
    modeCount: opts.modes,
    lrG: opts.lrG,
    lrD: opts.lrD,
  });

  console.log('GAN from scratch (pure Node.js, manual backprop)');
  console.log(
    `seed=${opts.seed} steps=${opts.steps} batch=${opts.batch} modes=${opts.modes} ` +
    `latent=${opts.latent} hidden=${opts.hidden} lrG=${opts.lrG} lrD=${opts.lrD}`
  );
  console.log(
    `parameters: generator=${gan.generator.parameterCount()} ` +
    `discriminator=${gan.discriminator.parameterCount()}`
  );
  console.log('');
  console.log('step    lossD    lossG');
  const history = gan.train(opts.steps, opts.batch, Math.max(1, Math.round(opts.steps / 10)));
  for (const h of history) {
    console.log(`${String(h.step).padStart(4)}    ${fmt(h.lossD)}   ${fmt(h.lossG)}`);
  }

  const ev = gan.evaluate(opts.samples);
  console.log('');
  console.log(`generated mean  = (${fmt(ev.mean[0])}, ${fmt(ev.mean[1])})  target (${fmt(ev.trueMean[0])}, ${fmt(ev.trueMean[1])})  |error| = ${fmt(ev.meanError)}`);
  console.log(`generated std   = (${fmt(ev.std[0])}, ${fmt(ev.std[1])})  target (${fmt(ev.trueStd[0])}, ${fmt(ev.trueStd[1])})  |error| = ${fmt(ev.stdError)}`);
  console.log(`mode coverage   = ${fmt(ev.coverage, 2)}  (counts within r=0.75: ${ev.modeCounts.join(', ')})`);
  console.log(`nearest-mode shares = ${ev.modeShares.map((s) => fmt(s, 3)).join(', ')}`);
  console.log(`discriminator accuracy = ${fmt(ev.discriminatorAccuracy)}  (0.5 = perfectly fooled)`);
  console.log('');
  console.log(`ASCII scatter of ${Math.min(800, opts.samples)} generated samples (O = true mode centre):`);
  console.log(asciiScatter(ev.samples.slice(0, 800), gan.data.modes));
  return { gan, history, evaluation: ev };
}

if (require.main === module) main();

module.exports = { main, parseArgs };
