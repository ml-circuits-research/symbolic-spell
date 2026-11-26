// Public Entry Point for `symbolic-spell`
// Pluggable multi-strategy spellchecking library for SOP Lang formalisation pipelines.

import { createNaiveStrategy } from './strategies/naive.mjs';
import { createWorldSymSpellStrategy } from './strategies/world-symspell.mjs';
import { createPrologStrategy } from './strategies/prolog.mjs';
import { createZ3Strategy } from './strategies/z3.mjs';
import { createTrainedModelStrategy } from './strategies/trained-model.mjs';
import { createHybridStrategy } from './strategies/hybrid.mjs';
import { createPretrainedOnnxStrategy } from './strategies/pretrained-onnx.mjs';

export { damerauLevenshtein, analyzeEdit, phoneticSkeleton, isProductiveMorphology } from './distance.mjs';
export { buildSpellVocab, loadEnglishResources } from './vocab.mjs';
export { loadSopWorldLexicon, buildWorldVocab } from './kb-vocab.mjs';
export { segmentText, preserveCase } from './tokenize.mjs';
export { buildCleanToRawAlignment, mapCleanSpanToRaw, regroundSopToRaw, originalEvidence } from './align.mjs';
export { parseCsv, loadSpellDatasetCsv, writeSpellDatasetCsv } from './csv.mjs';
export { learnSpellingProtection, learnPredicatePairs } from './strategies/prolog.mjs';

const STRATEGY_REGISTRY = new Map([
  ['naive', createNaiveStrategy],
  ['world-symspell', createWorldSymSpellStrategy],
  ['prolog', createPrologStrategy],
  ['z3', createZ3Strategy],
  ['trained-model', createTrainedModelStrategy],
  ['hybrid', createHybridStrategy],
  ['pretrained-onnx', createPretrainedOnnxStrategy],
]);

export function registerStrategy(name, factory) {
  if (!name || typeof factory !== 'function') {
    throw new TypeError('registerStrategy(name, factory) requires a string name and async factory function');
  }
  STRATEGY_REGISTRY.set(name, factory);
}

export function listStrategies() {
  return [...STRATEGY_REGISTRY.keys()];
}

/**
 * Create a spellchecker instance using any registered strategy (default: `'hybrid'`).
 *
 * @param {object} [options]
 * @param {'hybrid'|'world-symspell'|'trained-model'|'z3'|'prolog'|'naive'|string} [options.strategy='hybrid']
 */
export async function createSpellChecker({ strategy = 'hybrid', ...options } = {}) {
  const factory = STRATEGY_REGISTRY.get(strategy);
  if (!factory) {
    throw new Error(`Unknown spellchecking strategy "${strategy}". Available: ${listStrategies().join(', ')}`);
  }
  return await factory(options);
}
