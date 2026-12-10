import { unzipSync } from 'fflate';
import { buildSpellVocab, parseEnglishResources } from './vocab-core.mjs';
import { buildWorldVocabFromResources } from './world-vocab-core.mjs';
import { createNaiveChecker } from './strategies/naive-core.mjs';
import { createWorldSymSpellChecker } from './strategies/world-symspell-core.mjs';
import { createTrainedModelChecker } from './strategies/trained-model-core.mjs';
import { createHybridChecker } from './strategies/hybrid-core.mjs';

export { damerauLevenshtein, analyzeEdit, phoneticSkeleton, isProductiveMorphology } from './distance.mjs';
export { buildSpellVocab } from './vocab-core.mjs';
export { segmentText, preserveCase } from './tokenize.mjs';
export { buildCleanToRawAlignment, mapCleanSpanToRaw, regroundSopToRaw, originalEvidence } from './align.mjs';

const strategies = new Map([
  ['naive', createNaiveChecker],
  ['world-symspell', createWorldSymSpellChecker],
  ['trained-model', createTrainedModelChecker],
  ['hybrid', createHybridChecker],
]);
const loadedAssets = new WeakSet();
const defaultJoiners = new Set(['and', 'or', 'then', 'but', 'plus']);

export function listStrategies() {
  return [...strategies.keys()];
}

/**
 * Read a build-generated ZIP from a URL, Response, ArrayBuffer, or Uint8Array.
 * Reuse the returned object to initialise multiple strategies from one archive.
 */
export async function loadSpellAssets(source = new URL('./spell-assets.zip', import.meta.url)) {
  if (loadedAssets.has(source)) return source;

  let bytes;
  if (source instanceof Uint8Array || source instanceof ArrayBuffer) {
    bytes = new Uint8Array(source.buffer ?? source, source.byteOffset, source.byteLength);
  } else {
    const response = source instanceof Response ? source : await fetch(source);
    if (!response.ok) throw new Error(`Unable to load spell assets (HTTP ${response.status})`);
    bytes = new Uint8Array(await response.arrayBuffer());
  }

  const entries = unzipSync(bytes);
  const decoder = new TextDecoder();
  function read(name, required = true) {
    const entry = entries[name];
    if (required && !entry) throw new Error(`Spell asset archive is missing ${name}`);
    return entry ? decoder.decode(entry) : '';
  }

  const manifest = JSON.parse(read('manifest.json'));
  if (manifest.format !== 'symbolic-spell' || manifest.version !== 1) {
    throw new Error('Unsupported spell asset archive format');
  }
  const knowledge = JSON.parse(read('knowledge.json'));
  const { knownMisspellings, joiners } = JSON.parse(read('rules.json'));
  const model = JSON.parse(read('models/char-ctx-reranker.json'));
  const english = parseEnglishResources({
    dictionary: read('english/dictionary.txt'),
    frequency: read('english/frequency.txt'),
    bigrams: read('english/bigrams.txt', false),
  });
  if (entries['english/context.json']) english.context = JSON.parse(read('english/context.json'));
  const assets = {
    knowledge: { ...knowledge, knownMisspellings: new Map(knownMisspellings), joiners },
    english,
    model,
  };
  loadedAssets.add(assets);
  return assets;
}

export async function createSpellChecker({
  strategy = 'hybrid',
  assets,
  vocab,
  model,
  joiners,
  ...options
} = {}) {
  const factory = strategies.get(strategy);
  if (!factory) {
    throw new Error(`Unknown browser spelling strategy "${strategy}". Available: ${listStrategies().join(', ')}`);
  }

  const usesModel = strategy === 'hybrid' || strategy === 'trained-model';
  const resources = !vocab || (usesModel && model === undefined) ? await loadSpellAssets(assets) : null;

  if (vocab && typeof vocab.lookup !== 'function') {
    vocab = buildSpellVocab(vocab);
  } else if (!vocab && strategy === 'naive') {
    const { lowercaseWords, titleOnlyWords, frequencies } = resources.english;
    vocab = buildSpellVocab({
      words: lowercaseWords,
      exactOnlyWords: titleOnlyWords,
      frequencies,
      includeInformal: false,
    });
  } else if (!vocab) {
    vocab = buildWorldVocabFromResources(resources.knowledge, resources.english, options);
    joiners ??= resources.knowledge.joiners;
  }

  model = model === undefined ? resources?.model : model;
  if (strategy === 'trained-model' && !model) throw new Error('The trained-model strategy requires a model');

  return factory({ ...options, vocab, joiners: new Set(joiners ?? defaultJoiners), model });
}
