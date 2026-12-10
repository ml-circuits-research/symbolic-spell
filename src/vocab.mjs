// Zero-dependency SymSpell delete-neighborhood vocabulary, word frequencies,
// phonetic skeleton index, and bigram/trigram context store.

import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseEnglishResources } from './vocab-core.mjs';

export { buildSpellVocab, normWord, VALID_SHORT_ENGLISH_WORDS, ATTESTED_INFORMAL_WORDS } from './vocab-core.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
export const ROOT_DIR = resolve(HERE, '..');
export const DEFAULT_DICT_PATH = join(ROOT_DIR, '.cache', 'spell', 'english.txt');
export const DEFAULT_FREQ_PATH = join(ROOT_DIR, '.cache', 'spell', 'frequency-en.txt');
export const DEFAULT_BIGRAMS_PATH = join(ROOT_DIR, '.cache', 'spell', 'bigrams-en.txt');
export const DEFAULT_CONTEXT_PATH = join(ROOT_DIR, '.cache', 'spell', 'context.json');

let cachedEnglishResources = null;

export function loadEnglishResources({
  dictPath = DEFAULT_DICT_PATH,
  freqPath = DEFAULT_FREQ_PATH,
  bigramsPath = DEFAULT_BIGRAMS_PATH,
  contextPath = DEFAULT_CONTEXT_PATH,
} = {}) {
  const useDefault =
    dictPath === DEFAULT_DICT_PATH &&
    freqPath === DEFAULT_FREQ_PATH &&
    bigramsPath === DEFAULT_BIGRAMS_PATH &&
    contextPath === DEFAULT_CONTEXT_PATH;
  if (useDefault && cachedEnglishResources) return cachedEnglishResources;

  const readResource = (path) => path && existsSync(path) ? readFileSync(path, 'utf8') : '';
  const res = parseEnglishResources({
    dictionary: readResource(dictPath),
    frequency: readResource(freqPath),
    bigrams: readResource(bigramsPath),
  });
  try {
    const context = readResource(contextPath);
    if (context) res.context = JSON.parse(context);
  } catch {
    // Preserve the optional context fallback for unreadable or malformed files.
  }
  if (useDefault) cachedEnglishResources = res;
  return res;
}
