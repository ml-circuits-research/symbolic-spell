import { buildSpellVocab, loadEnglishResources } from '../vocab.mjs';
import { createNaiveChecker } from './naive-core.mjs';

export async function createNaiveStrategy({
  vocab: explicitVocab,
  dictPath,
  freqPath,
  minOdds = 1.5,
} = {}) {
  let vocab = explicitVocab;
  if (!vocab) {
    const eng = loadEnglishResources({ dictPath, freqPath, contextPath: null });
    vocab = buildSpellVocab({
      words: eng.lowercaseWords,
      exactOnlyWords: eng.titleOnlyWords,
      frequencies: eng.frequencies,
      includeInformal: false,
    });
  }

  return createNaiveChecker({ vocab, minOdds });
}
