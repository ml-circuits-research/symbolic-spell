import { buildSpellVocab, normWord } from './vocab-core.mjs';

export function buildWorldVocabFromResources(kbLex, eng, {
  includeEnglishDict = true,
  useContext = true,
  extraWords = [],
} = {}) {
  const words = new Set(kbLex.domainWords);
  if (includeEnglishDict) {
    for (const w of eng.lowercaseWords) words.add(w);
  }
  for (const ew of extraWords) words.add(normWord(ew));

  const exactOnlyWords = new Set(kbLex.exactOnlyWords);
  if (includeEnglishDict) {
    for (const tw of eng.titleOnlyWords) {
      if (!words.has(tw)) exactOnlyWords.add(tw);
    }
  }

  return buildSpellVocab({
    words,
    domainWords: kbLex.domainWords,
    properDomainWords: kbLex.properDomainWords,
    highFreqWords: kbLex.highFreqWords,
    phrases: kbLex.phrases,
    exactOnlyWords,
    knownMisspellings: kbLex.knownMisspellings,
    frequencies: eng.frequencies,
    generalBigrams: useContext ? eng.generalBigrams : new Map(),
    context: useContext ? eng.context : null,
  });
}
