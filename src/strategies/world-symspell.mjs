import { buildSpellVocab } from '../vocab.mjs';
import { buildWorldVocab, DEFAULT_KNOWLEDGE_DIR, loadSopWorldLexicon } from '../kb-vocab.mjs';
import { createWorldSymSpellChecker } from './world-symspell-core.mjs';

export { generateCandidateEdges, solveLatticeBeam } from './world-symspell-core.mjs';

export async function createWorldSymSpellStrategy({
  vocab: rawVocab,
  knowledgeDir = DEFAULT_KNOWLEDGE_DIR,
  overlayPaths,
  includeEnglishDict = true,
  useContext = true,
  allowRealWord = true,
} = {}) {
  let vocab;
  let joiners = new Set(['and', 'or', 'then', 'but', 'plus']);
  if (rawVocab) {
    vocab = typeof rawVocab.lookup === 'function' ? rawVocab : buildSpellVocab(rawVocab);
  } else {
    const kbLex = loadSopWorldLexicon({ knowledgeDir, overlayPaths });
    joiners = kbLex.joiners;
    vocab = buildWorldVocab({ knowledgeDir, overlayPaths, includeEnglishDict, useContext });
  }

  return createWorldSymSpellChecker({ vocab, joiners, allowRealWord });
}
