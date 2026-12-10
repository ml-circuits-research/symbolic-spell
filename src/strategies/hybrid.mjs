import { existsSync } from 'node:fs';
import { buildSpellVocab } from '../vocab.mjs';
import { buildWorldVocab, DEFAULT_KNOWLEDGE_DIR, loadSopWorldLexicon } from '../kb-vocab.mjs';
import { DEFAULT_MODEL_PATH, loadTrainedModel } from './trained-model.mjs';
import { createHybridChecker } from './hybrid-core.mjs';

export async function createHybridStrategy({
  vocab: rawVocab,
  knowledgeDir = DEFAULT_KNOWLEDGE_DIR,
  overlayPaths,
  includeEnglishDict = true,
  useContext = true,
  modelPath = DEFAULT_MODEL_PATH,
  neuralWeight = 0.55,
  symbolicWeight = 0.45,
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

  const model = existsSync(modelPath) ? loadTrainedModel(modelPath) : null;

  return createHybridChecker({ vocab, joiners, model, neuralWeight, symbolicWeight });
}
