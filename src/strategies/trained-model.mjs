import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildSpellVocab } from '../vocab.mjs';
import { buildWorldVocab, DEFAULT_KNOWLEDGE_DIR, loadSopWorldLexicon } from '../kb-vocab.mjs';
import { createTrainedModelChecker } from './trained-model-core.mjs';

export { FEATURE_NAMES, extractEdgeFeatures, scoreFeaturesWithModel } from './trained-model-core.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..', '..');
export const DEFAULT_MODEL_PATH = join(ROOT, 'models', 'char-ctx-reranker.json');

let cachedDefaultModel = null;

export function loadTrainedModel(modelPath = DEFAULT_MODEL_PATH) {
  if (modelPath === DEFAULT_MODEL_PATH && cachedDefaultModel) return cachedDefaultModel;
  if (!existsSync(modelPath)) {
    throw new Error(`Trained spell model missing at ${modelPath}. Run: npm run train`);
  }
  const parsed = JSON.parse(readFileSync(modelPath, 'utf8'));
  if (modelPath === DEFAULT_MODEL_PATH) cachedDefaultModel = parsed;
  return parsed;
}


export async function createTrainedModelStrategy({
  vocab: rawVocab,
  knowledgeDir = DEFAULT_KNOWLEDGE_DIR,
  overlayPaths,
  includeEnglishDict = true,
  useContext = true,
  modelPath = DEFAULT_MODEL_PATH,
  model: explicitModel,
} = {}) {
  const model = explicitModel ?? loadTrainedModel(modelPath);
  let vocab;
  let joiners = new Set(['and', 'or', 'then', 'but', 'plus']);
  if (rawVocab) {
    vocab = typeof rawVocab.lookup === 'function' ? rawVocab : buildSpellVocab(rawVocab);
  } else {
    const kbLex = loadSopWorldLexicon({ knowledgeDir, overlayPaths });
    joiners = kbLex.joiners;
    vocab = buildWorldVocab({ knowledgeDir, overlayPaths, includeEnglishDict, useContext });
  }

  return createTrainedModelChecker({ vocab, joiners, model });
}
