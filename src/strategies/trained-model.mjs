// Strategy 5: Compact Trained Neuro-Symbolic Contextual Reranker (MLP over Character N-gram,
// Phonetic, Edit, Domain-World, and Contextual Trigram Features).
// Zero external ML runtime dependencies: pure Float64 forward pass (< 0.4 ms per sentence)
// using weights trained by `tools/train-model.mjs` and stored in `models/char-ctx-reranker.json`.

import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildSpellVocab } from '../vocab.mjs';
import { buildWorldVocab, DEFAULT_KNOWLEDGE_DIR, loadSopWorldLexicon } from '../kb-vocab.mjs';
import { segmentText } from '../tokenize.mjs';
import { generateCandidateEdges, solveLatticeBeam } from './world-symspell.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..', '..');
export const DEFAULT_MODEL_PATH = join(ROOT, 'models', 'char-ctx-reranker.json');

export const FEATURE_NAMES = [
  'isKeepKnown',
  'isRawUnknown',
  'isDist1',
  'isDist2',
  'isTranspose',
  'isDoubledOrUndoubled',
  'isInsOrDel',
  'isSub',
  'isSplit',
  'isMerge',
  'isShiftSpace',
  'isRealWord',
  'isSpaceKeySub',
  'keyAdj',
  'vowelSwap',
  'sameFirst',
  'sameLast',
  'sameSkeleton',
  'charDice',
  'lenNorm',
  'lenDiffNorm',
  'logFreqNorm',
  'isDomainWord',
  'isHighFreq',
  'isKnownMisspelling',
  'logLeftBigram',
  'logRightBigram',
  'logTrigram',
  'hasSyntacticClash',
  'rawAttestedNotDominated',
  'logPairBg',
];

function charDice(a, b) {
  const s1 = `^${a}$`;
  const s2 = `^${b}$`;
  if (s1 === s2) return 1;
  if (s1.length < 2 || s2.length < 2) return 0;
  const g1 = new Set();
  for (let i = 0; i + 2 <= s1.length; i++) g1.add(s1.slice(i, i + 2));
  for (let i = 0; i + 3 <= s1.length; i++) g1.add(s1.slice(i, i + 3));
  const g2 = new Set();
  for (let i = 0; i + 2 <= s2.length; i++) g2.add(s2.slice(i, i + 2));
  for (let i = 0; i + 3 <= s2.length; i++) g2.add(s2.slice(i, i + 3));
  let inter = 0;
  for (const x of g1) if (g2.has(x)) inter++;
  return (2 * inter) / (g1.size + g2.size);
}

/**
 * Extract 31 bounded numerical features in [0, 1] for a candidate edge in context
 * without reading any hand-tuned symbolic `edge.cost`.
 */
export function extractEdgeFeatures(edge, segments, vocab) {
  const firstSeg = segments[edge.startSeg];
  const lastSeg = segments[edge.endSeg];
  const rawJoined = segments
    .slice(edge.startSeg, edge.endSeg + 1)
    .map((s) => s.lower)
    .join('');
  const candJoined = edge.lowerWords.join('');
  const candFirst = edge.lowerWords[0] ?? '';
  const candLast = edge.lowerWords[edge.lowerWords.length - 1] ?? '';

  const lw = edge.startSeg > 0 && segments[edge.startSeg - 1].isWord && /^[ \t]+$/.test(firstSeg.leadingWs)
    ? segments[edge.startSeg - 1].lower
    : null;
  const rw = edge.endSeg + 1 < segments.length && segments[edge.endSeg + 1].isWord && /^[ \t]+$/.test(segments[edge.endSeg + 1].leadingWs)
    ? segments[edge.endSeg + 1].lower
    : null;

  const info = edge.editInfo ?? {};
  const kind = info.kind ?? edge.op;
  const isRawUnk = edge.op === 'raw_unknown';

  const freq = isRawUnk
    ? 0
    : edge.lowerWords.length === 1
      ? vocab.getFrequency(candFirst)
      : Math.min(...edge.lowerWords.map((w) => vocab.getFrequency(w)));
  const isDom = !isRawUnk && edge.lowerWords.every((w) => vocab.isDomainWord(w));
  const isHf = !isRawUnk && edge.lowerWords.some((w) => vocab.isHighFreq(w));
  const isKnownMis = !isRawUnk && vocab.misspellingMap.get(rawJoined) === edge.lowerWords.join(' ');

  const leftBg = lw ? vocab.getBigramCount(lw, candFirst) : 0;
  const rightBg = rw ? vocab.getBigramCount(candLast, rw) : 0;
  const tri = lw && rw && edge.lowerWords.length === 1 ? vocab.getTrigramCount(lw, candFirst, rw) : 0;

  return [
    edge.op === 'keep' ? 1 : 0,
    isRawUnk ? 1 : 0,
    info.dist === 1 ? 1 : 0,
    info.dist === 2 ? 1 : 0,
    kind === 'transpose' ? 1 : 0,
    kind === 'doubled' || kind === 'undoubled' ? 1 : 0,
    kind === 'ins' || kind === 'del' ? 1 : 0,
    kind === 'sub' ? 1 : 0,
    edge.op === 'split' ? 1 : 0,
    edge.op === 'merge' ? 1 : 0,
    edge.op === 'shift_space' ? 1 : 0,
    edge.op === 'real_word' ? 1 : 0,
    kind === 'split_spacekey' || kind === 'merge_spacekey' ? 1 : 0,
    info.keyAdj ? 1 : 0,
    info.vowelSwap ? 1 : 0,
    !isRawUnk && rawJoined[0] && rawJoined[0] === candJoined[0] ? 1 : 0,
    !isRawUnk && rawJoined.at(-1) && rawJoined.at(-1) === candJoined.at(-1) ? 1 : 0,
    !isRawUnk && info.sameSkeleton ? 1 : 0,
    isRawUnk ? 0 : charDice(rawJoined, candJoined),
    Math.min(1, rawJoined.length / 12),
    isRawUnk ? 0 : Math.min(1, Math.abs(candJoined.length - rawJoined.length) / 3),
    Math.min(1, Math.log10((freq || 0) + 1) / 6.5),
    isDom ? 1 : 0,
    isHf ? 1 : 0,
    isKnownMis ? 1 : 0,
    Math.min(1, Math.log1p(leftBg) / 8),
    Math.min(1, Math.log1p(rightBg) / 8),
    Math.min(1, Math.log1p(tri) / 6),
    info.syntacticClash ? 1 : 0,
    isRawUnk && !info.dominatedByCommonWord && (info.wordCntInCorpus ?? 0) >= 15 ? 1 : 0,
    isRawUnk ? 0 : Math.min(1, Math.log1p(info.pairBg ?? 0) / 8),
  ];
}

/**
 * Evaluate the 2-layer MLP (`input -> hidden (ReLU) -> scalar logit`) + residual linear skip.
 */
export function scoreFeaturesWithModel(feat, model) {
  const { inDim, hidDim, W1, b1, W2, b2, wSkip } = model;
  let logit = b2;
  for (let i = 0; i < inDim; i++) {
    logit += wSkip[i] * feat[i];
  }
  for (let h = 0; h < hidDim; h++) {
    let pre = b1[h];
    const rowOff = h * inDim;
    for (let i = 0; i < inDim; i++) {
      pre += W1[rowOff + i] * feat[i];
    }
    if (pre > 0) {
      logit += W2[h] * pre;
    }
  }
  return logit;
}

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

  async function check(text, { topK = 1 } = {}) {
    const t0 = performance.now();
    const rawText = String(text ?? '');
    const { segments, trailingWs } = segmentText(rawText, vocab);

    if (segments.length === 0) {
      return {
        ok: true,
        strategy: 'trained-model',
        rawText,
        text: rawText,
        cleanText: rawText,
        changed: false,
        confidence: 1,
        margin: null,
        corrections: [],
        tokens: [],
        alternatives: [{ cleanText: rawText, confidence: 1 }],
        elapsedMs: performance.now() - t0,
      };
    }

    const edgesFrom = generateCandidateEdges(segments, vocab, { allowRealWord: true, joiners });
    const hasBranching = edgesFrom.some((list) => list.length > 1) || segments.some((s) => s.shiftHoldTypo);

    if (!hasBranching) {
      const tokens = segments.map((s) => ({
        text: s.text,
        rawText: s.text,
        rawStart: s.start,
        rawEnd: s.end,
        op: s.kind === 'PUNCT' ? 'punct' : s.protected ? 'pass_through' : 'keep',
        editCost: 0,
      }));
      return {
        ok: true,
        strategy: 'trained-model',
        rawText,
        text: rawText,
        cleanText: rawText,
        changed: false,
        confidence: 0.99,
        margin: null,
        corrections: [],
        tokens,
        alternatives: [{ cleanText: rawText, confidence: 0.99 }],
        elapsedMs: performance.now() - t0,
      };
    }

    // Convert listwise MLP logits into calibrated negative log-probabilities (-ln P(edge | span))
    // so multi-token and single-token edges compose additively via the chain rule!
    const singleBaselineMax = new Float64Array(edgesFrom.length);
    for (let i = 0; i < edgesFrom.length; i++) {
      const list = edgesFrom[i];
      const singles = list.filter((e) => e.endSeg === i);
      if (singles.length <= 1 && list.length <= 1) {
        singleBaselineMax[i] = 0;
        if (list[0]) list[0].cost = 0;
        continue;
      }
      let maxL = -Infinity;
      for (const edge of singles) {
        edge.neuralLogit = scoreFeaturesWithModel(extractEdgeFeatures(edge, segments, vocab), model);
        if (edge.neuralLogit > maxL) maxL = edge.neuralLogit;
      }
      let sumExp = 0;
      for (const edge of singles) sumExp += Math.exp(edge.neuralLogit - maxL);
      const logZ = maxL + Math.log(Math.max(1e-12, sumExp));
      singleBaselineMax[i] = logZ;
      for (const edge of singles) {
        edge.cost = Math.max(0, logZ - edge.neuralLogit);
      }
    }

    // Score multi-segment edges (merge / shift_space) relative to the span's partition function
    for (let i = 0; i < edgesFrom.length; i++) {
      const multi = edgesFrom[i].filter((e) => e.endSeg > i);
      if (!multi.length) continue;
      for (const edge of multi) {
        const logit = scoreFeaturesWithModel(extractEdgeFeatures(edge, segments, vocab), model);
        edge.neuralLogit = logit;
        // Compare against competing single-segment best logits across [startSeg..endSeg]
        let refLogZ = singleBaselineMax[i] || 0;
        if (!refLogZ) {
          const s0 = edgesFrom[i].find((e) => e.endSeg === i);
          if (s0) {
            const l0 = scoreFeaturesWithModel(extractEdgeFeatures(s0, segments, vocab), model);
            refLogZ = Math.max(logit, l0) + Math.log(Math.exp(logit - Math.max(logit, l0)) + Math.exp(l0 - Math.max(logit, l0)));
          }
        }
        edge.cost = Math.max(0, refLogZ - logit);
      }
    }

    const sols = solveLatticeBeam(rawText, segments, trailingWs, edgesFrom, vocab, {
      beamSize: Math.max(8, topK + 4),
      topK: Math.max(2, topK),
    });

    const best = sols[0];
    // Compute calibrated listwise softmax probability over top beam hypotheses
    const maxNegScore = -best.score;
    const expScores = sols.map((s) => Math.exp(Math.max(-20, -s.score - maxNegScore)));
    const sumExp = expScores.reduce((a, b) => a + b, 0);
    const confidence = Number((expScores[0] / Math.max(1e-9, sumExp)).toFixed(4));
    const margin = sols.length >= 2 ? Number((sols[1].score - sols[0].score).toFixed(3)) : 6.0;

    if (sols.length >= 2 && best.corrections.length > 0) {
      for (const corr of best.corrections) {
        const altsForSpan = [corr.replacement];
        for (const altSol of sols.slice(1)) {
          const matchingTok = altSol.tokens.find((t) => t.rawStart === corr.start && t.rawEnd === corr.end);
          if (matchingTok && !altsForSpan.includes(matchingTok.text)) {
            altsForSpan.push(matchingTok.text);
          }
        }
        corr.candidates = altsForSpan;
      }
    }

    const alternatives = sols.slice(0, Math.max(1, topK)).map((s, idx) => ({
      cleanText: s.cleanText,
      score: Number(s.score.toFixed(3)),
      tokens: s.tokens,
      confidence: Number((expScores[idx] / Math.max(1e-9, sumExp)).toFixed(4)),
    }));

    return {
      ok: true,
      strategy: 'trained-model',
      rawText,
      text: best.cleanText,
      cleanText: best.cleanText,
      changed: best.cleanText !== rawText,
      confidence,
      ambiguous: confidence < 0.72,
      margin,
      corrections: best.corrections,
      tokens: best.tokens,
      alternatives,
      elapsedMs: performance.now() - t0,
    };
  }

  return {
    name: 'trained-model',
    vocab,
    model,
    check,
    normalise: check,
    async close() {},
  };
}
