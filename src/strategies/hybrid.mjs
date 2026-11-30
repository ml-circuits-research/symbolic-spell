// Strategy 6: Hybrid Neuro-Symbolic Pipeline Strategy (Default).
// Combines @sop-knowledge-worlds + Symbolic Lattice Costs + Trained Contextual Neural Reranker
// with calibrated uncertainty & top-K alternative retention for ~99% reasonable pipeline decisions.

import { existsSync } from 'node:fs';
import { buildSpellVocab } from '../vocab.mjs';
import { buildWorldVocab, DEFAULT_KNOWLEDGE_DIR, loadSopWorldLexicon } from '../kb-vocab.mjs';
import { segmentText } from '../tokenize.mjs';
import { generateCandidateEdges, solveLatticeBeam } from './world-symspell.mjs';
import { DEFAULT_MODEL_PATH, extractEdgeFeatures, loadTrainedModel, scoreFeaturesWithModel } from './trained-model.mjs';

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

  async function check(text, { topK = 2 } = {}) {
    const t0 = performance.now();
    const rawText = String(text ?? '');
    const { segments, trailingWs } = segmentText(rawText, vocab);

    if (segments.length === 0) {
      return {
        ok: true,
        strategy: 'hybrid',
        rawText,
        text: rawText,
        cleanText: rawText,
        changed: false,
        confidence: 1,
        ambiguous: false,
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
        strategy: 'hybrid',
        rawText,
        text: rawText,
        cleanText: rawText,
        changed: false,
        confidence: 0.995,
        ambiguous: false,
        margin: null,
        corrections: [],
        tokens,
        alternatives: [{ cleanText: rawText, confidence: 0.995 }],
        elapsedMs: performance.now() - t0,
      };
    }

    // Fuse Symbolic Lattice Cost + Calibrated Neural Negative Log-Likelihood (-ln P)
    if (model) {
      const singleLogZ = new Float64Array(edgesFrom.length);
      for (let i = 0; i < edgesFrom.length; i++) {
        const list = edgesFrom[i];
        const singles = list.filter((e) => e.endSeg === i);
        if (singles.length <= 1 && list.length <= 1) continue;
        const maxSubFreq = singles.reduce(
          (mx, e) => (e.editInfo?.kind === 'sub' ? Math.max(mx, e.editInfo.freq || 0) : mx),
          0,
        );
        let maxL = -Infinity;
        for (const edge of singles) {
          let logit = scoreFeaturesWithModel(extractEdgeFeatures(edge, segments, vocab), model);
          if (edge.editInfo?.kind === 'doubled' && (edge.editInfo.freq || 0) >= Math.max(500, 4 * maxSubFreq)) {
            logit += 1.8;
          }
          if (edge.editInfo?.kind === 'ins' && edge.editInfo.sameFirst && (edge.editInfo.freq || 0) >= Math.max(10000, 4 * maxSubFreq)) {
            logit += 0.9;
          }
          edge.neuralLogit = logit;
          if (edge.neuralLogit > maxL) maxL = edge.neuralLogit;
        }
        let sumExp = 0;
        for (const edge of singles) sumExp += Math.exp(edge.neuralLogit - maxL);
        const logZ = maxL + Math.log(Math.max(1e-12, sumExp));
        singleLogZ[i] = logZ;
        for (const edge of singles) {
          const nll = Math.max(0, logZ - edge.neuralLogit);
          edge.cost = symbolicWeight * edge.cost + neuralWeight * (nll * 2.5);
        }
      }
      for (let i = 0; i < edgesFrom.length; i++) {
        for (const edge of edgesFrom[i].filter((e) => e.endSeg > i)) {
          const logit = scoreFeaturesWithModel(extractEdgeFeatures(edge, segments, vocab), model);
          let refLogZ = singleLogZ[i];
          if (!refLogZ) {
            const s0 = edgesFrom[i].find((e) => e.endSeg === i);
            const l0 = s0 ? scoreFeaturesWithModel(extractEdgeFeatures(s0, segments, vocab), model) : 0;
            const m = Math.max(logit, l0);
            refLogZ = m + Math.log(Math.exp(logit - m) + Math.exp(l0 - m));
          }
          const nll = Math.max(0, refLogZ - logit);
          edge.cost = symbolicWeight * edge.cost + neuralWeight * (nll * 2.5);
        }
      }
    }

    const effTopK = Math.max(3, topK);
    const sols = solveLatticeBeam(rawText, segments, trailingWs, edgesFrom, vocab, {
      beamSize: Math.max(10, effTopK + 4),
      topK: effTopK,
    });

    const best = sols[0];
    const maxNegScore = -best.score;
    const expScores = sols.map((s) => Math.exp(Math.max(-20, -s.score - maxNegScore)));
    const sumExp = expScores.reduce((a, b) => a + b, 0);
    const confidence = Number((expScores[0] / Math.max(1e-9, sumExp)).toFixed(4));
    const margin = sols.length >= 2 ? Number((sols[1].score - sols[0].score).toFixed(3)) : 8.0;
    const ambiguous = sols.length >= 2 && margin < 0.85;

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
      strategy: 'hybrid',
      rawText,
      text: best.cleanText,
      cleanText: best.cleanText,
      changed: best.cleanText !== rawText,
      confidence,
      ambiguous,
      margin,
      corrections: best.corrections,
      tokens: best.tokens,
      alternatives,
      elapsedMs: performance.now() - t0,
    };
  }

  return {
    name: 'hybrid',
    vocab,
    model,
    check,
    normalise: check,
    async close() {},
  };
}
