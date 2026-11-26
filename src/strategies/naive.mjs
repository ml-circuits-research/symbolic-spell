// Strategy 1: Classic Naive Spellchecker (Norvig / SymSpell Damerau-Levenshtein + Word Frequency).
// Token-by-token over general English dictionary & frequencies. Zero domain worlds, zero context,
// zero split/merge/shift-space — serves as the fast textbook baseline.

import { buildSpellVocab, loadEnglishResources } from '../vocab.mjs';
import { preserveCase, segmentText } from '../tokenize.mjs';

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

  function scoreCandidate(hit) {
    // Classic Norvig noisy-channel score: P(word) * P(typo | word)
    const freqPrior = hit.freq + 1;
    let editWeight = 1;
    if (hit.dist === 1) {
      if (hit.kind === 'transpose' || hit.kind === 'doubled' || hit.kind === 'undoubled') {
        editWeight = 4.0;
      } else if (hit.keyAdj || hit.vowelSwap) {
        editWeight = 2.0;
      } else {
        editWeight = 1.0;
      }
    } else {
      editWeight = 0.04;
    }
    return freqPrior * editWeight;
  }

  async function check(text, { topK = 1 } = {}) {
    const t0 = performance.now();
    const rawText = String(text ?? '');
    const { segments, trailingWs } = segmentText(rawText, vocab);

    let cleanText = '';
    const tokens = [];
    const corrections = [];
    let changed = false;

    for (const seg of segments) {
      if (seg.protected || seg.inVocab || !seg.isWord || seg.lower.length < 3 || !/^[a-z]+$/.test(seg.lower)) {
        cleanText += seg.leadingWs + seg.text;
        tokens.push({
          text: seg.text,
          rawText: seg.text,
          rawStart: seg.start,
          rawEnd: seg.end,
          op: seg.kind === 'PUNCT' ? 'punct' : seg.protected ? 'pass_through' : 'keep',
          editCost: 0,
        });
        continue;
      }

      // Classic cascade: try edit distance 1 first; only fall back to distance 2 if no dist-1 hit exists.
      let hits = vocab.lookup(seg.lower, { maxDist: 1, includePhonetic: false });
      if (hits.length === 0 && seg.lower.length >= 4) {
        hits = vocab.lookup(seg.lower, { maxDist: 2, includePhonetic: false });
      }

      if (hits.length === 0) {
        cleanText += seg.leadingWs + seg.text;
        tokens.push({
          text: seg.text,
          rawText: seg.text,
          rawStart: seg.start,
          rawEnd: seg.end,
          op: 'raw_unknown',
          editCost: 0,
        });
        continue;
      }

      const scored = hits
        .map((h) => ({ ...h, score: scoreCandidate(h) }))
        .sort((a, b) => b.score - a.score);

      const best = scored[0];
      const second = scored[1];
      const ratio = second ? best.score / Math.max(1e-9, second.score) : 10;

      // Apply if clear winner or single word query
      if (segments.length > 1 && ratio < minOdds && best.freq < 50) {
        cleanText += seg.leadingWs + seg.text;
        tokens.push({
          text: seg.text,
          rawText: seg.text,
          rawStart: seg.start,
          rawEnd: seg.end,
          op: 'ambiguous_keep',
          editCost: 0,
        });
        continue;
      }

      const replacement = preserveCase(seg.text, best.word);
      cleanText += seg.leadingWs + replacement;
      if (replacement !== seg.text) {
        changed = true;
        corrections.push({
          original: seg.text,
          replacement,
          start: seg.start,
          end: seg.end,
          candidates: scored.slice(0, Math.max(3, topK)).map((s) => preserveCase(seg.text, s.word)),
        });
      }
      tokens.push({
        text: replacement,
        rawText: seg.text,
        rawStart: seg.start,
        rawEnd: seg.end,
        op: 'edit',
        editCost: best.dist,
      });
    }

    cleanText += trailingWs;
    const elapsedMs = performance.now() - t0;

    // Build top-K sentence alternatives if requested
    const alternatives = [{ cleanText, confidence: changed ? 0.78 : 0.96 }];
    if (topK > 1 && corrections.length > 0 && corrections[0].candidates.length > 1) {
      for (let k = 1; k < Math.min(topK, corrections[0].candidates.length); k++) {
        const c0 = corrections[0];
        const altCand = c0.candidates[k];
        const altText = rawText.slice(0, c0.start) + altCand + rawText.slice(c0.end);
        if (!alternatives.some((a) => a.cleanText === altText)) {
          alternatives.push({ cleanText: altText, confidence: 0.4 });
        }
      }
    }

    return {
      ok: true,
      strategy: 'naive',
      rawText,
      text: cleanText,
      cleanText,
      changed,
      confidence: changed ? 0.78 : 0.96,
      corrections,
      tokens,
      alternatives,
      elapsedMs,
    };
  }

  return {
    name: 'naive',
    vocab,
    check,
    normalise: check,
    async close() {},
  };
}
