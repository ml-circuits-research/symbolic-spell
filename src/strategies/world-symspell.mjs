// Strategy 2: Direct Symbolic + @sop-knowledge-worlds + Keyboard/Phonetic + Morphology + Viterbi Lattice.
// Pure zero-dependency JS DAG shortest-path decoder handling edits, splits, merges, shifted spaces,
// real-word contextual typos, and Hard Entity + Productive Morphology shields in < 1 ms.

import { buildSpellVocab, VALID_SHORT_ENGLISH_WORDS } from '../vocab.mjs';
import { buildWorldVocab, DEFAULT_KNOWLEDGE_DIR, loadSopWorldLexicon } from '../kb-vocab.mjs';
import { preserveCase, segmentText } from '../tokenize.mjs';

function isValidSplitPiece(piece, vocab) {
  if (!vocab.hasWord(piece)) return false;
  if (piece.length <= 2) return VALID_SHORT_ENGLISH_WORDS.has(piece);
  if (piece.length === 3) {
    return vocab.isDomainWord(piece) || vocab.isHighFreq(piece) || vocab.getFrequency(piece) >= 400;
  }
  return piece.length >= 4;
}

const ARTICLES = new Set(['the', 'a', 'an']);
const PURE_PREPS = new Set(['of', 'to', 'for', 'with', 'by', 'from', 'at', 'into', 'onto', 'on', 'in', 'than']);

function smoothPositiveCost(raw) {
  return raw >= 0.6 ? raw : 0.6 * Math.exp(Math.max(-10, (raw - 0.6) * 0.35));
}

function isHorizSpace(ws) {
  return ws.length > 0 && /^[ \t]+$/.test(ws);
}

function charTrigramDice(a, b) {
  const s1 = `^${a}$`;
  const s2 = `^${b}$`;
  if (s1 === s2) return 1;
  if (s1.length < 3 || s2.length < 3) return 0;
  const g1 = new Set();
  for (let i = 0; i + 3 <= s1.length; i++) g1.add(s1.slice(i, i + 3));
  const g2 = new Set();
  for (let i = 0; i + 3 <= s2.length; i++) g2.add(s2.slice(i, i + 3));
  let inter = 0;
  for (const x of g1) if (g2.has(x)) inter++;
  return (2 * inter) / (g1.size + g2.size);
}

/**
 * Generate rich candidate edges over `segments` for Viterbi / Neural / Hybrid decoders.
 */
export function generateCandidateEdges(segments, vocab, { allowRealWord = true, joiners = new Set(['and', 'or', 'then', 'but']) } = {}) {
  const n = segments.length;
  const edgesFrom = Array.from({ length: n }, () => []);

  // Helper to get immediate clean word neighbor on left/right separated only by horizontal whitespace
  const leftWordOf = (idx) => {
    if (idx <= 0) return null;
    const cur = segments[idx];
    const prev = segments[idx - 1];
    if (!isHorizSpace(cur.leadingWs) || !prev.isWord) return null;
    return prev.lower;
  };
  const rightWordOf = (idx) => {
    if (idx + 1 >= n) return null;
    const nxt = segments[idx + 1];
    if (!isHorizSpace(nxt.leadingWs) || !nxt.isWord) return null;
    return nxt.lower;
  };

  for (let i = 0; i < n; i++) {
    const seg = segments[i];
    const lw = leftWordOf(i);
    const rw = rightWordOf(i);

    if (seg.protected) {
      edgesFrom[i].push({
        startSeg: i,
        endSeg: i,
        words: [seg.text],
        lowerWords: [seg.lower],
        op: seg.kind === 'PUNCT' ? 'punct' : 'pass_through',
        cost: 0,
        editInfo: null,
      });
      continue;
    }

    if (seg.inVocab) {
      const normKeepText = seg.shiftHoldTypo ? preserveCase(seg.text.replace(/^[[\]\\]+|[[\]\\]+$/g, ''), seg.lower) : seg.text;
      edgesFrom[i].push({
        startSeg: i,
        endSeg: i,
        words: [normKeepText],
        lowerWords: [seg.lower],
        op: seg.shiftHoldTypo ? 'edit' : 'keep',
        cost: 0,
        editInfo: { dist: seg.shiftHoldTypo ? 1 : 0, kind: 'exact', freq: vocab.getFrequency(seg.lower), isDomain: vocab.isDomainWord(seg.lower) },
      });

      // Ultra-rare 3-4 letter dictionary words that are actually two glued function words
      // (e.g. "ina long time" -> "in a long time", "money tome soon" -> "money to me soon")
      if (
        seg.text === seg.lower &&
        (seg.lower.length === 3 || seg.lower.length === 4) &&
        !vocab.isHighFreq(seg.lower) &&
        vocab.getFrequency(seg.lower) < 1500 &&
        (vocab.context?.wordCounts?.[seg.lower] ?? 0) <= 2
      ) {
        const origL = lw ? vocab.getBigramCount(lw, seg.lower) : 0;
        const origR = rw ? vocab.getBigramCount(seg.lower, rw) : 0;
        if (origL === 0 && origR === 0) {
          for (let k = 1; k < seg.lower.length; k++) {
            const lp = seg.lower.slice(0, k);
            const rp = seg.lower.slice(k);
            if (VALID_SHORT_ENGLISH_WORDS.has(lp) && VALID_SHORT_ENGLISH_WORDS.has(rp)) {
              const pairBg = vocab.getBigramCount(lp, rp);
              const rCtx = rw ? vocab.getBigramCount(rp, rw) : 0;
              const lCtx = lw ? vocab.getBigramCount(lw, lp) : 0;
              if ((pairBg >= 5 && (lCtx + rCtx) >= 5) || pairBg >= 40) {
                edgesFrom[i].push({
                  startSeg: i,
                  endSeg: i,
                  words: [lp, rp],
                  lowerWords: [lp, rp],
                  op: 'split',
                  cost: Math.max(-1.4, 1.0 - Math.log1p(pairBg + lCtx + rCtx) * 0.45),
                  editInfo: { dist: 1, kind: 'split', pairBg, freq: Math.min(vocab.getFrequency(lp), vocab.getFrequency(rp)) },
                });
              }
            }
          }
        }
      }

      // Contextual real-word typo check:
      //  (a) Classic 2-sided phrase check ("move the block too the left" -> "to", "rising to he occasion" -> "the")
      //  (b) Ultra-rare scrabble/foreign lookalike check ("the prat" -> "the part", "scale loog" -> "scale log")
      if (allowRealWord && vocab.context && (lw || rw) && seg.text === seg.lower && seg.lower.length >= 2 && /^[a-z]+$/.test(seg.lower)) {
        const origTri = (lw && rw) ? vocab.getTrigramCount(lw, seg.lower, rw) : 0;
        const origLeft = lw ? vocab.getBigramCount(lw, seg.lower) : 0;
        const origRight = rw ? vocab.getBigramCount(seg.lower, rw) : 0;
        const origEv = (lw && rw) ? (origTri + Math.min(origLeft, origRight) / 4) : (origLeft + origRight);
        const origWordCnt = vocab.context.wordCounts?.[seg.lower] ?? 0;
        const origFreq = vocab.getFrequency(seg.lower);

        // Protect attested predicate pairs after conjunctions (e.g., "and ink the words")
        const protectedPred = lw && rw && joiners.has(lw) && vocab.context.predicatePairs?.[`${seg.lower} ${rw}`];
        if (!protectedPred && origTri === 0 && origEv < 2) {
          const rwHits = vocab.lookup(seg.lower, { maxDist: 1, includePhonetic: false });
          for (const h of rwHits.slice(0, 6)) {
            const altTri = (lw && rw) ? vocab.getTrigramCount(lw, h.word, rw) : 0;
            const altLeft = lw ? vocab.getBigramCount(lw, h.word) : 0;
            const altRight = rw ? vocab.getBigramCount(h.word, rw) : 0;
            const altEv = (lw && rw) ? (altTri + Math.min(altLeft, altRight) / 4) : 0;
            const editMult = (h.kind === 'transpose' || h.kind === 'doubled' || h.kind === 'undoubled') ? 2.0 : 1.0;
            const rwScore = altEv * editMult;
            const threshold = 15 * (origEv + 1) * (1 + Math.sqrt(origWordCnt / 12));
            const passesTwoSided = seg.lower.length >= 3
              ? Boolean(lw && rw && rwScore >= threshold)
              : Boolean(lw && rw && origRight === 0 && altLeft >= 200 && altRight >= 10 && h.word === 'the');

            const rwProtected = i + 1 < n && segments[i + 1].protected;
            const isUltraRareScrabbleTypo =
              seg.lower.length >= 3 &&
              !vocab.isDomainWord(seg.lower) &&
              origWordCnt <= 4 &&
              origFreq < 600 &&
              h.isDomain &&
              h.freq >= 40 * Math.max(1, origFreq) &&
              (altLeft + altRight) >= 6 &&
              (!rw || rwProtected || altRight >= 1);

            if (passesTwoSided || isUltraRareScrabbleTypo) {
              const effScore = isUltraRareScrabbleTypo
                ? Math.max(rwScore, 45)
                : seg.lower.length === 2 && passesTwoSided
                  ? Math.max(rwScore, 30)
                  : rwScore;
              const outW = seg.capitalize ? preserveCase(seg.text, h.word) : h.word;
              edgesFrom[i].push({
                startSeg: i,
                endSeg: i,
                words: [outW],
                lowerWords: [h.word],
                op: 'real_word',
                cost: Math.max(-6, 3.5 - Math.log1p(effScore)),
                editInfo: { ...h, origEv, altEv, rwScore: effScore },
              });
            }
          }
        }
      }
      continue;
    }

    // OOV word segment
    const q = seg.lower;
    const wordCntInCorpus = vocab.context?.wordCounts?.[q] ?? 0;
    const origContextEv = (lw ? vocab.getBigramCount(lw, q) : 0) + (rw ? vocab.getBigramCount(q, rw) : 0);
    const cleanQ = q.replace(/'/g, '');
    const maxDist = cleanQ.length >= 4 || segments.length === 1 ? 2 : 1;
    const hits = (q.length >= 2 && /^[a-z']+$/.test(q))
      ? vocab.lookup(q, { maxDist, includePhonetic: true })
      : [];

    const topHit = hits[0];
    const topHitCorpusCnt = topHit ? (vocab.context?.wordCounts?.[topHit.word] ?? 0) : 0;
    const dominatedByCommonWord = Boolean(
      topHit &&
      wordCntInCorpus < 50 &&
      (topHit.kind === 'transpose' || topHit.kind === 'doubled' || topHit.kind === 'undoubled' || topHit.freq >= 500) &&
      Math.max(topHitCorpusCnt, topHit.freq / 10) > 15 * Math.max(1, wordCntInCorpus),
    );

    // Base cost of leaving an unknown word untouched: only protect corpus-attested OOVs when not dominated by a 15x common word!
    let rawUnknownCost = q.length <= 3 ? 7.8 : q.length === 4 ? 9.8 : 12.0;
    if (!dominatedByCommonWord && (wordCntInCorpus >= 25 || (wordCntInCorpus >= 8 && origContextEv >= 4))) {
      rawUnknownCost = 3.2;
    } else if (!dominatedByCommonWord && wordCntInCorpus >= 8) {
      rawUnknownCost = 5.6;
    } else if (segments.length === 1) {
      rawUnknownCost = 16.5;
    }

    edgesFrom[i].push({
      startSeg: i,
      endSeg: i,
      words: [seg.text],
      lowerWords: [q],
      op: 'raw_unknown',
      cost: rawUnknownCost,
      editInfo: { dist: 0, kind: 'raw_unknown', freq: vocab.getFrequency(q), wordCntInCorpus, dominatedByCommonWord },
    });

    // 1-token edits
    if (hits.length > 0) {
      const d1SubCount = hits.filter((h) => h.dist === 1 && h.kind === 'sub').length;

      for (const h of hits.slice(0, 14)) {
        if (h.dist === 2 && segments.length > 1 && (cleanQ.length < 4 || h.word.length < 4)) continue;

        let baseCost;
        if (vocab.misspellingMap.get(q) === h.word) {
          baseCost = 2.0;
        } else if (h.dist === 1) {
          if (h.kind === 'transpose') baseCost = 3.6;
          else if (h.kind === 'doubled' || h.kind === 'undoubled') baseCost = 3.8;
          else if (h.keyAdj) baseCost = 4.9;
          else if (h.vowelSwap) baseCost = 5.1;
          else if (h.kind === 'ins' && h.sameFirst && h.freq >= 10000) baseCost = 4.9;
          else if (h.kind === 'ins' || h.kind === 'del') baseCost = 5.5;
          else baseCost = q.length <= 3 ? 7.8 : 6.4;
        } else {
          baseCost = h.sameSkeleton ? 8.2 : 10.2;
          if (!h.sameFirst) baseCost += h.sameSkeleton ? 1.2 : 2.2;
        }

        // Frequency + domain world prior (log-scaled so huge function words don't crush exact transpositions)
        const logF = Math.log10((h.freq || 0) + 10); // ~1.0 (unseen) to ~6.5 (very common)
        const freqBonus = (logF - 1.0) * 0.62;
        const domainBonus = h.isDomain ? 1.15 : 0;
        const diceBonus = charTrigramDice(q, h.word) * 0.9;

        // Contextual bigram/trigram bonus with immediate neighbors
        const leftBg = lw ? vocab.getBigramCount(lw, h.word) : 0;
        const rightBg = rw ? vocab.getBigramCount(h.word, rw) : 0;
        const tri = (lw && rw) ? vocab.getTrigramCount(lw, h.word, rw) : 0;
        const ctxBonus = Math.min(4.5, Math.log1p(leftBg) * 0.48 + Math.log1p(rightBg) * 0.48 + Math.log1p(tri) * 0.95);

        // Syntactic collision guard: article before pure preposition ("the on", "a of") or unattested hf+hf pair
        let clashPenalty = 0;
        if (rw && ARTICLES.has(h.word) && PURE_PREPS.has(rw)) clashPenalty += 3.8;
        if (rw && h.isHighFreq && vocab.isHighFreq(rw) && rightBg === 0) clashPenalty += 2.4;
        if (lw && h.isHighFreq && vocab.isHighFreq(lw) && leftBg === 0) clashPenalty += 2.4;
        if (!rw && ARTICLES.has(h.word)) clashPenalty += 2.2;

        // Short-word neighborhood density guard in multi-word utterances
        let shortPenalty = 0;
        if (segments.length > 1 && q.length <= 3 && h.kind === 'sub' && !h.keyAdj && ctxBonus < 0.8 && h.freq < 5000) {
          shortPenalty = Math.min(2.5, Math.max(0, d1SubCount - 2) * 0.5);
        }

        const totalCost = smoothPositiveCost(baseCost - freqBonus - domainBonus - diceBonus - ctxBonus + shortPenalty) + clashPenalty;
        const outWord = seg.capitalize ? preserveCase(seg.text, h.word) : h.word;
        edgesFrom[i].push({
          startSeg: i,
          endSeg: i,
          words: [outWord],
          lowerWords: [h.word],
          op: 'edit',
          cost: totalCost,
          editInfo: { ...h, dice: charTrigramDice(q, h.word), leftBg, rightBg, tri, syntacticClash: clashPenalty > 0 },
        });
      }
    }

    // Hyphenated glued-prefix split ("needaround-the-clock" -> "need around-the-clock")
    if (q.includes('-') && q.length >= 6) {
      const dashIdx = q.indexOf('-');
      const head = q.slice(0, dashIdx);
      const tail = q.slice(dashIdx);
      const tailParts = tail.slice(1).split('-').filter(Boolean);
      if (head.length >= 5 && /^[a-z]+$/.test(head) && tailParts.length >= 1 && tailParts.every((p) => vocab.hasWord(p))) {
        for (let k = 2; k <= head.length - 3; k++) {
          const left = head.slice(0, k);
          const right = head.slice(k);
          if (isValidSplitPiece(left, vocab) && isValidSplitPiece(right, vocab)) {
            edgesFrom[i].push({
              startSeg: i,
              endSeg: i,
              words: [seg.capitalize ? preserveCase(seg.text, left) : left, `${right}${tail}`],
              lowerWords: [left, `${right}${tail}`],
              op: 'split',
              cost: 2.2,
              editInfo: { dist: 1, kind: 'split', pairBg: vocab.getBigramCount(left, right), freq: Math.min(vocab.getFrequency(left), vocab.getFrequency(right)) },
            });
          }
        }
      }
    }

    // 1-token SPLIT (1 -> 2 words), including 3-char glued short words ("ina"), spacebar slips ("yearvis", "Terryvis"), and split_edit ("onte")
    if (q.length >= 3 && /^[a-z]+$/.test(q)) {
      const seenSplits = new Set();
      let hasExactSplit = false;

      // Pass 1: Exact 0-edit splits ("themalong" -> "them along", "onthe" -> "on the", "Seeclient" -> "See client")
      for (let k = 1; k < q.length; k++) {
        const left = q.slice(0, k);
        const right = q.slice(k);
        if (!isValidSplitPiece(left, vocab) || !isValidSplitPiece(right, vocab)) continue;
        const key = `${left}\0${right}`;
        if (seenSplits.has(key)) continue;
        seenSplits.add(key);

        const pairBg = vocab.getBigramCount(left, right);
        const hasHf = vocab.isHighFreq(left) || vocab.isHighFreq(right);
        const bothDomainOrCommon =
          (vocab.isDomainWord(left) || vocab.getFrequency(left) >= 600) &&
          (vocab.isDomainWord(right) || vocab.getFrequency(right) >= 600);
        if (pairBg === 0 && !hasHf && !bothDomainOrCommon) continue;

        hasExactSplit = true;
        const leftCtx = lw ? vocab.getBigramCount(lw, left) : 0;
        const rightCtx = rw ? vocab.getBigramCount(right, rw) : 0;
        const fLeft = Math.log10(vocab.getFrequency(left) + 10);
        const fRight = Math.log10(vocab.getFrequency(right) + 10);
        const domCount = (vocab.isDomainWord(left) ? 1 : 0) + (vocab.isDomainWord(right) ? 1 : 0);
        const isCapPronounI = left === 'i' && /^I[a-z]{2,}$/.test(seg.text);
        let splitCost = pairBg > 0 ? 4.4 : hasHf ? 5.2 : 6.4;
        if (isCapPronounI) splitCost -= 1.8;
        splitCost -= Math.min(2.6, (fLeft + fRight - 2.0) * 0.34 + domCount * 0.28);
        splitCost -= Math.min(2.8, Math.log1p(pairBg) * 0.52 + Math.log1p(leftCtx + rightCtx) * 0.35);

        edgesFrom[i].push({
          startSeg: i,
          endSeg: i,
          words: [seg.capitalize ? preserveCase(seg.text, left) : left, right],
          lowerWords: [left, right],
          op: 'split',
          cost: Math.max(0.5, splitCost),
          editInfo: { dist: 1, kind: 'split', pairBg, freq: Math.min(vocab.getFrequency(left), vocab.getFrequency(right)) },
        });
      }

      // Pass 2: Spacebar-neighbor key (`c, v, b, n, m` struck instead of Space: "yearvis" -> "year is", "Terryvis" -> "Terry is")
      if (q.length >= 4 && !hasExactSplit) {
        for (let k = 1; k < q.length - 1; k++) {
          const midCh = q[k];
          if (midCh !== 'b' && midCh !== 'v' && midCh !== 'n' && midCh !== 'm' && midCh !== 'c') continue;
          const left = q.slice(0, k);
          const spRight = q.slice(k + 1);
          const capI = left === 'i' && /^I[cvbnm][a-z]{2,}$/.test(seg.text);
          const leftOk = isValidSplitPiece(left, vocab) || (seg.capitalize && vocab.isKnownOrExact(left));
          if (!(capI || left.length >= 2) || spRight.length < 2 || !leftOk || !isValidSplitPiece(spRight, vocab)) continue;

          const pairBg = vocab.getBigramCount(left, spRight);
          const bothStrong = (vocab.isHighFreq(left) && vocab.isHighFreq(spRight)) || (vocab.getFrequency(left) >= 2000 && vocab.getFrequency(spRight) >= 2000);
          if (!capI && pairBg < 3 && !bothStrong && !hasExactSplit) {
            if (!vocab.isHighFreq(left) && !vocab.isHighFreq(spRight)) continue;
          }
          if (!capI && pairBg === 0 && !vocab.isHighFreq(left) && !vocab.isHighFreq(spRight)) continue;

          const skKey = `${left}\0${spRight}`;
          if (seenSplits.has(skKey)) continue;
          seenSplits.add(skKey);

          const leftCtx = lw ? vocab.getBigramCount(lw, left) : 0;
          const rightCtx = rw ? vocab.getBigramCount(spRight, rw) : 0;
          let skCost = Math.max(
            0.8,
            (capI ? 2.6 : 4.2) - Math.min(2.6, Math.log1p(pairBg) * 0.52 + Math.log1p(leftCtx + rightCtx) * 0.35),
          );
          if (hasExactSplit) skCost += 1.4;
          edgesFrom[i].push({
            startSeg: i,
            endSeg: i,
            words: [seg.capitalize ? preserveCase(seg.text, left) : left, spRight],
            lowerWords: [left, spRight],
            op: 'split',
            cost: skCost,
            editInfo: { dist: 1, kind: 'split_spacekey', keyAdj: true, pairBg, freq: Math.min(vocab.getFrequency(left), vocab.getFrequency(spRight)) },
          });
        }
      }

      // Pass 3: Split + 1 char edit ("onte" -> "on the"), penalized when an exact 0-edit split exists ("themalong" -> "them along")
      const splitEditExtra = hasExactSplit ? 2.4 : 0;
      for (let k = 1; k < q.length; k++) {
        const left = q.slice(0, k);
        const right = q.slice(k);
        if (left.length <= 4 && vocab.isHighFreq(left) && right.length >= 2 && right.length <= 5) {
          for (const rh of vocab.lookup(right, { maxDist: 1, includePhonetic: false }).slice(0, 4)) {
            if (!rh.isHighFreq && rh.word.length < 4) continue;
            if (!isValidSplitPiece(rh.word, vocab)) continue;
            const pairBg = vocab.getBigramCount(left, rh.word);
            if (pairBg === 0 && (!rh.isHighFreq || left.length > 3)) continue;
            const key = `${left}\0${rh.word}`;
            if (seenSplits.has(key)) continue;
            seenSplits.add(key);
            const leftCtx = lw ? vocab.getBigramCount(lw, left) : 0;
            const rightCtx = rw ? vocab.getBigramCount(rh.word, rw) : 0;
            const cost = Math.max(
              2.0 + splitEditExtra,
              (rh.isHighFreq ? 5.6 : 7.8) + splitEditExtra - Math.min(3.4, Math.log1p(pairBg) * 0.52 + Math.log1p(leftCtx + rightCtx) * 0.45),
            );
            edgesFrom[i].push({
              startSeg: i,
              endSeg: i,
              words: [seg.capitalize ? preserveCase(seg.text, left) : left, rh.word],
              lowerWords: [left, rh.word],
              op: 'split',
              cost,
              editInfo: { dist: 2, kind: 'split_edit', pairBg, leftBg: leftCtx, rightBg: rightCtx, freq: rh.freq },
            });
          }
        } else if (right.length <= 4 && vocab.isHighFreq(right) && left.length >= 2 && left.length <= 5) {
          for (const lh of vocab.lookup(left, { maxDist: 1, includePhonetic: false }).slice(0, 4)) {
            if (!lh.isHighFreq && lh.word.length < 4) continue;
            if (!isValidSplitPiece(lh.word, vocab)) continue;
            const pairBg = vocab.getBigramCount(lh.word, right);
            if (pairBg === 0 && (!lh.isHighFreq || right.length > 3)) continue;
            const key = `${lh.word}\0${right}`;
            if (seenSplits.has(key)) continue;
            seenSplits.add(key);
            const leftCtx = lw ? vocab.getBigramCount(lw, lh.word) : 0;
            const rightCtx = rw ? vocab.getBigramCount(right, rw) : 0;
            const cost = Math.max(
              2.0 + splitEditExtra,
              (lh.isHighFreq ? 5.6 : 7.8) + splitEditExtra - Math.min(3.4, Math.log1p(pairBg) * 0.52 + Math.log1p(leftCtx + rightCtx) * 0.45),
            );
            edgesFrom[i].push({
              startSeg: i,
              endSeg: i,
              words: [seg.capitalize ? preserveCase(seg.text, lh.word) : lh.word, right],
              lowerWords: [lh.word, right],
              op: 'split',
              cost,
              editInfo: { dist: 2, kind: 'split_edit', pairBg, leftBg: leftCtx, rightBg: rightCtx, freq: lh.freq },
            });
          }
        }
      }
    }
  }

  // 2-token MERGE & SHIFT_SPACE windows (when at least 1 token is OOV or an ultra-rare 2-3 char fragment)
  for (let i = 0; i + 1 < n; i++) {
    const s1 = segments[i];
    const s2 = segments[i + 1];
    if (!s1.isWord || !s2.isWord || s1.protected || s2.protected) continue;
    if (!isHorizSpace(s2.leadingWs)) continue;
    const isRarePiece = (s) =>
      !s.isOov &&
      !vocab.isDomainWord(s.lower) &&
      vocab.getFrequency(s.lower) < 300 &&
      (vocab.context?.wordCounts?.[s.lower] ?? 0) <= 3 &&
      s.lower.length <= 3 &&
      !VALID_SHORT_ENGLISH_WORDS.has(s.lower);
    if (!s1.isOov && !s2.isOov && !isRarePiece(s1) && !isRarePiece(s2)) continue;
    if (!/^[a-z]+$/.test(s1.lower) || !/^[a-z]+$/.test(s2.lower)) continue;

    const concat = s1.lower + s2.lower;
    if (concat.length > 24) continue;
    const lwM = leftWordOf(i);
    const rwM = rightWordOf(i + 1);

    let foundSpaceKeyBridge = false;
    if (vocab.hasWord(concat)) {
      const f = vocab.getFrequency(concat);
      const dom = vocab.isDomainWord(concat) ? 1.15 : 0;
      const hf = vocab.isHighFreq(concat) ? 0.85 : 0;
      const ctxBg = (lwM ? vocab.getBigramCount(lwM, concat) : 0) + (rwM ? vocab.getBigramCount(concat, rwM) : 0);
      edgesFrom[i].push({
        startSeg: i,
        endSeg: i + 1,
        words: [s1.capitalize ? preserveCase(s1.text, concat) : concat],
        lowerWords: [concat],
        op: 'merge',
        cost: Math.max(0.15, 2.5 - Math.log10(f + 10) * 0.40 - dom - hf - Math.min(2.0, Math.log1p(ctxBg) * 0.45)),
        editInfo: { dist: 1, kind: 'merge', freq: f, isDomain: vocab.isDomainWord(concat) },
      });
    } else {
      // Check if Space was hit instead of a bottom-row letter (`n, b, v, m, c`) inside a word ("changi g" -> "changing")
      if (concat.length >= 4) {
        for (const ch of ['n', 'm', 'b', 'v', 'c']) {
          const bridged = `${s1.lower}${ch}${s2.lower}`;
          if (vocab.hasWord(bridged) && (vocab.getFrequency(bridged) >= 150 || vocab.isDomainWord(bridged))) {
            const f = vocab.getFrequency(bridged);
            edgesFrom[i].push({
              startSeg: i,
              endSeg: i + 1,
              words: [s1.capitalize ? preserveCase(s1.text, bridged) : bridged],
              lowerWords: [bridged],
              op: 'merge',
              cost: Math.max(0.6, 3.1 - Math.log10(f + 10) * 0.42),
              editInfo: { dist: 1, kind: 'merge_spacekey', keyAdj: true, freq: f, isDomain: vocab.isDomainWord(bridged) },
            });
            foundSpaceKeyBridge = true;
          }
        }
      }

      // Stray 1-char ghost key right before punctuation/end ("if any l," -> "if any,")
      if (!s1.isOov && s2.isOov && s2.lower.length === 1 && (i + 2 >= n || segments[i + 2].kind === 'PUNCT')) {
        edgesFrom[i].push({
          startSeg: i,
          endSeg: i + 1,
          words: [s1.text],
          lowerWords: [s1.lower],
          op: 'merge',
          cost: 2.6,
          editInfo: { dist: 1, kind: 'merge', freq: vocab.getFrequency(s1.lower), isDomain: vocab.isDomainWord(s1.lower) },
        });
      }
    }

    // Also allow merge + 1-char edit when a key was missed/substituted while hitting spacebar ("Never mi d" -> "Never mind")
    if (!foundSpaceKeyBridge && concat.length >= 3 && (s1.isOov || s2.isOov)) {
      const hits = vocab.lookup(concat, { maxDist: 1, includePhonetic: false });
      for (const h of hits.slice(0, 3)) {
        if (h.word === concat) continue;
        const lBg = lwM ? vocab.getBigramCount(lwM, h.word) : 0;
        const rBg = rwM ? vocab.getBigramCount(h.word, rwM) : 0;
        if (vocab.hasWord(concat) && (lBg + rBg) < 5) continue;
        const ctxBonus = Math.min(3.5, Math.log1p(lBg) * 0.65 + Math.log1p(rBg) * 0.65);
        edgesFrom[i].push({
          startSeg: i,
          endSeg: i + 1,
          words: [s1.capitalize ? preserveCase(s1.text, h.word) : h.word],
          lowerWords: [h.word],
          op: 'merge',
          cost: Math.max(0.6, 5.8 - Math.log10((h.freq || 0) + 10) * 0.42 - ctxBonus),
          editInfo: { ...h, dist: 2, kind: 'merge_edit', leftBg: lBg, rightBg: rBg },
        });
      }
    }

    // SHIFT_SPACE: e.g. "theb ars" -> "the bars", "thec ell" -> "the cell", "stando ut" -> "stand out"
    for (let k = 1; k < concat.length; k++) {
      if (k === s1.lower.length) continue;
      const left = concat.slice(0, k);
      const right = concat.slice(k);
      if (!isValidSplitPiece(left, vocab) || !isValidSplitPiece(right, vocab)) continue;
      // Do not corrupt an already-clean high-frequency word ("do nto" -> "don to") into a >10x rarer word
      if (!s1.isOov && vocab.isHighFreq(s1.lower) && vocab.getFrequency(left) * 10 < vocab.getFrequency(s1.lower)) continue;
      if (!s2.isOov && vocab.isHighFreq(s2.lower) && vocab.getFrequency(right) * 10 < vocab.getFrequency(s2.lower)) continue;

      const pairBg = vocab.getBigramCount(left, right);
      const hasHf = vocab.isHighFreq(left) || vocab.isHighFreq(right);
      const bothDom = vocab.isDomainWord(left) && vocab.isDomainWord(right);
      const fSum = Math.log10(vocab.getFrequency(left) + 10) + Math.log10(vocab.getFrequency(right) + 10);
      let cost = 4.1 - Math.min(2.6, Math.log1p(pairBg) * 0.58) - (hasHf ? 0.65 : 0) - (bothDom ? 0.45 : 0) - fSum * 0.14;

      edgesFrom[i].push({
        startSeg: i,
        endSeg: i + 1,
        words: [s1.capitalize ? preserveCase(s1.text, left) : left, right],
        lowerWords: [left, right],
        op: 'shift_space',
        cost: Math.max(0.25, cost),
        editInfo: { dist: 1, kind: 'shift_space', pairBg, freq: Math.min(vocab.getFrequency(left), vocab.getFrequency(right)) },
      });
    }
  }

  // 3-token MERGE & SHIFT_SPACE windows (when at least 1 token is OOV)
  for (let i = 0; i + 2 < n; i++) {
    const s1 = segments[i];
    const s2 = segments[i + 1];
    const s3 = segments[i + 2];
    if (!s1.isWord || !s2.isWord || !s3.isWord) continue;
    if (s1.protected || s2.protected || s3.protected) continue;
    if (!isHorizSpace(s2.leadingWs) || !isHorizSpace(s3.leadingWs)) continue;
    if (!s1.isOov && !s2.isOov && !s3.isOov) continue;
    if (!/^[a-z]+$/.test(s1.lower) || !/^[a-z]+$/.test(s2.lower) || !/^[a-z]+$/.test(s3.lower)) continue;

    const concat3 = s1.lower + s2.lower + s3.lower;
    if (concat3.length > 24) continue;

    if (vocab.hasWord(concat3)) {
      edgesFrom[i].push({
        startSeg: i,
        endSeg: i + 2,
        words: [s1.capitalize ? preserveCase(s1.text, concat3) : concat3],
        lowerWords: [concat3],
        op: 'merge',
        cost: 3.8,
        editInfo: { dist: 2, kind: 'merge3', freq: vocab.getFrequency(concat3) },
      });
    }

    for (let k = 1; k < concat3.length; k++) {
      const left = concat3.slice(0, k);
      const right = concat3.slice(k);
      if (!isValidSplitPiece(left, vocab) || !isValidSplitPiece(right, vocab)) continue;
      const pairBg = vocab.getBigramCount(left, right);
      edgesFrom[i].push({
        startSeg: i,
        endSeg: i + 2,
        words: [s1.capitalize ? preserveCase(s1.text, left) : left, right],
        lowerWords: [left, right],
        op: 'shift_space',
        cost: Math.max(1.4, 5.4 - Math.min(2.5, Math.log1p(pairBg) * 0.55)),
        editInfo: { dist: 2, kind: 'shift_space3', pairBg },
      });
    }
  }

  return edgesFrom;
}

/**
 * K-best Viterbi beam search over DAG candidate edges with cross-boundary bigram transitions.
 */
export function solveLatticeBeam(rawText, segments, trailingWs, edgesFrom, vocab, { beamSize = 6, topK = 1 } = {}) {
  const n = segments.length;
  const dp = Array.from({ length: n + 1 }, () => []);
  dp[0].push({ score: 0, lastWord: null, edges: [] });

  for (let i = 0; i < n; i++) {
    const states = dp[i];
    if (states.length === 0) continue;
    const outgoing = edgesFrom[i];

    for (const st of states) {
      for (const edge of outgoing) {
        let transBonus = 0;
        const firstSeg = segments[edge.startSeg];
        if (st.lastWord && isHorizSpace(firstSeg.leadingWs) && edge.lowerWords.length > 0 && firstSeg.isWord) {
          const wPrev = st.lastWord;
          const wCur = edge.lowerWords[0];
          if (ARTICLES.has(wPrev) && PURE_PREPS.has(wCur)) {
            transBonus = -2.2;
          } else {
            const bg = vocab.getBigramCount(wPrev, wCur);
            if (bg > 0) {
              transBonus = Math.min(1.8, Math.log1p(bg) * 0.32);
            } else if (vocab.isHighFreq(wPrev) && vocab.isHighFreq(wCur)) {
              transBonus = -0.5;
            }
          }
        }

        const nextScore = st.score + edge.cost - transBonus;
        const nextLastWord = edge.op === 'punct'
          ? null
          : edge.lowerWords.length > 0
            ? edge.lowerWords[edge.lowerWords.length - 1]
            : null;

        const targetIdx = edge.endSeg + 1;
        dp[targetIdx].push({
          score: nextScore,
          lastWord: nextLastWord,
          edges: [...st.edges, edge],
        });
      }
    }

    // Prune beam at i+1 keeping diverse text prefixes
    if (dp[i + 1].length > beamSize) {
      dp[i + 1].sort((a, b) => a.score - b.score);
      const kept = [];
      const seenSig = new Set();
      for (const cand of dp[i + 1]) {
        const sig = cand.edges.map((e) => e.words.join(' ')).join('|');
        if (seenSig.has(sig)) continue;
        seenSig.add(sig);
        kept.push(cand);
        if (kept.length >= beamSize) break;
      }
      dp[i + 1] = kept;
    }
  }

  const finalStates = dp[n].sort((a, b) => a.score - b.score);
  const decodedList = [];
  const seenClean = new Set();

  for (const st of finalStates) {
    let cleanText = '';
    const tokens = [];
    const corrections = [];

    for (const edge of st.edges) {
      const firstSeg = segments[edge.startSeg];
      const lastSeg = segments[edge.endSeg];
      const replacement = edge.words.join(' ');
      cleanText += firstSeg.leadingWs + replacement;

      const rawStart = firstSeg.start;
      const rawEnd = lastSeg.end;
      const rawSpan = rawText.slice(rawStart, rawEnd);
      if (replacement !== rawSpan) {
        corrections.push({
          original: rawSpan,
          replacement,
          start: rawStart,
          end: rawEnd,
          op: edge.op,
          candidates: [replacement],
        });
      }
      const perTokCost = edge.words.length > 0 ? Math.max(0, edge.cost) / edge.words.length : 0;
      for (const w of edge.words) {
        tokens.push({
          text: w,
          rawText: rawSpan,
          rawStart,
          rawEnd,
          op: edge.op,
          editCost: Number(perTokCost.toFixed(3)),
        });
      }
    }
    cleanText += trailingWs;
    if (seenClean.has(cleanText)) continue;
    seenClean.add(cleanText);
    decodedList.push({
      cleanText,
      score: st.score,
      tokens,
      corrections,
    });
    if (decodedList.length >= Math.max(2, topK)) break;
  }

  return decodedList;
}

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

  async function check(text, { topK = 1 } = {}) {
    const t0 = performance.now();
    const rawText = String(text ?? '');
    const { segments, trailingWs } = segmentText(rawText, vocab);

    if (segments.length === 0) {
      return {
        ok: true,
        strategy: 'world-symspell',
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

    const edgesFrom = generateCandidateEdges(segments, vocab, { allowRealWord, joiners });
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
        strategy: 'world-symspell',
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

    const sols = solveLatticeBeam(rawText, segments, trailingWs, edgesFrom, vocab, {
      beamSize: Math.max(8, topK + 4),
      topK: Math.max(2, topK),
    });

    const best = sols[0];
    const margin = sols.length >= 2 ? Number((sols[1].score - sols[0].score).toFixed(3)) : 6.0;
    const prob = sols.length >= 2
      ? 1 / (1 + Math.exp(-Math.min(12, Math.max(-12, margin * 1.15))))
      : 0.98;
    const confidence = Number(prob.toFixed(4));

    // Attach top per-span candidate alternatives from secondary beam paths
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
      confidence: idx === 0 ? confidence : Number(Math.max(0.01, (1 - confidence) / Math.max(1, sols.length - 1)).toFixed(4)),
    }));

    return {
      ok: true,
      strategy: 'world-symspell',
      rawText,
      text: best.cleanText,
      cleanText: best.cleanText,
      changed: best.cleanText !== rawText,
      confidence,
      ambiguous: margin < 0.85,
      margin,
      corrections: best.corrections,
      tokens: best.tokens,
      alternatives,
      elapsedMs: performance.now() - t0,
    };
  }

  return {
    name: 'world-symspell',
    vocab,
    check,
    normalise: check,
    async close() {},
  };
}
