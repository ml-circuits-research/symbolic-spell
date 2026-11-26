// Strategy 4: Z3 MaxSMT Character-Span Orthographic Lattice Spellchecker.
// Extracted from z3-formaliser/src/spell/z3-spell.mjs and upgraded to combine
// @sop-knowledge-worlds with general English frequencies & productive morphology protection.

import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { buildSpellVocab, VALID_SHORT_ENGLISH_WORDS } from '../vocab.mjs';
import { buildWorldVocab, DEFAULT_KNOWLEDGE_DIR } from '../kb-vocab.mjs';
import { preserveCase, segmentText } from '../tokenize.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..', '..');

async function loadZ3Module(explicitModule) {
  if (explicitModule) return explicitModule;
  const candidates = [
    join(ROOT, 'node_modules', 'z3-solver', 'build', 'node.js'),
    join(ROOT, '..', 'soplang-words-lib', 'experiments', 'node_modules', 'z3-solver', 'build', 'node.js'),
    join(ROOT, '..', 'z3-formaliser', 'node_modules', 'z3-solver', 'build', 'node.js'),
  ];
  for (const p of candidates) {
    if (existsSync(p)) return await import(pathToFileURL(p).href);
  }
  return await import('z3-solver');
}

function parseSmtBools(output) {
  const lines = String(output || '').split(/\r?\n/);
  const statusLine = lines.find((l) => /^(sat|unsat|unknown)\b/.test(l.trim()))?.trim() ?? 'unknown';
  const values = new Map();
  if (statusLine !== 'sat') return { status: statusLine, values };

  const re = /\(\s*([A-Za-z0-9_]+)\s+(true|false)\s*\)/g;
  let m;
  while ((m = re.exec(output)) !== null) {
    values.set(m[1], m[2] === 'true');
  }
  return { status: statusLine, values };
}

function isValidSplitPiece(piece, vocab) {
  if (!vocab.hasWord(piece)) return false;
  if (piece.length <= 2) return VALID_SHORT_ENGLISH_WORDS.has(piece);
  if (piece.length === 3) {
    return vocab.isDomainWord(piece) || vocab.isHighFreq(piece) || vocab.getFrequency(piece) >= 300;
  }
  return piece.length >= 4;
}

function isHorizSpace(ws) {
  return ws.length > 0 && /^[ \t]+$/.test(ws);
}

function computeInternalPairBonus(w1, w2, vocab) {
  if (vocab.hasBigram(w1, w2)) return 5;
  if (vocab.isHighFreq(w1) && vocab.isHighFreq(w2)) return 3;
  if ((vocab.isHighFreq(w1) && vocab.hasWord(w2)) || (vocab.hasWord(w1) && vocab.isHighFreq(w2))) return 1;
  return 0;
}

function buildOrthographicLattice(segments, vocab) {
  const candidates = [];
  const segCover = Array.from({ length: segments.length }, () => []);

  function addCand(c) {
    const id = candidates.length;
    const cand = { ...c, id, varName: `c_${id}` };
    candidates.push(cand);
    for (let s = cand.startSeg; s <= cand.endSeg; s++) {
      segCover[s].push(cand);
    }
    return cand;
  }

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];

    if (seg.protected) {
      addCand({
        startSeg: i,
        endSeg: i,
        words: [seg.text],
        op: seg.kind === 'PUNCT' ? 'punct' : 'pass_through',
        smtCost: 0,
        editCost: 0,
        inVocabTarget: false,
      });
      continue;
    }

    if (seg.inVocab) {
      const normKeep = seg.shiftHoldTypo ? preserveCase(seg.text, seg.lower) : seg.text;
      addCand({
        startSeg: i,
        endSeg: i,
        words: [normKeep],
        op: seg.shiftHoldTypo ? 'edit' : 'keep',
        smtCost: 0,
        editCost: 0,
        inVocabTarget: true,
      });
      continue;
    }

    const q = seg.lower;
    const rawUnknownCost = q.length <= 4 ? 9 : 13;
    addCand({
      startSeg: i,
      endSeg: i,
      words: [seg.text],
      op: 'raw_unknown',
      smtCost: rawUnknownCost,
      editCost: rawUnknownCost,
      inVocabTarget: false,
    });

    const cleanQ = q.replace(/'/g, '');
    if (q.length >= 3 && /^[a-z']+$/.test(q)) {
      const maxDist = cleanQ.length >= 4 ? 2 : 1;
      const hits = vocab.lookup(q, { maxDist });
      const d1NonTransCount = hits.filter((h) => h.dist === 1 && h.kind !== 'transpose' && h.kind !== 'doubled' && h.kind !== 'undoubled').length;
      const d2Count = hits.filter((h) => h.dist === 2).length;

      let kept = 0;
      for (const h of hits) {
        if (kept >= 8) break;
        if (h.dist === 2 && (cleanQ.length < 4 || h.word.length < 4)) continue;

        let cost;
        if (h.dist === 1) {
          if (h.kind === 'transpose' || h.kind === 'doubled' || h.kind === 'undoubled') {
            cost = 4;
          } else if (h.kind === 'ins' || h.kind === 'del' || h.keyAdj || h.vowelSwap) {
            cost = 6;
          } else {
            cost = q.length <= 4 ? 9 : 8;
          }
          if (h.isDomain || h.freq >= 5000) cost = Math.max(3, cost - 1);
          if (q.length <= 4 && h.kind !== 'transpose' && h.kind !== 'doubled' && !h.isHighFreq && !h.isDomain && h.freq < 1000) {
            cost += Math.min(5, Math.max(0, d1NonTransCount - 2));
          }
        } else {
          cost = h.sameSkeleton ? 10 : d2Count <= 2 ? 12 : 15;
          if (h.isDomain || h.freq >= 5000) cost -= 1;
        }

        const outWord = seg.capitalize ? preserveCase(seg.text, h.word) : h.word;
        addCand({
          startSeg: i,
          endSeg: i,
          words: [outWord],
          op: 'edit',
          smtCost: Math.max(2, cost),
          editCost: cost,
          inVocabTarget: true,
        });
        kept++;
      }
    }

    // 1-token SPLIT (1 -> 2 words), e.g. "onthe" -> "on the", "onte" -> "on the", "solidblue" -> "solid blue".
    if (q.length >= 4 && /^[a-z]+$/.test(q)) {
      const seenSplits = new Set();
      for (let k = 1; k < q.length; k++) {
        const left = q.slice(0, k);
        const right = q.slice(k);

        if (isValidSplitPiece(left, vocab) && isValidSplitPiece(right, vocab)) {
          const key = `${left}\0${right}`;
          if (!seenSplits.has(key)) {
            seenSplits.add(key);
            const hasHf = vocab.isHighFreq(left) || vocab.isHighFreq(right);
            const hasBg = vocab.hasBigram(left, right);
            const rawSplitCost = hasBg ? 4 : hasHf ? 5 : 8;
            const bonus = computeInternalPairBonus(left, right, vocab);
            const smtCost = Math.max(2, rawSplitCost - bonus);
            addCand({
              startSeg: i,
              endSeg: i,
              words: [seg.capitalize ? preserveCase(seg.text, left) : left, right],
              op: 'split',
              smtCost,
              editCost: rawSplitCost,
              inVocabTarget: true,
            });
          }
          continue;
        }

        if (vocab.isHighFreq(left) && right.length >= 2 && right.length <= 6) {
          const rightHits = vocab.lookup(right, { maxDist: 1 });
          let added = 0;
          for (const rh of rightHits) {
            if (!rh.isHighFreq && rh.word.length < 4) continue;
            if (!isValidSplitPiece(rh.word, vocab)) continue;
            const key = `${left}\0${rh.word}`;
            if (seenSplits.has(key)) continue;
            seenSplits.add(key);
            const rawCost = rh.isHighFreq ? 8 : 11;
            const bonus = computeInternalPairBonus(left, rh.word, vocab);
            const smtCost = Math.max(3, rawCost - bonus);
            addCand({
              startSeg: i,
              endSeg: i,
              words: [seg.capitalize ? preserveCase(seg.text, left) : left, rh.word],
              op: 'split',
              smtCost,
              editCost: rawCost,
              inVocabTarget: true,
            });
            if (++added >= 4) break;
          }
        } else if (vocab.isHighFreq(right) && left.length >= 2 && left.length <= 6) {
          const leftHits = vocab.lookup(left, { maxDist: 1 });
          let added = 0;
          for (const lh of leftHits) {
            if (!lh.isHighFreq && lh.word.length < 4) continue;
            if (!isValidSplitPiece(lh.word, vocab)) continue;
            const key = `${lh.word}\0${right}`;
            if (seenSplits.has(key)) continue;
            seenSplits.add(key);
            const rawCost = lh.isHighFreq ? 8 : 11;
            const bonus = computeInternalPairBonus(lh.word, right, vocab);
            const smtCost = Math.max(3, rawCost - bonus);
            addCand({
              startSeg: i,
              endSeg: i,
              words: [seg.capitalize ? preserveCase(seg.text, lh.word) : lh.word, right],
              op: 'split',
              smtCost,
              editCost: rawCost,
              inVocabTarget: true,
            });
            if (++added >= 4) break;
          }
        }
      }
    }
  }

  // 2-token MERGE & SHIFT_SPACE windows (when at least 1 token is OOV).
  for (let i = 0; i + 1 < segments.length; i++) {
    const s1 = segments[i];
    const s2 = segments[i + 1];
    if (!s1.isWord || !s2.isWord || s1.protected || s2.protected) continue;
    if (!isHorizSpace(s2.leadingWs)) continue;
    if (!s1.isOov && !s2.isOov) continue;
    if (!/^[a-z]+$/.test(s1.lower) || !/^[a-z]+$/.test(s2.lower)) continue;

    const concat = s1.lower + s2.lower;
    if (concat.length > 24) continue;

    if (vocab.hasWord(concat)) {
      addCand({
        startSeg: i,
        endSeg: i + 1,
        words: [s1.capitalize ? preserveCase(s1.text, concat) : concat],
        op: 'merge',
        smtCost: 3,
        editCost: 3,
        inVocabTarget: true,
      });
    } else if (concat.length >= 5) {
      const hits = vocab.lookup(concat, { maxDist: 1 });
      if (hits.length > 0) {
        const h = hits[0];
        addCand({
          startSeg: i,
          endSeg: i + 1,
          words: [s1.capitalize ? preserveCase(s1.text, h.word) : h.word],
          op: 'merge',
          smtCost: 9,
          editCost: 9,
          inVocabTarget: true,
        });
      }
    }

    for (let k = 1; k < concat.length; k++) {
      if (k === s1.lower.length) continue;
      const left = concat.slice(0, k);
      const right = concat.slice(k);
      if (!isValidSplitPiece(left, vocab) || !isValidSplitPiece(right, vocab)) continue;

      const rawCost = 5;
      const bonus = computeInternalPairBonus(left, right, vocab);
      const smtCost = Math.max(1, rawCost - bonus);
      addCand({
        startSeg: i,
        endSeg: i + 1,
        words: [s1.capitalize ? preserveCase(s1.text, left) : left, right],
        op: 'shift_space',
        smtCost,
        editCost: rawCost,
        inVocabTarget: true,
      });
    }
  }

  // 3-token MERGE & SHIFT_SPACE windows (when at least 1 token is OOV).
  for (let i = 0; i + 2 < segments.length; i++) {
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
      addCand({
        startSeg: i,
        endSeg: i + 2,
        words: [s1.capitalize ? preserveCase(s1.text, concat3) : concat3],
        op: 'merge',
        smtCost: 5,
        editCost: 5,
        inVocabTarget: true,
      });
    }

    for (let k = 1; k < concat3.length; k++) {
      const left = concat3.slice(0, k);
      const right = concat3.slice(k);
      if (!isValidSplitPiece(left, vocab) || !isValidSplitPiece(right, vocab)) continue;
      const rawCost = 7;
      const bonus = computeInternalPairBonus(left, right, vocab);
      const smtCost = Math.max(2, rawCost - bonus);
      addCand({
        startSeg: i,
        endSeg: i + 2,
        words: [s1.capitalize ? preserveCase(s1.text, left) : left, right],
        op: 'shift_space',
        smtCost,
        editCost: rawCost,
        inVocabTarget: true,
      });
    }
  }

  return { candidates, segCover };
}

function encodeSpellSmt(segments, lattice, vocab) {
  const { candidates, segCover } = lattice;
  const lines = [];
  const queryVars = [];
  const choiceVars = [];
  const bigramEdges = [];

  // Only segments with >1 covering candidate require Z3 Bool variables; fixed singletons are folded directly.
  const isSegActive = segCover.map((cov) => cov.length > 1);
  for (const c of candidates) {
    let active = false;
    for (let s = c.startSeg; s <= c.endSeg; s++) {
      if (isSegActive[s]) { active = true; break; }
    }
    c.isActiveVar = active;
    if (active) {
      lines.push(`(declare-const ${c.varName} Bool)`);
      queryVars.push(c.varName);
      choiceVars.push(c.varName);
    }
  }

  for (let s = 0; s < segments.length; s++) {
    if (!isSegActive[s]) continue;
    const cov = segCover[s];
    const names = cov.map((c) => c.varName).join(' ');
    lines.push(`(assert (or ${names}))`);
    lines.push(`(assert ((_ at-most 1) ${names}))`);
  }

  for (const c of candidates) {
    if (c.isActiveVar && c.smtCost > 0) {
      lines.push(`(assert-soft (not ${c.varName}) :weight ${c.smtCost})`);
    }
  }

  for (let s = 0; s + 1 < segments.length; s++) {
    const nextSeg = segments[s + 1];
    if (!nextSeg.leadingWs) continue;
    if (!isSegActive[s] && !isSegActive[s + 1]) continue;

    const endingAtS = segCover[s].filter((c) => c.endSeg === s && c.words.length > 0);
    const startingAtNext = segCover[s + 1].filter((c) => c.startSeg === s + 1 && c.words.length > 0);

    for (const c1 of endingAtS) {
      const w1 = c1.words[c1.words.length - 1].toLowerCase();
      for (const c2 of startingAtNext) {
        const w2 = c2.words[0].toLowerCase();
        let bonus = 0;
        if (vocab.hasBigram(w1, w2)) bonus = 4;
        else if (vocab.isHighFreq(w1) && vocab.isHighFreq(w2)) bonus = 3;
        else if ((vocab.isHighFreq(w1) && c2.inVocabTarget) || (c1.inVocabTarget && vocab.isHighFreq(w2))) bonus = 1;

        if (bonus > 0) {
          if (c1.isActiveVar && c2.isActiveVar) {
            lines.push(`(assert-soft (and ${c1.varName} ${c2.varName}) :weight ${bonus})`);
          } else if (c1.isActiveVar) {
            lines.push(`(assert-soft ${c1.varName} :weight ${bonus})`);
          } else if (c2.isActiveVar) {
            lines.push(`(assert-soft ${c2.varName} :weight ${bonus})`);
          }
          bigramEdges.push({ c1Id: c1.id, c2Id: c2.id, bonus });
        }
      }
    }
  }

  return {
    smtBody: lines.join('\n'),
    queryVars,
    choiceVars,
    bigramEdges,
  };
}

function decodeModel(rawText, segments, trailingWs, lattice, bigramEdges, valuesMap) {
  const chosen = [];
  const chosenIds = new Set();
  for (const c of lattice.candidates) {
    if (!c.isActiveVar || valuesMap.get(c.varName) === true) {
      chosen.push(c);
      chosenIds.add(c.id);
    }
  }
  chosen.sort((a, b) => a.startSeg - b.startSeg);

  let cleanText = '';
  let totalEditCost = 0;
  let smtCostSum = 0;
  const tokens = [];
  const corrections = [];

  for (const c of chosen) {
    const firstSeg = segments[c.startSeg];
    const lastSeg = segments[c.endSeg];
    const replacement = c.words.join(' ');
    cleanText += firstSeg.leadingWs + replacement;
    totalEditCost += c.editCost;
    smtCostSum += c.smtCost;

    const rawStart = firstSeg.start;
    const rawEnd = lastSeg.end;
    const rawSpan = rawText.slice(rawStart, rawEnd);
    const perTokCost = c.words.length > 0 ? c.editCost / c.words.length : 0;

    if (replacement !== rawSpan) {
      corrections.push({
        original: rawSpan,
        replacement,
        start: rawStart,
        end: rawEnd,
        op: c.op,
        candidates: [replacement],
      });
    }

    for (const w of c.words) {
      tokens.push({
        text: w,
        rawText: rawSpan,
        rawStart,
        rawEnd,
        op: c.op,
        editCost: perTokCost,
      });
    }
  }
  cleanText += trailingWs;

  let bonusEarned = 0;
  for (const edge of bigramEdges) {
    if (chosenIds.has(edge.c1Id) && chosenIds.has(edge.c2Id)) {
      bonusEarned += edge.bonus;
    }
  }

  return {
    cleanText,
    totalEditCost,
    objectiveCost: smtCostSum - bonusEarned,
    tokens,
    corrections,
  };
}

export async function createZ3Strategy({
  vocab: rawVocab,
  knowledgeDir = DEFAULT_KNOWLEDGE_DIR,
  overlayPaths,
  includeEnglishDict = true,
  timeoutMs = 2000,
  module: explicitModule,
} = {}) {
  let vocab;
  if (rawVocab) {
    vocab = typeof rawVocab.lookup === 'function' ? rawVocab : buildSpellVocab(rawVocab);
  } else {
    vocab = buildWorldVocab({ knowledgeDir, overlayPaths, includeEnglishDict });
  }

  const z3Mod = await loadZ3Module(explicitModule);
  const { Context, Z3, em } = await z3Mod.init();
  let ctx = new Context('symbolic_spell_z3');
  let solveCount = 0;

  async function maybeReset() {
    if (solveCount > 0 && solveCount % 250 === 0) {
      ctx = new Context(`symbolic_spell_z3_${solveCount}`);
    }
  }

  async function check(text, { topK = 1, timeout = timeoutMs } = {}) {
    const t0 = performance.now();
    const rawText = String(text ?? '');
    const { segments, trailingWs } = segmentText(rawText, vocab);

    const hasOov = segments.some((s) => s.isOov || s.shiftHoldTypo);
    if (!hasOov) {
      const tokens = segments.map((s) => ({
        text: s.text,
        rawText: s.text,
        rawStart: s.start,
        rawEnd: s.end,
        op: s.kind === 'PUNCT' ? 'punct' : s.protected ? 'pass_through' : 'keep',
        editCost: 0,
      }));
      const elapsedMs = performance.now() - t0;
      return {
        ok: true,
        strategy: 'z3',
        rawText,
        text: rawText,
        cleanText: rawText,
        changed: false,
        usedZ3: false,
        confidence: 0.98,
        totalEditCost: 0,
        margin: null,
        corrections: [],
        tokens,
        alternatives: [{ cleanText: rawText, totalEditCost: 0, tokens, confidence: 0.98 }],
        elapsedMs,
      };
    }

    await maybeReset();
    solveCount++;

    const lattice = buildOrthographicLattice(segments, vocab);
    const encoded = encodeSpellSmt(segments, lattice, vocab);

    const uniqueSols = [];
    const seenTexts = new Set();
    const effK = Math.max(2, topK);
    const maxIters = Math.max(effK, effK + 2);
    const queryStr = encoded.queryVars.length ? `(get-value (${encoded.queryVars.join(' ')}))` : '';

    if (encoded.queryVars.length === 0) {
      const trivial = decodeModel(rawText, segments, trailingWs, lattice, encoded.bigramEdges, new Map());
      return {
        ok: true,
        strategy: 'z3',
        rawText,
        text: trivial.cleanText,
        cleanText: trivial.cleanText,
        changed: trivial.cleanText !== rawText,
        usedZ3: false,
        confidence: 0.98,
        totalEditCost: 0,
        margin: null,
        corrections: trivial.corrections,
        tokens: trivial.tokens,
        alternatives: [{ cleanText: trivial.cleanText, totalEditCost: 0, tokens: trivial.tokens, confidence: 0.98 }],
        elapsedMs: performance.now() - t0,
      };
    }

    await Z3.eval_smtlib2_string(
      ctx.ptr,
      ['(push 1)', `(set-option :timeout ${timeout})`, encoded.smtBody].join('\n'),
    );

    try {
      for (let iter = 0; iter < maxIters && uniqueSols.length < effK; iter++) {
        const rawOut = await Z3.eval_smtlib2_string(ctx.ptr, `(check-sat)\n${queryStr}`);
        if (/\(error\b/.test(String(rawOut))) {
          if (uniqueSols.length > 0) break;
          return {
            ok: false,
            strategy: 'z3',
            status: 'error',
            error: String(rawOut).trim(),
            rawText,
            text: rawText,
            cleanText: rawText,
            changed: false,
            usedZ3: true,
            confidence: 0,
            totalEditCost: 0,
            margin: null,
            corrections: [],
            tokens: [],
            alternatives: [],
            elapsedMs: performance.now() - t0,
          };
        }

        const parsed = parseSmtBools(rawOut);
        if (parsed.status !== 'sat') break;

        const decoded = decodeModel(rawText, segments, trailingWs, lattice, encoded.bigramEdges, parsed.values);
        if (!seenTexts.has(decoded.cleanText)) {
          seenTexts.add(decoded.cleanText);
          uniqueSols.push(decoded);
        }

        if (uniqueSols.length < effK) {
          const chosenChoiceLits = [];
          for (const v of encoded.choiceVars) {
            if (parsed.values.get(v) === true) chosenChoiceLits.push(`(not ${v})`);
          }
          if (chosenChoiceLits.length > 0) {
            await Z3.eval_smtlib2_string(ctx.ptr, `(assert (or ${chosenChoiceLits.join(' ')}))`);
          } else {
            break;
          }
        }
      }
    } finally {
      try { await Z3.eval_smtlib2_string(ctx.ptr, '(pop 1)'); } catch {}
    }

    uniqueSols.sort((a, b) => a.objectiveCost - b.objectiveCost || a.totalEditCost - b.totalEditCost);
    const best = uniqueSols[0];
    const elapsedMs = performance.now() - t0;

    if (!best) {
      return {
        ok: false,
        strategy: 'z3',
        status: 'unsat',
        rawText,
        text: rawText,
        cleanText: rawText,
        changed: false,
        usedZ3: true,
        confidence: 0.5,
        totalEditCost: 0,
        margin: null,
        corrections: [],
        tokens: [],
        alternatives: [],
        elapsedMs,
      };
    }

    const margin = uniqueSols.length >= 2 ? uniqueSols[1].objectiveCost - uniqueSols[0].objectiveCost : 8;
    const confidence = Number(Math.min(0.99, Math.max(0.35, 0.72 + Math.min(8, margin) * 0.03 - best.totalEditCost * 0.008)).toFixed(3));

    const alternatives = uniqueSols.slice(0, Math.max(1, topK)).map((sol, idx) => ({
      cleanText: sol.cleanText,
      totalEditCost: sol.totalEditCost,
      tokens: sol.tokens,
      confidence: idx === 0 ? confidence : Number(Math.max(0.1, confidence - 0.25 * idx).toFixed(3)),
    }));

    return {
      ok: true,
      strategy: 'z3',
      rawText,
      text: best.cleanText,
      cleanText: best.cleanText,
      changed: best.cleanText !== rawText,
      usedZ3: true,
      confidence,
      totalEditCost: best.totalEditCost,
      margin,
      corrections: best.corrections,
      tokens: best.tokens,
      alternatives,
      elapsedMs,
    };
  }

  return {
    name: 'z3',
    vocab,
    check,
    normalise: check,
    async close() {
      if (!ctx) return;
      ctx = null;
      await z3Mod.killThreads?.(em);
    },
  };
}
