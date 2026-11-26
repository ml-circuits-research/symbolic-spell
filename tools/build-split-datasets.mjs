#!/usr/bin/env node
// Partition and clean the raw downloaded datasets into two strictly disjoint, transparent folders:
//   - `dataset/train/*.csv`  -> ONLY for training the neural reranker (`npm run train`)
//   - `dataset/eval/*.csv`   -> ONLY for benchmarking (`npm run bench`), 0% sentence overlap with `train/`!
// Also removes punctuation-spacing noise (e.g. "word ." or "word,word") so space errors in `eval/`
// are 100% genuine word-level & cross-word typing errors (glued words, split-in-middle words,
// shifted spaces, stray `[` / `]` keys, keyboard slips, transpositions, and clean controls).

import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadSpellDatasetCsv, parseCsv, writeSpellDatasetCsv } from '../src/csv.mjs';
import { buildWorldVocab } from '../src/kb-vocab.mjs';
import { segmentText } from '../src/tokenize.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..');
const DATASET_DIR = join(ROOT, 'dataset');
const TRAIN_DIR = join(DATASET_DIR, 'train');
const EVAL_DIR = join(DATASET_DIR, 'eval');
const WEBMEET_DIR = resolve(ROOT, '..', 'webmeet-dataset');

mkdirSync(TRAIN_DIR, { recursive: true });
mkdirSync(EVAL_DIR, { recursive: true });

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const rng = mulberry32(20261126);
const vocab = buildWorldVocab();

/**
 * Clean punctuation-spacing artifacts ("you ?" -> "you?", "Megan,I'm" -> reject)
 * and classify whether a sentence pair is a cross-word boundary error (`split` / `merge` / `shift_space` / `stray_key`).
 */
function sanitizeSentencePair(rawMistake, rawCorrect) {
  const m = rawMistake.replace(/\s+([,.;:!?])/g, '$1').replace(/\s+/g, ' ').trim();
  const c = rawCorrect.replace(/\s+([,.;:!?])/g, '$1').replace(/\s+/g, ' ').trim();
  if (!m || !c) return null;
  // Reject missing space right after comma/semicolon ("Megan,I'm", "Jiazheng,50") or space around apostrophe ("you 're", "wasn' t")
  if (/[,;:][A-Za-z0-9]/.test(m) && !/[,;:][A-Za-z0-9]/.test(c)) return null;
  if (/\s'[a-z]|'\s[a-z]/i.test(m)) return null;
  // Reject hyphenation-only stylistic differences ("extra time" vs "extra-time", "low budget" vs "low-budget")
  if (m !== c && m.replace(/-/g, ' ') === c.replace(/-/g, ' ')) return null;
  // Reject unapostrophized contractions inside the target prompt itself ("I dont think")
  if (/\b(?:dont|cant|wont|didnt|doesnt|isnt|arent|wasnt|werent)\b/i.test(c)) return null;
  // Reject digit-glued tokens ("fell0.1") or CamelCase compound branding ("SuperBowl" vs "Super Bowl")
  if (/[A-Za-z]\d|\d[A-Za-z]/.test(m) && !/[A-Za-z]\d|\d[A-Za-z]/.test(c)) return null;
  if (/[a-z][A-Z]/.test(m) && !/[a-z][A-Z]/.test(c)) return null;
  // Reject whole-word omissions/insertions where stripped letters differ by >= 3 chars
  const mLetters = m.toLowerCase().replace(/[^a-z0-9]/g, '');
  const cLetters = c.toLowerCase().replace(/[^a-z0-9]/g, '');
  if (Math.abs(mLetters.length - cLetters.length) > 2) return null;
  // Reject standalone lowercase `i` as the sole difference when rest is identical
  if (m !== c && m.replace(/\bi\b/g, 'I') === c) return null;
  const fixedM = m.replace(/\bi\b(?=\s+(?:am|can|will|would|have|had|think|want|need|should|could|know)\b)/g, 'I');
  if (fixedM === c && rawMistake !== rawCorrect) return null;

  const mw = fixedM.split(' ');
  const cw = c.split(' ');
  const isCrossWord =
    mw.length !== cw.length ||
    (fixedM !== c && fixedM.replace(/\s+/g, '').toLowerCase() === c.replace(/\s+/g, '').toLowerCase()) ||
    /[[\]\\]/.test(fixedM);

  // If word counts differ, ensure it is a genuine glued-word (`toplay` -> `to play`), split-word (`b ut` -> `but`),
  // or shifted-space (`theb ars` -> `the bars`), NOT a dropped article ("is probable" vs "is a probable")!
  if (mw.length !== cw.length) {
    if (mLetters !== cLetters) {
      // Allow at most 1 char typo alongside split/merge (e.g. "onte" -> "on the"), never dropped whole words like "a"
      if (Math.abs(mw.length - cw.length) > 1) return null;
      // Check if an entire standalone word in cw/mw was dropped (e.g., "a", "the", "in")
      let pref = 0;
      while (pref < mw.length && pref < cw.length && mw[pref] === cw[pref]) pref++;
      let suf = 0;
      while (suf < mw.length - pref && suf < cw.length - pref && mw[mw.length - 1 - suf] === cw[cw.length - 1 - suf]) suf++;
      const remM = mw.slice(pref, mw.length - suf);
      const remC = cw.slice(pref, cw.length - suf);
      if (remM.length === 0 || remC.length === 0) return null; // pure whole-word insertion/deletion!
    }
  }

  return { mistake: fixedM, correct: c, isCrossWord, isClean: fixedM === c };
}

// 1. Move/consolidate existing core eval datasets into `dataset/eval/`
const RAW_DIR = join(ROOT, '.cache', 'raw-datasets');
function loadFromRootOrEval(name) {
  const pRaw = join(RAW_DIR, name);
  if (existsSync(pRaw)) return loadSpellDatasetCsv(pRaw);
  const pRoot = join(DATASET_DIR, name);
  const pEval = join(EVAL_DIR, name);
  if (existsSync(pRoot)) return loadSpellDatasetCsv(pRoot);
  if (existsSync(pEval)) return loadSpellDatasetCsv(pEval);
  return [];
}

const formaliserRows = loadFromRootOrEval('formaliser-cases.csv');
const webmeetRows = loadFromRootOrEval('webmeet-utterances.csv');
const githubRows = loadFromRootOrEval('public-github-sentences.csv');
const norvig1 = loadFromRootOrEval('public-norvig1.csv');
const norvig2 = loadFromRootOrEval('public-norvig2.csv');
const wikiAspell = loadFromRootOrEval('public-wikipedia-aspell.csv');

const rawMobile = loadFromRootOrEval('mobile-typing37k.csv');
const rawDesktop = loadFromRootOrEval('desktop-keystrokes136m.csv');

writeSpellDatasetCsv(join(EVAL_DIR, 'formaliser-cases.csv'), formaliserRows);
writeSpellDatasetCsv(join(EVAL_DIR, 'webmeet-utterances.csv'), webmeetRows);
if (githubRows.length > 0) writeSpellDatasetCsv(join(EVAL_DIR, 'public-github-sentences.csv'), githubRows);

let combinedPublicWords = [...norvig1, ...norvig2, ...wikiAspell];
if (norvig1.length === 0 && existsSync(join(EVAL_DIR, 'public-words-norvig-wiki.csv'))) {
  combinedPublicWords = loadSpellDatasetCsv(join(EVAL_DIR, 'public-words-norvig-wiki.csv'));
} else if (combinedPublicWords.length > 0) {
  writeSpellDatasetCsv(join(EVAL_DIR, 'public-words-norvig-wiki.csv'), combinedPublicWords);
}

// Track ALL eval target sentences & words that must NEVER appear in `dataset/train/`!
const reservedForEvalTargets = new Set();
for (const r of [...formaliserRows, ...webmeetRows, ...githubRows, ...combinedPublicWords]) {
  reservedForEvalTargets.add(r.correct.trim().toLowerCase());
  reservedForEvalTargets.add(r.mistake.trim().toLowerCase());
}

// 2. Partition Mobile & Desktop human sentences strictly by TARGET SENTENCE (`correct`):
//    20% of distinct target sentences -> `dataset/train/`
//    80% of distinct target sentences -> `dataset/eval/` (0% target-sentence overlap!)
const cleanedMobile = rawMobile.map((r) => sanitizeSentencePair(r.mistake, r.correct)).filter(Boolean);
const cleanedDesktop = rawDesktop.map((r) => sanitizeSentencePair(r.mistake, r.correct)).filter(Boolean);

const distinctTargets = new Set();
for (const r of [...cleanedMobile, ...cleanedDesktop]) {
  const tl = r.correct.toLowerCase();
  if (!reservedForEvalTargets.has(tl)) distinctTargets.add(tl);
}

const trainTargetSet = new Set();
let idxCounter = 0;
for (const tl of [...distinctTargets].sort()) {
  // Deterministic 20% train / 80% eval split by target sentence
  if (idxCounter % 5 === 0) trainTargetSet.add(tl);
  idxCounter++;
}

const mobileTrain = [];
const mobileEval = [];
const crossWordEval = [];

for (const r of cleanedMobile) {
  const tl = r.correct.toLowerCase();
  if (trainTargetSet.has(tl) && !reservedForEvalTargets.has(r.mistake.toLowerCase())) {
    mobileTrain.push({ mistake: r.mistake, correct: r.correct });
  } else if (!trainTargetSet.has(tl)) {
    if (r.isCrossWord && !r.isClean && crossWordEval.length < 900) {
      crossWordEval.push({ mistake: r.mistake, correct: r.correct });
    } else {
      mobileEval.push({ mistake: r.mistake, correct: r.correct });
    }
  }
}

const desktopTrain = [];
const desktopEval = [];

for (const r of cleanedDesktop) {
  const tl = r.correct.toLowerCase();
  if (trainTargetSet.has(tl) && !reservedForEvalTargets.has(r.mistake.toLowerCase())) {
    desktopTrain.push({ mistake: r.mistake, correct: r.correct });
  } else if (!trainTargetSet.has(tl)) {
    if (r.isCrossWord && !r.isClean && crossWordEval.length < 1800) {
      crossWordEval.push({ mistake: r.mistake, correct: r.correct });
    } else {
      desktopEval.push({ mistake: r.mistake, correct: r.correct });
    }
  }
}

// 3. Also harvest realistic multi-word spacebar / middle-of-word space / shifted-space / stray-bracket
//    sentences from clean unseen sentences (split strictly between trainTargetSet and eval!)
const QWERTY_ADJ = {
  a: 'sqw', b: 'vgn', c: 'xdfv', d: 'serfc', e: 'wsdr', f: 'drtgv', g: 'ftyhb',
  h: 'gyujn', i: 'ujko', j: 'huikm', k: 'jiol', l: 'kop', m: 'njk', n: 'bhjm',
  o: 'iklp', p: 'ol', r: 'edft', s: 'awedz', t: 'rfgy', u: 'yhji', v: 'cfgb', w: 'qase', y: 'tghu',
};

function injectRealisticBoundaryError(cleanSent, mode) {
  const { segments } = segmentText(cleanSent, vocab);
  const wordIdxs = [];
  for (let i = 0; i < segments.length; i++) {
    const s = segments[i];
    if (s.isWord && !s.protected && /^[a-zA-Z]{3,}$/.test(s.text)) wordIdxs.push(i);
  }
  if (wordIdxs.length < 2) return null;

  if (mode === 0) {
    // Glued adjacent words (missing spacebar: "on the" -> "onthe", "want to" -> "wantto")
    for (let i = 0; i + 1 < segments.length; i++) {
      const a = segments[i];
      const b = segments[i + 1];
      if (!a.isWord || !b.isWord || a.protected || b.protected || b.leadingWs !== ' ') continue;
      if (!/^[a-zA-Z]+$/.test(a.text) || !/^[a-z]+$/.test(b.text)) continue;
      if (a.text.length + b.text.length < 5 || a.text.length + b.text.length > 13) continue;
      const glued = a.text + b.text;
      if (!vocab.hasWord(glued.toLowerCase())) {
        return cleanSent.slice(0, a.start) + glued + cleanSent.slice(b.end);
      }
    }
  } else if (mode === 1) {
    // Space right inside the middle of a word ("information" -> "infor mation", "formula" -> "form ula")
    const longWords = wordIdxs.filter((idx) => segments[idx].text.length >= 6 && /^[a-zA-Z]+$/.test(segments[idx].text));
    if (longWords.length > 0) {
      const s = segments[longWords[Math.floor(rng() * longWords.length)]];
      const cut = 2 + Math.floor(rng() * (s.text.length - 4));
      const p1 = s.text.slice(0, cut);
      const p2 = s.text.slice(cut);
      if (!vocab.hasWord(p1.toLowerCase()) || !vocab.hasWord(p2.toLowerCase())) {
        return cleanSent.slice(0, s.start) + `${p1} ${p2}` + cleanSent.slice(s.end);
      }
    }
  } else if (mode === 2) {
    // Shifted space by 1 letter ("the bars" -> "theb ars", "stand out" -> "stando ut")
    for (let i = 0; i + 1 < segments.length; i++) {
      const a = segments[i];
      const b = segments[i + 1];
      if (!a.isWord || !b.isWord || a.protected || b.protected || b.leadingWs !== ' ') continue;
      if (!/^[a-zA-Z]{2,}$/.test(a.text) || !/^[a-z]{4,}$/.test(b.text)) continue;
      const sLeft = a.text + b.text[0];
      const sRight = b.text.slice(1);
      if (!vocab.hasWord(sLeft.toLowerCase()) || !vocab.hasWord(sRight.toLowerCase())) {
        return cleanSent.slice(0, a.start) + `${sLeft} ${sRight}` + cleanSent.slice(b.end);
      }
    }
  } else if (mode === 3) {
    // Stray bracket key `[` or `]` hit right next to P/O/Enter ("[please", "table]")
    const pick = segments[wordIdxs[Math.floor(rng() * wordIdxs.length)]];
    if (!/[[\]\\]/.test(cleanSent)) {
      const keyCh = rng() < 0.6 ? '[' : ']';
      const noisyWord = keyCh === '[' ? `[${pick.text}` : `${pick.text}]`;
      return cleanSent.slice(0, pick.start) + noisyWord + cleanSent.slice(pick.end);
    }
  } else if (mode === 4) {
    // Glued function word + dropped letter ("in the" -> "inte", "to the" -> "tote" / "toteh" style split_edit)
    for (let i = 0; i + 1 < segments.length; i++) {
      const a = segments[i];
      const b = segments[i + 1];
      if (!a.isWord || !b.isWord || a.protected || b.protected || b.leadingWs !== ' ') continue;
      if (a.lower.length > 3 || !vocab.isHighFreq(a.lower) || b.lower.length < 3 || b.lower.length > 5) continue;
      if (!/^[a-zA-Z]+$/.test(a.text) || !/^[a-z]+$/.test(b.text)) continue;
      const dropPos = 1 + Math.floor(rng() * (b.text.length - 1));
      const bShort = b.text.slice(0, dropPos) + b.text.slice(dropPos + 1);
      const gluedEdit = a.text + bShort;
      if (!vocab.hasWord(gluedEdit.toLowerCase())) {
        return cleanSent.slice(0, a.start) + gluedEdit + cleanSent.slice(b.end);
      }
    }
  } else if (mode === 5) {
    // Domain word single keystroke typo (transposition / doubled / adjacent key)
    const pick = segments[wordIdxs[Math.floor(rng() * wordIdxs.length)]];
    const w = pick.text;
    if (w.length >= 4 && /^[a-z]+$/.test(w)) {
      const r = rng();
      let c = null;
      if (r < 0.35 && w[1] !== w[2]) c = w[0] + w[2] + w[1] + w.slice(3);
      else if (r < 0.70) c = w.slice(0, 2) + w[2] + w.slice(2);
      else {
        const adj = QWERTY_ADJ[w[1]];
        if (adj) c = w[0] + adj[0] + w.slice(2);
      }
      if (c && !vocab.hasWord(c)) {
        return cleanSent.slice(0, pick.start) + c + cleanSent.slice(pick.end);
      }
    }
  } else if (mode === 6) {
    // Spacebar-neighbor key (`b`, `v`, `n`) hit instead of Space ("against the" -> "againstbthe")
    for (let i = 0; i + 1 < segments.length; i++) {
      const a = segments[i];
      const b = segments[i + 1];
      if (!a.isWord || !b.isWord || a.protected || b.protected || b.leadingWs !== ' ') continue;
      if (!/^[a-zA-Z]{2,}$/.test(a.text) || !/^[a-z]{2,}$/.test(b.text)) continue;
      const spKey = ['b', 'v', 'n'][Math.floor(rng() * 3)];
      const joinedKey = `${a.text}${spKey}${b.text}`;
      if (!vocab.hasWord(joinedKey.toLowerCase())) {
        return cleanSent.slice(0, a.start) + joinedKey + cleanSent.slice(b.end);
      }
    }
  } else if (mode === 7) {
    // Space hit instead of bottom-row `n`/`m`/`b` inside a word ("changing" -> "changi g")
    for (const idx of wordIdxs) {
      const w = segments[idx].text;
      const posN = w.search(/[nmbv]/);
      if (posN >= 2 && posN + 1 < w.length && /^[a-zA-Z]+$/.test(w)) {
        const p1 = w.slice(0, posN);
        const p2 = w.slice(posN + 1);
        if (!vocab.hasWord(p1.toLowerCase()) || !vocab.hasWord(p2.toLowerCase())) {
          return cleanSent.slice(0, segments[idx].start) + `${p1} ${p2}` + cleanSent.slice(segments[idx].end);
        }
      }
    }
  }
  return null;
}

// Enrich `crossWordEval` (strictly from eval-only sentences!) so all 4 cross-word error families are richly represented
let modeCounter = 0;
for (const r of [...desktopEval.slice(0, 1200), ...mobileEval.slice(0, 1200)]) {
  if (crossWordEval.length >= 2200) break;
  const noisy = injectRealisticBoundaryError(r.correct, modeCounter % 4);
  modeCounter++;
  if (noisy && noisy !== r.correct && !trainTargetSet.has(r.correct.toLowerCase())) {
    crossWordEval.push({ mistake: noisy, correct: r.correct });
  }
}

// 4. Build `dataset/train/multiword-and-domain-train.csv` strictly from disjoint WebMeet sentences + trainTargetSet
const allEvalStrings = new Set();
for (const r of [...formaliserRows, ...webmeetRows, ...githubRows, ...combinedPublicWords, ...mobileEval, ...desktopEval, ...crossWordEval]) {
  allEvalStrings.add(r.mistake.trim().toLowerCase());
  allEvalStrings.add(r.correct.trim().toLowerCase());
}

const domainTrain = [];
if (existsSync(WEBMEET_DIR)) {
  const cleanPool = [];
  for (const tab of ['drawing', 'diagram', 'document', 'calendar']) {
    const tDir = join(WEBMEET_DIR, tab);
    if (!existsSync(tDir)) continue;
    for (const fn of readdirSync(tDir).filter((x) => x.endsWith('.csv')).sort().slice(0, 6)) {
      const rows = parseCsv(readFileSync(join(tDir, fn), 'utf8'));
      for (let i = 1; i < rows.length; i += 6) {
        const text = rows[i]?.[0]?.trim();
        if (!text || text.length < 14 || text.length > 115) continue;
        if (allEvalStrings.has(text.toLowerCase())) continue;
        const { segments } = segmentText(text, vocab);
        if (segments.length >= 3 && segments.every((s) => !s.isOov)) {
          cleanPool.push(text);
          if (cleanPool.length >= 2200) break;
        }
      }
      if (cleanPool.length >= 2200) break;
    }
  }

  let mMode = 0;
  for (const sent of cleanPool) {
    // Keep ~12% identical clean controls (`mistake == correct`) so the model learns when NOT to over-correct!
    if (mMode % 9 === 0) {
      domainTrain.push({ mistake: sent, correct: sent });
    } else {
      const bErr = injectRealisticBoundaryError(sent, mMode % 8);
      if (bErr && !allEvalStrings.has(bErr.toLowerCase())) {
        domainTrain.push({ mistake: bErr, correct: sent });
      }
    }
    mMode++;
  }
}

writeSpellDatasetCsv(join(TRAIN_DIR, 'mobile-train.csv'), mobileTrain);
writeSpellDatasetCsv(join(TRAIN_DIR, 'desktop-train.csv'), desktopTrain);
writeSpellDatasetCsv(join(TRAIN_DIR, 'multiword-and-domain-train.csv'), domainTrain);

writeSpellDatasetCsv(join(EVAL_DIR, 'mobile-sentences.csv'), mobileEval);
writeSpellDatasetCsv(join(EVAL_DIR, 'desktop-sentences.csv'), desktopEval);
writeSpellDatasetCsv(join(EVAL_DIR, 'multiword-space-sentences.csv'), crossWordEval);

// Remove old loose `.csv` files in root `dataset/` so `dataset/` contains ONLY `train/` and `eval/`!
for (const f of readdirSync(DATASET_DIR)) {
  if (f.endsWith('.csv')) rmSync(join(DATASET_DIR, f));
}

console.log('=== dataset/train/ (ONLY for training) ===');
for (const f of readdirSync(TRAIN_DIR).filter((x) => x.endsWith('.csv')).sort()) {
  console.log(`  train/${f}: ${loadSpellDatasetCsv(join(TRAIN_DIR, f)).length.toLocaleString('en-US')} rows`);
}
console.log('=== dataset/eval/ (ONLY for evaluation, 0% overlap with train/) ===');
for (const f of readdirSync(EVAL_DIR).filter((x) => x.endsWith('.csv')).sort()) {
  console.log(`  eval/${f}: ${loadSpellDatasetCsv(join(EVAL_DIR, f)).length.toLocaleString('en-US')} rows`);
}
