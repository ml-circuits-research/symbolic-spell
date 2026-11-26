#!/usr/bin/env node
// Expand lexical coverage of `symbolic-spell` to 15,000–25,000+ distinct English words across:
//   1. `dataset/eval/public-birkbeck-human.csv` — real human misspellings across thousands of distinct
//      English target words from Birkbeck / Roger Mitton's archive (`missp.dat`), strictly disjoint from train/.
//   2. `dataset/train/broad-english-train.csv` (2,000 unique sentences) &
//      `dataset/eval/broad-english-sentences.csv` (12,000 unique sentences) — clean English prose
//      harvested from WikiText-2 + Project Gutenberg (`big.txt`) maximizing distinct vocabulary diversity,
//      with realistic human typing noise (transpositions, QWERTY slips, doubles/omissions, glued words,
//      split-in-middle spaces, shifted spaces, stray brackets) + 10% untouched clean controls.

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadSpellDatasetCsv, writeSpellDatasetCsv } from '../src/csv.mjs';
import { damerauLevenshtein } from '../src/distance.mjs';
import { buildWorldVocab } from '../src/kb-vocab.mjs';
import { segmentText } from '../src/tokenize.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..');
const DATASET_DIR = join(ROOT, 'dataset');
const TRAIN_DIR = join(DATASET_DIR, 'train');
const EVAL_DIR = join(DATASET_DIR, 'eval');
const RAW_DIR = join(ROOT, '.cache', 'raw-datasets');

mkdirSync(TRAIN_DIR, { recursive: true });
mkdirSync(EVAL_DIR, { recursive: true });
mkdirSync(RAW_DIR, { recursive: true });

const BIRKBECK_URL = 'https://www.dcs.bbk.ac.uk/~ROGER/missp.dat';
const WIKITEXT_TRAIN_URL = 'https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt';
const WIKITEXT_VALID_URL = 'https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt';
const BIG_TXT_URL = 'https://raw.githubusercontent.com/dscape/spell/master/test/resources/big.txt';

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

async function fetchCachedText(url, filename) {
  const path = join(RAW_DIR, filename);
  if (existsSync(path)) return readFileSync(path, 'utf8');
  console.log(`Downloading ${filename} from ${url}...`);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed ${url}: HTTP ${res.status}`);
  const txt = await res.text();
  writeFileSync(path, txt, 'utf8');
  return txt;
}

const QWERTY_NEIGHBORS = {
  a: 'sqwz', b: 'vghn', c: 'xdfv', d: 'serfcx', e: 'wsdr', f: 'drtgvc', g: 'ftyhbv',
  h: 'gyujnb', i: 'ujko', j: 'huikmn', k: 'jiolm', l: 'kop', m: 'njk', n: 'bhjm',
  o: 'iklp', p: 'ol', q: 'wa', r: 'edft', s: 'awedxz', t: 'rfgy', u: 'yhji',
  v: 'cfgb', w: 'qase', x: 'zsdc', y: 'tghu', z: 'asx',
};

function injectRealisticTypingNoise(cleanSent, roll, rng) {
  const { segments } = segmentText(cleanSent, null);
  const candidateSegs = [];
  for (let i = 0; i < segments.length; i++) {
    const s = segments[i];
    if (s.isWord && !s.protected && /^[a-z]{4,}$/.test(s.text)) candidateSegs.push(i);
  }
  if (candidateSegs.length === 0) return null;

  // Pick a random content word (prefer longer / less trivial words for broader coverage)
  const pickWordIdx = () => candidateSegs[Math.floor(rng() * candidateSegs.length)];

  if (roll < 0.22) {
    // Adjacent transposition (`atble`)
    const s = segments[pickWordIdx()];
    const w = s.text;
    const pos = 1 + Math.floor(rng() * Math.max(1, w.length - 2));
    if (pos + 1 < w.length && w[pos] !== w[pos + 1]) {
      const typo = w.slice(0, pos) + w[pos + 1] + w[pos] + w.slice(pos + 2);
      return cleanSent.slice(0, s.start) + typo + cleanSent.slice(s.end);
    }
  } else if (roll < 0.44) {
    // QWERTY neighbor substitution
    const s = segments[pickWordIdx()];
    const w = s.text;
    const pos = 1 + Math.floor(rng() * Math.max(1, w.length - 1));
    const neigh = QWERTY_NEIGHBORS[w[pos]];
    if (neigh) {
      const rep = neigh[Math.floor(rng() * neigh.length)];
      const typo = w.slice(0, pos) + rep + w.slice(pos + 1);
      return cleanSent.slice(0, s.start) + typo + cleanSent.slice(s.end);
    }
  } else if (roll < 0.60) {
    // Doubled or omitted letter
    const s = segments[pickWordIdx()];
    const w = s.text;
    if (rng() < 0.5 || w.length < 5) {
      const pos = 1 + Math.floor(rng() * Math.max(1, w.length - 1));
      const typo = w.slice(0, pos) + w[pos] + w.slice(pos);
      return cleanSent.slice(0, s.start) + typo + cleanSent.slice(s.end);
    } else {
      const pos = 1 + Math.floor(rng() * (w.length - 1));
      const typo = w.slice(0, pos) + w.slice(pos + 1);
      return cleanSent.slice(0, s.start) + typo + cleanSent.slice(s.end);
    }
  } else if (roll < 0.75) {
    // Missing space (`split` — glued adjacent words)
    const pairs = [];
    for (let i = 0; i + 1 < segments.length; i++) {
      const a = segments[i];
      const b = segments[i + 1];
      if (a.isWord && b.isWord && !a.protected && !b.protected && b.leadingWs === ' ' && /^[a-zA-Z]+$/.test(a.text) && /^[a-z]+$/.test(b.text) && a.text.length + b.text.length >= 5 && a.text.length + b.text.length <= 14) {
        pairs.push([a, b]);
      }
    }
    if (pairs.length > 0) {
      const [a, b] = pairs[Math.floor(rng() * pairs.length)];
      return cleanSent.slice(0, a.start) + a.text + b.text + cleanSent.slice(b.end);
    }
  } else if (roll < 0.85) {
    // Space inside middle of a word (`merge`: "information" -> "infor mation")
    const longIdxs = candidateSegs.filter((idx) => segments[idx].text.length >= 6);
    if (longIdxs.length > 0) {
      const s = segments[longIdxs[Math.floor(rng() * longIdxs.length)]];
      const cut = 2 + Math.floor(rng() * (s.text.length - 4));
      return cleanSent.slice(0, s.start) + `${s.text.slice(0, cut)} ${s.text.slice(cut)}` + cleanSent.slice(s.end);
    }
  } else if (roll < 0.95) {
    // Shifted space by 1 letter (`shift_space`: "the bars" -> "theb ars")
    const pairs = [];
    for (let i = 0; i + 1 < segments.length; i++) {
      const a = segments[i];
      const b = segments[i + 1];
      if (a.isWord && b.isWord && !a.protected && !b.protected && b.leadingWs === ' ' && /^[a-zA-Z]{2,}$/.test(a.text) && /^[a-z]{4,}$/.test(b.text)) {
        pairs.push([a, b]);
      }
    }
    if (pairs.length > 0) {
      const [a, b] = pairs[Math.floor(rng() * pairs.length)];
      return cleanSent.slice(0, a.start) + `${a.text}${b.text[0]} ${b.text.slice(1)}` + cleanSent.slice(b.end);
    }
  } else {
    // Stray bracket `[` or `]` key attached to a word (`[table` or `table]`)
    if (!/[[\]\\]/.test(cleanSent)) {
      const s = segments[pickWordIdx()];
      const noisy = rng() < 0.6 ? `[${s.text}` : `${s.text}]`;
      return cleanSent.slice(0, s.start) + noisy + cleanSent.slice(s.end);
    }
  }

  // Fallback transposition
  const s = segments[pickWordIdx()];
  const w = s.text;
  if (w.length >= 4 && w[1] !== w[2]) {
    return cleanSent.slice(0, s.start) + w[0] + w[2] + w[1] + w.slice(3) + cleanSent.slice(s.end);
  }
  return null;
}

function detokenizeWikiLine(line) {
  return line
    .replace(/\s+@-@\s+/g, '-')
    .replace(/\s+@,@\s+/g, ',')
    .replace(/\s+@\.@\s+/g, '.')
    .replace(/\s+([,.;:!?%])/g, '$1')
    .replace(/\s+n't\b/g, "n't")
    .replace(/\s+'(s|d|ll|re|ve|m)\b/gi, "'$1")
    .replace(/"\s+([^"]+?)\s+"/g, '"$1"')
    .replace(/\(\s+([^)]+?)\s+\)/g, '($1)')
    .replace(/\s+/g, ' ')
    .trim();
}

function extractCleanSentencesFromText(rawText, isWiki, vocab, forbiddenSet, outMap) {
  const blocks = isWiki ? rawText.split(/\r?\n/) : [rawText.replace(/\r?\n/g, ' ')];
  for (const blk of blocks) {
    const trimmed = blk.trim();
    if (!trimmed || (isWiki && (trimmed.startsWith('=') || trimmed.includes('<unk>')))) continue;
    const cleaned = isWiki ? detokenizeWikiLine(trimmed) : trimmed.replace(/\s+/g, ' ');
    for (const rawSent of cleaned.split(/(?<=[.?!])\s+/)) {
      const s = rawSent.trim();
      if (s.length < 28 || s.length > 140) continue;
      if (!/^[A-Z][A-Za-z0-9 ,.;:!?'"()-]+[.?!]$/.test(s)) continue;
      if (/[,;:][A-Za-z]/.test(s) || /["()]/.test(s)) continue;
      const lower = s.toLowerCase();
      if (forbiddenSet.has(lower) || outMap.has(lower)) continue;

      const words = s.split(' ');
      if (words.length < 6 || words.length > 22) continue;

      // Ensure all lowercase words exist in dictionary (guarantees clean target prose without archaic/OCR errors)
      let allClean = true;
      const lexWords = [];
      for (let i = 0; i < words.length; i++) {
        const core = words[i].replace(/^[^A-Za-z0-9'-]+|[^A-Za-z0-9'-]+$/g, '');
        if (!core || /^\d+$/.test(core)) continue;
        if (!/^[A-Za-z][A-Za-z'-]*$/.test(core)) {
          allClean = false;
          break;
        }
        if (/^[A-Z]/.test(core)) continue; // allow proper nouns as context
        const lc = core.toLowerCase();
        if (!vocab.isKnownOrExact(lc)) {
          allClean = false;
          break;
        }
        if (/^[a-z]{3,}$/.test(lc)) lexWords.push(lc);
      }
      if (allClean && lexWords.length >= 4) {
        outMap.set(lower, { sentence: s, lexWords: [...new Set(lexWords)] });
      }
    }
  }
}

async function main() {
  const rng = mulberry32(202611269);
  const vocab = buildWorldVocab();

  const [birkRaw, wikiTrainRaw, wikiValidRaw, bigRaw] = await Promise.all([
    fetchCachedText(BIRKBECK_URL, 'birkbeck-missp.dat'),
    fetchCachedText(WIKITEXT_TRAIN_URL, 'wikitext2-train.txt'),
    fetchCachedText(WIKITEXT_VALID_URL, 'wikitext2-valid.txt'),
    fetchCachedText(BIG_TXT_URL, 'gutenberg-big.txt'),
  ]);

  // Existing train/eval strings so we guarantee 0% target overlap
  const existingEvalMistakes = new Set();
  const forbiddenSentences = new Set();
  for (const dir of [TRAIN_DIR, EVAL_DIR]) {
    for (const f of readdirSync(dir).filter((x) => x.endsWith('.csv'))) {
      if (f === 'public-birkbeck-human.csv' || f === 'broad-english-sentences.csv' || f === 'broad-english-train.csv') continue;
      for (const r of loadSpellDatasetCsv(join(dir, f))) {
        forbiddenSentences.add(r.correct.trim().toLowerCase());
        forbiddenSentences.add(r.mistake.trim().toLowerCase());
        if (!r.mistake.includes(' ')) existingEvalMistakes.add(r.mistake.trim().toLowerCase());
      }
    }
  }

  // 1. Build `dataset/eval/public-birkbeck-human.csv` from full Birkbeck real human misspellings
  const birkPairs = [];
  const seenBirkMistake = new Set(existingEvalMistakes);
  let curTarg = null;
  let perTargCount = 0;
  for (const raw of birkRaw.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    if (line.startsWith('$')) {
      curTarg = line.slice(1).trim().toLowerCase().replace(/_/g, ' ');
      perTargCount = 0;
      continue;
    }
    if (!curTarg || perTargCount >= 2) continue;
    if (!/^[a-z]{4,}$/.test(curTarg) || !vocab.hasWord(curTarg)) continue;
    const m = line.toLowerCase();
    if (!/^[a-z]{4,}$/.test(m) || m === curTarg || seenBirkMistake.has(m) || vocab.hasWord(m)) continue;
    if (damerauLevenshtein(m, curTarg) > 2) continue;
    seenBirkMistake.add(m);
    perTargCount++;
    birkPairs.push({ mistake: m, correct: curTarg });
    if (birkPairs.length >= 4500) break;
  }
  const birkTargets = new Set(birkPairs.map((p) => p.correct));
  writeSpellDatasetCsv(join(EVAL_DIR, 'public-birkbeck-human.csv'), birkPairs);
  console.log(`Built eval/public-birkbeck-human.csv: ${birkPairs.length} human misspellings across ${birkTargets.size} distinct target words.`);

  // 2. Harvest clean English prose sentences & greedily maximize distinct vocabulary coverage (14,000 unique sentences)
  const candMap = new Map();
  extractCleanSentencesFromText(wikiTrainRaw, true, vocab, forbiddenSentences, candMap);
  extractCleanSentencesFromText(wikiValidRaw, true, vocab, forbiddenSentences, candMap);
  extractCleanSentencesFromText(bigRaw, false, vocab, forbiddenSentences, candMap);
  const allCandidates = [...candMap.values()];
  console.log(`Harvested ${allCandidates.length.toLocaleString('en-US')} unique clean English prose candidate sentences.`);

  const selected = [];
  const coveredWords = new Set();
  const usedIdx = new Set();

  // Pass A & B: prioritize sentences adding >= 2 new unseen English words, then >= 1 new word, then fill to 14,000
  for (const minNew of [2, 1, 0]) {
    for (let i = 0; i < allCandidates.length && selected.length < 14000; i++) {
      if (usedIdx.has(i)) continue;
      const item = allCandidates[i];
      let newCnt = 0;
      for (const w of item.lexWords) {
        if (!coveredWords.has(w)) newCnt++;
      }
      if (newCnt >= minNew) {
        usedIdx.add(i);
        selected.push(item.sentence);
        for (const w of item.lexWords) coveredWords.add(w);
      }
    }
  }

  // Deterministic shuffle before strict 2,000 train / 12,000 eval split
  for (let i = selected.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [selected[i], selected[j]] = [selected[j], selected[i]];
  }

  const broadTrainRows = [];
  const broadEvalRows = [];
  for (let i = 0; i < selected.length; i++) {
    const target = selected[i];
    const isTrain = i % 7 === 0 && broadTrainRows.length < 2000;
    const isClean = rng() < 0.10;
    const mistake = isClean ? target : (injectRealisticTypingNoise(target, rng(), rng) ?? target);
    const pair = { mistake, correct: target };
    if (isTrain) broadTrainRows.push(pair);
    else if (broadEvalRows.length < 12000) broadEvalRows.push(pair);
    else if (broadTrainRows.length < 2000) broadTrainRows.push(pair);
  }

  writeSpellDatasetCsv(join(TRAIN_DIR, 'broad-english-train.csv'), broadTrainRows);
  writeSpellDatasetCsv(join(EVAL_DIR, 'broad-english-sentences.csv'), broadEvalRows);

  // Verify exact lexical diversity & 0% target overlap
  const countStats = (dir) => {
    let rows = 0;
    const targets = new Set();
    const words = new Set();
    for (const f of readdirSync(dir).filter((x) => x.endsWith('.csv')).sort()) {
      for (const r of loadSpellDatasetCsv(join(dir, f))) {
        rows++;
        targets.add(r.correct.trim().toLowerCase());
        for (const w of r.correct.toLowerCase().match(/[a-z]{3,}/g) ?? []) words.add(w);
      }
    }
    return { rows, targets, words };
  };

  const tr = countStats(TRAIN_DIR);
  const ev = countStats(EVAL_DIR);
  let overlap = 0;
  for (const t of ev.targets) if (tr.targets.has(t)) overlap++;

  console.log(`TRAIN total: ${tr.rows.toLocaleString('en-US')} rows | ${tr.targets.size.toLocaleString('en-US')} distinct sentences | ${tr.words.size.toLocaleString('en-US')} distinct words (3+ chars)`);
  console.log(`EVAL  total: ${ev.rows.toLocaleString('en-US')} rows | ${ev.targets.size.toLocaleString('en-US')} distinct sentences | ${ev.words.size.toLocaleString('en-US')} distinct words (3+ chars)`);
  console.log(`Exact target-sentence overlap train vs eval: ${overlap}`);
  if (overlap !== 0) throw new Error(`Expected 0 target overlap, got ${overlap}`);
}

main();
