#!/usr/bin/env node
// Fetch & build large-scale, realistic human typing datasets into `dataset/` (26,000+ examples):
//   1. `dataset/mobile-typing37k.csv` (~12,500 real human smartphone touchscreen sentences of varied
//      lengths 3–24 words from Aalto University's Typing37k dataset, Palin et al. ACM CHI 2019).
//   2. `dataset/desktop-keystrokes136m.csv` (~12,500 real human physical desktop/laptop keyboard
//      sentences of varied lengths from Aalto University's 136M Keystrokes dataset, Dhakal et al. ACM CHI 2018).
//   3. `dataset/public-wikipedia-aspell.csv` (300 official Wikipedia Common Misspellings + GNU Aspell pairs).
//   4. `dataset/public-github-sentences.csv` (122 real-world GitHub commit & Holbrook contextual sentences).

import { existsSync, mkdirSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import { createInflateRaw, inflateRawSync } from 'node:zlib';
import { loadSpellDatasetCsv, writeSpellDatasetCsv } from '../src/csv.mjs';
import { damerauLevenshtein } from '../src/distance.mjs';
import { buildWorldVocab } from '../src/kb-vocab.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const DATASET_DIR = resolve(HERE, '..', 'dataset');
const RAW_DIR = resolve(HERE, '..', '.cache', 'raw-datasets');
mkdirSync(RAW_DIR, { recursive: true });
const hashStr = (s) => { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; };

const MOBILE_SQL_URL = 'https://userinterfaces.aalto.fi/typing37k/resources/sentences_content.sql';
const MOBILE_ZIP_URL = 'https://userinterfaces.aalto.fi/typing37k/data/csv_raw_and_processed.zip';
const MOBILE_SECTIONS_OFFSET = 772119222;

const DESKTOP_ZIP_URL = 'https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip';
const WIKIPEDIA_DAT_URL = 'https://www.dcs.bbk.ac.uk/~ROGER/wikipedia.dat';
const ASPELL_DAT_URL = 'https://www.dcs.bbk.ac.uk/~ROGER/aspell.dat';

const PRINTABLE_ASCII_RE = /^[\x20-\x7E]+$/;

/**
 * Filter real human `(typed, target)` pairs so we keep genuine human typing/spelling/spacebar
 * mistakes (plus clean control sentences) while discarding abandoned/half-typed sentences or
 * pure trailing-period / missing-initial-Shift differences that are punctuation/casing rather than spelling.
 */
function classifyHumanSentencePair(rawTyped, rawTarget, vocab) {
  const target = String(rawTarget ?? '').trim().replace(/\s+/g, ' ');
  const typed = String(rawTyped ?? '').trim().replace(/\s+/g, ' ');
  if (!target || !typed) return null;
  if (target.length < 14 || target.length > 140) return null;
  if (!PRINTABLE_ASCII_RE.test(target) || !PRINTABLE_ASCII_RE.test(typed)) return null;
  // Exclude malformed prompts with missing space after comma ("Bob,I'll")
  if (/,[A-Za-z]/.test(target)) return null;

  const tgtWords = target.split(' ');
  if (tgtWords.length < 3 || tgtWords.length > 24) return null;

  if (typed === target) {
    // Ensure clean sentence doesn't start with an unknown surname ("Weinke could...") that looks like an OOV typo at index 0
    const w0 = tgtWords[0].replace(/^[^A-Za-z0-9']+|[^A-Za-z0-9']+$/g, '');
    if (w0 && /^[A-Z][a-z]+$/.test(w0) && !vocab.isKnownOrExact(w0.toLowerCase()) && !(tgtWords[1] && /^[A-Z]/.test(tgtWords[1]))) {
      return null;
    }
    return { kind: 'clean', mistake: typed, correct: target };
  }

  // Must finish the sentence (not abandoned halfway) and preserve sentence-final punctuation
  if (Math.abs(typed.length - target.length) > 3) return null;
  const lastTgt = target[target.length - 1];
  const lastTyp = typed[typed.length - 1];
  if (/[.?!]/.test(lastTgt) && lastTyp !== lastTgt) return null;

  // Exclude pure case-only differences unless it's a physical Shift-hold rollover ("THeir")
  const hasShiftHold = /\b[A-Z]{2}[a-z]{2,}\b/.test(typed) && !/\b[A-Z]{2}[a-z]{2,}\b/.test(target);
  if (!hasShiftHold && typed.toLowerCase() === target.toLowerCase()) return null;

  // Exclude differences solely in punctuation characters (e.g. missing comma/colon) except contractions ("dont"->"don't")
  const alphaNumTyped = typed.toLowerCase().replace(/[^a-z0-9 ]+/g, '');
  const alphaNumTarget = target.toLowerCase().replace(/[^a-z0-9 ]+/g, '');
  const hasContractionOmission = /\b(?:dont|cant|wont|didnt|doesnt|isnt|arent|wasnt|werent|havent|hasnt|hadnt|wouldnt|couldnt|shouldnt|youre|theyre|weve|thats|whats)\b/i.test(typed);
  if (!hasShiftHold && !hasContractionOmission && alphaNumTyped === alphaNumTarget) return null;

  const typWords = typed.split(' ');
  if (Math.abs(typWords.length - tgtWords.length) > 2) return null;

  // Check that unchanged words in target are recognizable words/proper entities (avoids false edits on Enron domain slang)
  const w0Tgt = tgtWords[0].replace(/^[^A-Za-z0-9']+|[^A-Za-z0-9']+$/g, '');
  if (w0Tgt && /^[A-Z][a-z]+$/.test(w0Tgt) && !vocab.isKnownOrExact(w0Tgt.toLowerCase()) && !(tgtWords[1] && /^[A-Z]/.test(tgtWords[1]))) {
    return null;
  }

  // If word counts match, ensure unchanged words also match in case (avoids penalizing mobile users who didn't capitalize word 0)
  let normalizedTyped = typed;
  if (typWords.length === tgtWords.length) {
    let wordDiffs = 0;
    let realWordSubs = 0;
    const rebuilt = [];
    for (let i = 0; i < tgtWords.length; i++) {
      const wTyp = typWords[i];
      const wTgt = tgtWords[i];
      if (wTyp === wTgt) {
        const cleanW = wTgt.replace(/^[^A-Za-z0-9'-]+|[^A-Za-z0-9'-]+$/g, '');
        if (cleanW && /^[a-z]+$/.test(cleanW) && !vocab.isKnownOrExact(cleanW)) return null;
        rebuilt.push(wTyp);
        continue;
      }
      const isShiftRoll = /^[A-Z]{2}[a-z]{2,}/.test(wTyp) && !/^[A-Z]{2}[a-z]{2,}/.test(wTgt);
      if (!isShiftRoll && wTyp.toLowerCase() === wTgt.toLowerCase()) {
        rebuilt.push(wTgt);
        continue;
      }
      wordDiffs++;
      if (wordDiffs > 2) return null;
      const isContractionFix = /\b(?:dont|cant|wont|didnt|doesnt|isnt|arent|wasnt|werent|havent|hasnt|hadnt|wouldnt|couldnt|shouldnt|youre|theyre|weve|thats|whats)\b/i.test(wTyp) && wTgt.includes("'");
      const pTyp = wTyp.replace(/[A-Za-z0-9']/g, '');
      const pTgt = wTgt.replace(/[A-Za-z0-9']/g, '');
      if (!isContractionFix && pTyp !== pTgt) return null;

      const coreTyp = wTyp.replace(/^[^A-Za-z0-9']+|[^A-Za-z0-9']+$/g, '');
      const coreTgt = wTgt.replace(/^[^A-Za-z0-9']+|[^A-Za-z0-9']+$/g, '');
      const dist = damerauLevenshtein(coreTyp.toLowerCase(), coreTgt.toLowerCase());
      if (dist > 2) return null;
      if (!vocab.hasWord(coreTgt.toLowerCase()) && !coreTgt.includes("'")) return null;
      if (i > 0 && /^[A-Z]/.test(coreTgt) && !isShiftRoll) return null;

      // Filter out arbitrary mobile swipe/autocorrect whole-word replacements ("the"->"to", "fee"->"free")
      // while keeping OOV finger typos, Shift-hold rollovers, contractions, and adjacent transposition real-word slips!
      if (!isShiftRoll && !isContractionFix && vocab.hasWord(coreTyp.toLowerCase())) {
        realWordSubs++;
        if (dist > 1) return null;
      }
      rebuilt.push(wTyp);
    }
    if (wordDiffs === 0) return null;
    if (realWordSubs > 0 && (hashStr(target) % 100) >= 12) return null; // keep realistic ~10% real-word slip rate, ~90% finger/key typos
    normalizedTyped = rebuilt.join(' ');
  } else {
    // Spacebar error (missing space `split`, extra space `merge`, or shifted space `shift_space`)
    const noSpaceTyp = normalizedTyped.replace(/\s+/g, '').toLowerCase();
    const noSpaceTgt = target.replace(/\s+/g, '').toLowerCase();
    if (damerauLevenshtein(noSpaceTyp, noSpaceTgt) > 1) return null;
    // Ensure initial capitalization matches if user only missed initial Shift
    if (/^[a-z]/.test(normalizedTyped) && /^[A-Z][a-z]/.test(target) && normalizedTyped[0].toUpperCase() === target[0]) {
      normalizedTyped = target[0] + normalizedTyped.slice(1);
    }
  }

  if (normalizedTyped === target) return null;
  return { kind: 'typo', mistake: normalizedTyped, correct: target };
}

async function fetchMobileTyping37k(vocab, targetCount = 12500) {
  console.log('1/3 Streaming real smartphone touchscreen data from Aalto Typing37k (ACM CHI 2019)...');
  const sql = await fetch(MOBILE_SQL_URL).then((r) => r.text());
  const sentMap = new Map();
  const re = /\((\d+),'((?:[^'\\]|\\.)*)','([^']*)'\)/g;
  let m;
  while ((m = re.exec(sql)) !== null) {
    sentMap.set(Number(m[1]), m[2].replace(/\\'/g, "'").replace(/\\\\/g, '\\').trim());
  }

  const hdr = Buffer.from(
    await fetch(MOBILE_ZIP_URL, {
      headers: { Range: `bytes=${MOBILE_SECTIONS_OFFSET}-${MOBILE_SECTIONS_OFFSET + 255}` },
    }).then((r) => r.arrayBuffer()),
  );
  const nameLen = hdr.readUInt16LE(26);
  const extraLen = hdr.readUInt16LE(28);
  const dataStart = MOBILE_SECTIONS_OFFSET + 30 + nameLen + extraLen;

  const ac = new AbortController();
  const res = await fetch(MOBILE_ZIP_URL, {
    headers: { Range: `bytes=${dataStart}-${dataStart + 44_000_000}` },
    signal: ac.signal,
  });

  const inflate = createInflateRaw();
  inflate.on('error', () => {});
  const netStream = Readable.fromWeb(res.body);
  netStream.on('error', () => {});
  const rl = createInterface({ input: netStream.pipe(inflate), crlfDelay: Infinity });

  const pairs = [];
  const seen = new Set();
  let cleanKept = 0;
  const maxClean = 800;

  try {
    for await (const line of rl) {
      const c1 = line.indexOf(',');
      if (c1 < 0) continue;
      const c2 = line.indexOf(',', c1 + 1);
      if (c2 < 0) continue;
      const c3 = line.indexOf(',', c2 + 1);
      if (c3 < 0 || line[c3 + 1] !== '"') continue;

      const sentId = Number(line.slice(c1 + 1, c2));
      const target = sentMap.get(sentId);
      if (!target) continue;

      let endQ = c3 + 2;
      while (endQ < line.length) {
        if (line[endQ] === '"' && line[endQ + 1] === ',') break;
        if (line[endQ] === '\\' || (line[endQ] === '"' && line[endQ + 1] === '"')) endQ += 2;
        else endQ++;
      }
      if (endQ >= line.length) continue;

      const typed = line.slice(c3 + 2, endQ).replace(/""/g, '"').replace(/\\"/g, '"');
      // Exclude swipe-keyboard whole-word substitutions (N_SWYP > 0 or N_AUTO > 0 in trailing columns)
      const tailCols = line.slice(endQ + 2).split(',');
      const nSwyp = Number(tailCols[16] ?? 0);
      const nAuto = Number(tailCols[18] ?? 0);
      if (nSwyp > 0 || nAuto > 0) continue;

      const item = classifyHumanSentencePair(typed, target, vocab);
      if (!item) continue;

      const key = `${item.mistake.toLowerCase()}\0${item.correct.toLowerCase()}`;
      if (seen.has(key)) continue;

      if (item.kind === 'clean') {
        if (cleanKept >= maxClean) continue;
        cleanKept++;
      }
      seen.add(key);
      pairs.push({ mistake: item.mistake, correct: item.correct });

      if (pairs.length >= targetCount) {
        ac.abort();
        break;
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError' && pairs.length < 5000) throw err;
  }

  const outPath = join(RAW_DIR, 'mobile-typing37k.csv');
  writeSpellDatasetCsv(outPath, pairs);
  console.log(`   -> Saved ${pairs.length} real mobile touchscreen sentences (${cleanKept} clean, ${pairs.length - cleanKept} with human thumb/finger typos) to ${outPath}`);
  return pairs;
}

async function fetchDesktopKeystrokes136m(vocab, mobileSeen, targetCount = 12500) {
  console.log('2/3 Streaming real physical desktop keyboard data from Aalto 136M Keystrokes (ACM CHI 2018)...');
  const pairs = [];
  const seen = new Set(mobileSeen);
  let cleanKept = 0;
  const maxClean = 800;

  // Fetch contiguous chunks across different participant ranges in Keystrokes.zip (1.57 GB total)
  const chunkOffsets = [
    50_000_000,
    220_000_000,
    400_000_000,
    580_000_000,
    760_000_000,
    940_000_000,
    1_120_000_000,
    1_300_000_000,
    1_450_000_000,
  ];
  const chunkSize = 18_000_000;

  for (const startOff of chunkOffsets) {
    if (pairs.length >= targetCount) break;
    const buf = Buffer.from(
      await fetch(DESKTOP_ZIP_URL, {
        headers: { Range: `bytes=${startOff}-${startOff + chunkSize - 1}` },
      }).then((r) => r.arrayBuffer()),
    );

    let pos = 0;
    while (pos + 30 < buf.length && pairs.length < targetCount) {
      const idx = buf.indexOf(Buffer.from([0x50, 0x4b, 0x03, 0x04]), pos);
      if (idx < 0 || idx + 30 > buf.length) break;
      const method = buf.readUInt16LE(idx + 8);
      const compSize = buf.readUInt32LE(idx + 18);
      const nameLen = buf.readUInt16LE(idx + 26);
      const extraLen = buf.readUInt16LE(idx + 28);
      const dataStart = idx + 30 + nameLen + extraLen;
      if (compSize === 0 || dataStart + compSize > buf.length) {
        pos = idx + 4;
        continue;
      }
      const name = buf.subarray(idx + 30, idx + 30 + nameLen).toString('utf8');
      if (method === 8 && name.endsWith('_keystrokes.txt')) {
        try {
          const txt = inflateRawSync(buf.subarray(dataStart, dataStart + compSize)).toString('utf8');
          let lastSec = '';
          const lines = txt.split(/\r?\n/);
          for (let l = 1; l < lines.length && pairs.length < targetCount; l++) {
            const ln = lines[l];
            const t1 = ln.indexOf('\t');
            if (t1 < 0) continue;
            const t2 = ln.indexOf('\t', t1 + 1);
            if (t2 < 0) continue;
            const sec = ln.slice(t1 + 1, t2);
            if (sec === lastSec) continue;
            lastSec = sec;
            const t3 = ln.indexOf('\t', t2 + 1);
            if (t3 < 0) continue;
            const t4 = ln.indexOf('\t', t3 + 1);
            if (t4 < 0) continue;

            const target = ln.slice(t2 + 1, t3);
            const typed = ln.slice(t3 + 1, t4);
            const item = classifyHumanSentencePair(typed, target, vocab);
            if (!item) continue;

            const key = `${item.mistake.toLowerCase()}\0${item.correct.toLowerCase()}`;
            if (seen.has(key)) continue;
            if (item.kind === 'clean') {
              if (cleanKept >= maxClean) continue;
              cleanKept++;
            }
            seen.add(key);
            pairs.push({ mistake: item.mistake, correct: item.correct });
          }
        } catch {
          // ignore corrupt zip boundary entry
        }
      }
      pos = dataStart + compSize;
    }
  }

  const outPath = join(RAW_DIR, 'desktop-keystrokes136m.csv');
  writeSpellDatasetCsv(outPath, pairs);
  console.log(`   -> Saved ${pairs.length} real desktop keyboard sentences (${cleanKept} clean, ${pairs.length - cleanKept} with physical keyboard rollover/slip typos) to ${outPath}`);
  return pairs;
}

function parseMittonDat(text) {
  const entries = [];
  let currentTarget = null;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    if (line.startsWith('$')) {
      currentTarget = line.slice(1).trim().replace(/_/g, ' ');
    } else if (currentTarget) {
      entries.push({ mistake: line.replace(/_/g, ' '), correct: currentTarget });
    }
  }
  return entries;
}

async function fetchWikipediaAspell(vocab) {
  console.log('3/3 Fetching Wikipedia Common Misspellings + GNU Aspell benchmark...');
  const [wikiTxt, aspellTxt] = await Promise.all([
    fetch(WIKIPEDIA_DAT_URL).then((r) => r.text()),
    fetch(ASPELL_DAT_URL).then((r) => r.text()),
  ]);

  const existingMistakes = new Set();
  for (const fn of ['public-norvig1.csv', 'public-norvig2.csv']) {
    const p = join(DATASET_DIR, fn);
    if (existsSync(p)) {
      for (const row of loadSpellDatasetCsv(p)) existingMistakes.add(row.mistake.toLowerCase());
    }
  }

  const pairs = [];
  const seenMistake = new Set();
  const perTarget = new Map();
  for (const { mistake, correct } of [...parseMittonDat(wikiTxt), ...parseMittonDat(aspellTxt)]) {
    if (!/^[a-z]{4,}$/.test(correct) || !vocab.hasWord(correct)) continue;
    const m = mistake.toLowerCase();
    if (!/^[a-z]+(?: [a-z]+)?$/.test(m) || m === correct || m.length < 4) continue;
    if (existingMistakes.has(m) || seenMistake.has(m)) continue;
    if (!m.includes(' ') && vocab.hasWord(m)) continue;
    if (m.includes(' ') && m.split(' ').every((p) => vocab.hasWord(p))) continue;

    const used = perTarget.get(correct) ?? 0;
    if (used >= 1) continue;
    seenMistake.add(m);
    perTarget.set(correct, used + 1);
    pairs.push({ mistake: m, correct });
    if (pairs.length >= 300) break;
  }

  const wikiPath = join(RAW_DIR, 'public-wikipedia-aspell.csv');
  writeSpellDatasetCsv(wikiPath, pairs);
  console.log(`   -> Saved ${pairs.length} Wikipedia + Aspell pairs to ${wikiPath}`);
}

async function main() {
  for (const old of ['public-holbrook-sentences.csv']) {
    const p = join(DATASET_DIR, old);
    if (existsSync(p)) rmSync(p);
  }
  const vocab = buildWorldVocab();
  const mobPairs = await fetchMobileTyping37k(vocab, 12500);
  const mobKeys = mobPairs.map((p) => `${p.mistake.toLowerCase()}\0${p.correct.toLowerCase()}`);
  await fetchDesktopKeystrokes136m(vocab, mobKeys, 12500);
  await fetchWikipediaAspell(vocab);
  await import('./build-split-datasets.mjs');
  await import('./fetch-broad-corpora.mjs');
}

main();
