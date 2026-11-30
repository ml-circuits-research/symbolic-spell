// Zero-dependency SymSpell delete-neighborhood vocabulary, word frequencies,
// phonetic skeleton index, and bigram/trigram context store.

import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { analyzeEdit, damerauLevenshtein, phoneticSkeleton, isProductiveMorphology } from './distance.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
export const ROOT_DIR = resolve(HERE, '..');
export const DEFAULT_DICT_PATH = join(ROOT_DIR, '.cache', 'spell', 'english.txt');
export const DEFAULT_FREQ_PATH = join(ROOT_DIR, '.cache', 'spell', 'frequency-en.txt');
export const DEFAULT_BIGRAMS_PATH = join(ROOT_DIR, '.cache', 'spell', 'bigrams-en.txt');
export const DEFAULT_CONTEXT_PATH = join(ROOT_DIR, '.cache', 'spell', 'context.json');

const PURE_WORD_RE = /^(?=.*[a-z])[a-z0-9]+(?:['-][a-z0-9]+)*$/;

// Closed set of genuine 1- and 2-letter English words (prevents SCOWL/OpenSubtitles 2-letter
// abbreviations/foreign noise like "te", "ch", "pr", "ob" from blocking merges & splits!).
export const VALID_SHORT_ENGLISH_WORDS = new Set([
  'a', 'i',
  'am', 'an', 'as', 'at', 'be', 'by', 'do', 'go', 'he', 'hi', 'if', 'in', 'is', 'it',
  'me', 'my', 'no', 'of', 'oh', 'ok', 'on', 'or', 'so', 'to', 'up', 'us', 'we',
  'px', 'pt', 'cm', 'mm', 'em', 'id',
]);

// Attested casual / UI / font / style tokens frequently typed intentionally in chat interfaces.
export const ATTESTED_INFORMAL_WORDS = new Set([
  'thx', 'nvm', 'pls', 'plz', 'ty', 'tbh', 'fyi', 'imo', 'imho', 'ok', 'okay', 'yep', 'nope', 'yup', 'yall',
  'mr', 'mrs', 'ms', 'dr', 'st', 'jr', 'sr', 'prof', 'inc', 'co', 'corp', 'ltd', 'vs', 'etc',
  'deco', 'para', 'calibri', 'arial', 'helvetica', 'verdana', 'tahoma', 'georgia', 'roboto', 'monospace', 'serif', 'sans',
  'svg', 'png', 'jpg', 'jpeg', 'pdf', 'csv', 'json', 'xml', 'html', 'css', 'api', 'url', 'id', 'ids',
  'xaxis', 'yaxis', 'textbox', 'textboxes', 'treemap', 'heatmap', 'sparkline', 'flowchart', 'wireframe', 'roundtrip',
]);

export function normWord(raw) {
  return String(raw ?? '').trim().toLowerCase().replace(/\u2019/g, "'");
}

function isAllowedWordToken(s) {
  if (!PURE_WORD_RE.test(s)) return false;
  if (/^[a-z]{1,2}$/.test(s) && !VALID_SHORT_ENGLISH_WORDS.has(s)) return false;
  return true;
}

function addEntryWords(entry, wordSet, phraseSet) {
  if (typeof entry === 'string' && /^[a-z]+$/.test(entry)) {
    if (entry.length > 2 || VALID_SHORT_ENGLISH_WORDS.has(entry)) wordSet.add(entry);
    return;
  }
  const s = normWord(entry);
  if (!s) return;
  if (!s.includes(' ') && !s.includes('_')) {
    if (isAllowedWordToken(s)) wordSet.add(s);
    return;
  }
  const normalizedSpaces = s.replace(/_/g, ' ').replace(/\s+/g, ' ').trim();
  if (normalizedSpaces.includes(' ')) {
    phraseSet.add(normalizedSpaces);
    for (const part of normalizedSpaces.split(' ')) {
      if (isAllowedWordToken(part)) wordSet.add(part);
    }
  } else if (isAllowedWordToken(normalizedSpaces)) {
    wordSet.add(normalizedSpaces);
  }
}

function generateDeletes1(word, out) {
  const len = word.length;
  for (let i = 0; i < len; i++) {
    out.push(word.slice(0, i) + word.slice(i + 1));
  }
}

function generateDeletes2(word, out) {
  const len = word.length;
  for (let i = 0; i < len; i++) {
    const d1 = word.slice(0, i) + word.slice(i + 1);
    out.push(d1);
    const l1 = d1.length;
    if (l1 >= 2) {
      for (let j = i; j < l1; j++) {
        out.push(d1.slice(0, j) + d1.slice(j + 1));
      }
    }
  }
}

const KIND_PRIORITY = {
  exact: 0,
  transpose: 1,
  doubled: 2,
  undoubled: 2,
  ins: 3,
  del: 4,
  sub: 5,
  dist2: 6,
  far: 7,
};

let cachedEnglishResources = null;

export function loadEnglishResources({
  dictPath = DEFAULT_DICT_PATH,
  freqPath = DEFAULT_FREQ_PATH,
  bigramsPath = DEFAULT_BIGRAMS_PATH,
  contextPath = DEFAULT_CONTEXT_PATH,
} = {}) {
  const useDefault =
    dictPath === DEFAULT_DICT_PATH &&
    freqPath === DEFAULT_FREQ_PATH &&
    bigramsPath === DEFAULT_BIGRAMS_PATH &&
    contextPath === DEFAULT_CONTEXT_PATH;
  if (useDefault && cachedEnglishResources) return cachedEnglishResources;

  const dictWords = new Set();
  const lowercaseWords = new Set();
  const titleOnlyWords = new Set();
  if (existsSync(dictPath)) {
    for (const raw of readFileSync(dictPath, 'utf8').split(/\r?\n/)) {
      const trimmed = raw.trim();
      if (!trimmed) continue;
      const lw = normWord(trimmed);
      if (/^[a-z]{1,2}$/.test(lw) && !VALID_SHORT_ENGLISH_WORDS.has(lw)) continue;
      dictWords.add(lw);
      if (trimmed === lw) lowercaseWords.add(lw);
      else titleOnlyWords.add(lw);
    }
  }

  const frequencies = new Map();
  let totalFreq = 0;
  if (existsSync(freqPath)) {
    for (const line of readFileSync(freqPath, 'utf8').split(/\r?\n/)) {
      if (!line) continue;
      const sp = line.indexOf(' ');
      if (sp <= 0) continue;
      const w = line.slice(0, sp).trim().toLowerCase();
      const c = Number(line.slice(sp + 1).trim());
      if (w && Number.isFinite(c) && c > 0) {
        frequencies.set(w, c);
        totalFreq += c;
      }
    }
  }

  const generalBigrams = new Map();
  if (bigramsPath && existsSync(bigramsPath)) {
    for (const line of readFileSync(bigramsPath, 'utf8').split(/\r?\n/)) {
      if (!line) continue;
      const tab = line.indexOf('\t');
      if (tab <= 0) continue;
      const pair = line.slice(0, tab);
      // Fast ASCII lowercase check before regex/number parse
      const c0 = pair.charCodeAt(0);
      if (c0 < 97 || c0 > 122) continue;
      if (!/^[a-z]+ [a-z]+$/.test(pair)) continue;
      const cnt = Number(line.slice(tab + 1));
      if (cnt > 0) {
        // Compress Google Web 1T counts (~10^5..10^9) onto the same 2..350 scale as corpus context counts
        const scaled = Math.max(2, Math.round(Math.pow(cnt / 50000, 0.52) * 3.5));
        generalBigrams.set(pair, scaled);
      }
    }
  }

  let context = null;
  if (contextPath && existsSync(contextPath)) {
    try {
      context = JSON.parse(readFileSync(contextPath, 'utf8'));
    } catch {
      context = null;
    }
  }

  const res = { dictWords, lowercaseWords, titleOnlyWords, frequencies, totalFreq, generalBigrams, context };
  if (useDefault) cachedEnglishResources = res;
  return res;
}

/**
 * Build a fast, zero-dependency SymSpell delete-neighborhood index (max edit distance 2)
 * + phonetic skeleton index + frequency & domain priors + bigram/phrase bonus set.
 */
export function buildSpellVocab({
  words = [],
  domainWords = [],
  properDomainWords = [],
  highFreqWords = [],
  phrases = [],
  exactOnlyWords = [],
  knownMisspellings = new Map(),
  frequencies = new Map(),
  generalBigrams = new Map(),
  context = null,
  includeInformal = true,
} = {}) {
  const t0 = performance.now();
  const wordSet = new Set();
  const domainSet = new Set();
  const properDomainSet = new Set();
  const highFreqSet = new Set();
  const phraseSet = new Set();
  const bigramSet = new Set();
  const exactOnlySet = new Set();
  const misspellingMap = new Map();

  for (const w of words) addEntryWords(w, wordSet, phraseSet);

  for (const dw of domainWords) {
    const s = normWord(dw);
    if (!s) continue;
    if (s.includes(' ') || s.includes('_')) {
      addEntryWords(s, wordSet, phraseSet);
      for (const p of s.replace(/_/g, ' ').split(/\s+/)) {
        if (isAllowedWordToken(p)) domainSet.add(p);
      }
    } else if (isAllowedWordToken(s)) {
      wordSet.add(s);
      domainSet.add(s);
    }
  }

  for (const pw of properDomainWords) {
    const s = normWord(pw);
    if (s && isAllowedWordToken(s)) properDomainSet.add(s);
  }

  for (const hw of highFreqWords) {
    const s = normWord(hw);
    if (!s) continue;
    if (s.includes(' ')) {
      addEntryWords(s, wordSet, phraseSet);
    } else if (isAllowedWordToken(s)) {
      highFreqSet.add(s);
      wordSet.add(s);
    }
  }

  // Promote top frequency words into highFreqSet automatically if frequencies supplied
  for (const [w, cnt] of frequencies) {
    if (cnt >= 25000 && isAllowedWordToken(w)) {
      highFreqSet.add(w);
    }
  }

  for (const p of phrases) {
    const s = normWord(p).replace(/_/g, ' ').replace(/\s+/g, ' ').trim();
    if (!s) continue;
    if (s.includes(' ')) {
      phraseSet.add(s);
      for (const part of s.split(' ')) {
        if (isAllowedWordToken(part)) wordSet.add(part);
      }
    } else if (isAllowedWordToken(s)) {
      wordSet.add(s);
    }
  }

  for (const ex of exactOnlyWords) {
    const s = normWord(ex);
    if (!s || !isAllowedWordToken(s) || wordSet.has(s)) continue;
    // Do not shield 3-4 letter lowercase strings that split into two standard short English words ("ina" -> "in a")
    if (s.length <= 4 && !ATTESTED_INFORMAL_WORDS.has(s)) {
      let glued = false;
      for (let k = 1; k < s.length; k++) {
        if (VALID_SHORT_ENGLISH_WORDS.has(s.slice(0, k)) && VALID_SHORT_ENGLISH_WORDS.has(s.slice(k))) {
          glued = true;
          break;
        }
      }
      if (glued) continue;
    }
    exactOnlySet.add(s);
  }

  if (includeInformal) {
    for (const inf of ATTESTED_INFORMAL_WORDS) {
      if (!wordSet.has(inf)) exactOnlySet.add(inf);
    }
  }

  function isDominatedByDictWord(s) {
    if (/([a-z])\1\1/.test(s)) return true;
    for (let i = 0; i <= s.length; i++) {
      if (i < s.length) {
        const del1 = s.slice(0, i) + s.slice(i + 1);
        if (wordSet.has(del1) && ((frequencies.get(del1) ?? 0) >= 800 || domainSet.has(del1))) return true;
      }
      if (i + 1 < s.length && s[i] !== s[i + 1]) {
        const tr = s.slice(0, i) + s[i + 1] + s[i] + s.slice(i + 2);
        if (wordSet.has(tr)) return true;
      }
      for (let cc = 97; cc <= 122; cc++) {
        const ch = String.fromCharCode(cc);
        const ins1 = s.slice(0, i) + ch + s.slice(i);
        if (wordSet.has(ins1) && ((frequencies.get(ins1) ?? 0) >= 800 || domainSet.has(ins1))) return true;
        if (i < s.length && ch !== s[i]) {
          const sub1 = s.slice(0, i) + ch + s.slice(i + 1);
          if (wordSet.has(sub1) && (frequencies.get(sub1) ?? 0) >= 2500) return true;
        }
      }
    }
    return false;
  }

  if (context?.protectedWords) {
    for (const pw of context.protectedWords) {
      const s = normWord(pw);
      if (!s || wordSet.has(s)) continue;
      if (!isDominatedByDictWord(s)) exactOnlySet.add(s);
    }
  }

  // Also shield attested colloquial words from OpenSubtitles frequencies (e.g. "gaffer")
  // absent from SCOWL when they are NOT 1-edit typos of common dictionary words.
  for (const [w, cnt] of frequencies) {
    if (cnt >= 350 && w.length >= 5 && /^[a-z]+$/.test(w) && !wordSet.has(w) && !exactOnlySet.has(w) && !misspellingMap.has(w)) {
      if (!isDominatedByDictWord(w)) exactOnlySet.add(w);
    }
  }

  if (knownMisspellings) {
    const iter = knownMisspellings instanceof Map ? knownMisspellings.entries() : Object.entries(knownMisspellings);
    for (const [wrong, right] of iter) {
      const w = normWord(wrong);
      const r = normWord(right);
      if (w && r && w !== r) {
        misspellingMap.set(w, r);
        if (!r.includes(' ')) wordSet.add(r);
      }
    }
  }

  for (const ph of phraseSet) {
    const parts = ph.split(' ');
    for (let i = 0; i + 1 < parts.length; i++) {
      if (parts[i] && parts[i + 1]) {
        bigramSet.add(`${parts[i]}\0${parts[i + 1]}`);
      }
    }
  }

  const PREFIX_LEN = 7;
  const deletes = new Map();
  const skeletons = new Map();

  function addDelete(del, w) {
    if (!del) return;
    let arr = deletes.get(del);
    if (!arr) {
      deletes.set(del, [w]);
    } else if (arr[arr.length - 1] !== w) {
      arr.push(w);
    }
  }

  for (const w of wordSet) {
    const len = w.length;
    if (len < 2) continue;

    // Phonetic skeleton index for fast perceptual lookup (dist <= 3 when skeleton matches)
    if (len >= 4 && /^[a-z]+$/.test(w) && (domainSet.has(w) || (frequencies.get(w) ?? 0) >= 50)) {
      const sk = phoneticSkeleton(w);
      if (sk.length >= 2) {
        let sArr = skeletons.get(sk);
        if (!sArr) skeletons.set(sk, [w]);
        else if (sArr.length < 24) sArr.push(w);
      }
    }

    const keySource = len > PREFIX_LEN ? w.slice(0, PREFIX_LEN) : w;
    if (len > PREFIX_LEN) addDelete(keySource, w);
    const kLen = keySource.length;
    if (kLen >= 4) {
      for (let i = 0; i < kLen; i++) {
        const d1 = keySource.slice(0, i) + keySource.slice(i + 1);
        addDelete(d1, w);
        const l1 = d1.length;
        if (l1 >= 2) {
          for (let j = i; j < l1; j++) {
            addDelete(d1.slice(0, j) + d1.slice(j + 1), w);
          }
        }
      }
    } else {
      for (let i = 0; i < kLen; i++) {
        addDelete(keySource.slice(0, i) + keySource.slice(i + 1), w);
      }
    }
  }

  const buildMs = performance.now() - t0;

  function hasWord(w) {
    const q = normWord(w);
    return wordSet.has(q);
  }

  function isKnownOrExact(w) {
    const q = normWord(w);
    if (wordSet.has(q) || exactOnlySet.has(q)) return true;
    return isProductiveMorphology(q, (stem) => wordSet.has(stem));
  }

  function isDomainWord(w) {
    return domainSet.has(normWord(w));
  }

  function isProperDomainWord(w) {
    return properDomainSet.has(normWord(w));
  }

  function isHighFreq(w) {
    return highFreqSet.has(normWord(w));
  }

  function getFrequency(w) {
    return frequencies.get(normWord(w)) ?? 0;
  }

  function hasBigram(w1, w2) {
    const a = normWord(w1);
    const b = normWord(w2);
    const key = `${a} ${b}`;
    if (bigramSet.has(`${a}\0${b}`)) return true;
    if ((generalBigrams.get(key) ?? 0) >= 3) return true;
    if (context?.allPairs && (context.allPairs[key] ?? 0) >= 3) return true;
    if (context?.pairs && (context.pairs[key] ?? 0) >= 3) return true;
    return false;
  }

  function getBigramCount(w1, w2) {
    const a = normWord(w1);
    const b = normWord(w2);
    const key = `${a} ${b}`;
    const c1 = context?.allPairs?.[key] ?? 0;
    const c2 = context?.pairs?.[key] ?? 0;
    const gBg = generalBigrams.get(key) ?? 0;
    const kbBonus = bigramSet.has(`${a}\0${b}`) ? 15 : 0;
    return Math.max(c1, c2, gBg) + kbBonus;
  }

  function getTrigramCount(w1, w2, w3) {
    if (!w1 || !w2 || !w3 || !context?.triples) return 0;
    return context.triples[`${normWord(w1)} ${normWord(w2)} ${normWord(w3)}`] ?? 0;
  }

  function lookup(rawQuery, { maxDist = 2, includePhonetic = true } = {}) {
    const q = normWord(rawQuery);
    if (!q) return [];

    const directFix = misspellingMap.get(q);
    const candSet = new Set();
    if (directFix && !directFix.includes(' ')) candSet.add(directFix);

    if (wordSet.has(q) && maxDist === 0) {
      return [{
        word: q,
        dist: 0,
        kind: 'exact',
        keyAdj: false,
        vowelSwap: false,
        sameFirst: true,
        sameSkeleton: true,
        isHighFreq: highFreqSet.has(q),
        isDomain: domainSet.has(q),
        freq: frequencies.get(q) ?? 0,
      }];
    }

    const cappedDist = Math.min(2, Math.max(1, maxDist));
    const qSource = q.length > PREFIX_LEN ? q.slice(0, PREFIX_LEN) : q;
    const directHits = deletes.get(qSource);
    if (directHits) {
      for (let i = 0; i < directHits.length; i++) candSet.add(directHits[i]);
    }
    if (qSource !== q && wordSet.has(qSource)) candSet.add(qSource);

    const qDeletes = [];
    if (cappedDist >= 2 && qSource.length >= 3) {
      generateDeletes2(qSource, qDeletes);
    } else if (qSource.length >= 2) {
      generateDeletes1(qSource, qDeletes);
    }

    for (let i = 0; i < qDeletes.length; i++) {
      const del = qDeletes[i];
      if (!del) continue;
      if (wordSet.has(del)) candSet.add(del);
      const hits = deletes.get(del);
      if (hits) {
        for (let j = 0; j < hits.length; j++) candSet.add(hits[j]);
      }
    }

    if (includePhonetic && q.length >= 5 && /^[a-z]+$/.test(q)) {
      const sk = phoneticSkeleton(q);
      const skHits = skeletons.get(sk);
      if (skHits) {
        for (let i = 0; i < skHits.length; i++) candSet.add(skHits[i]);
      }
    }

    const results = [];
    for (const cand of candSet) {
      if (cand === q) continue;
      const lenDiff = Math.abs(cand.length - q.length);
      const isDirectKnown = cand === directFix;
      if (!isDirectKnown && lenDiff > cappedDist) continue;
      const info = analyzeEdit(q, cand);
      const allowPhonetic2 = includePhonetic && info.sameSkeleton && info.dist <= 2 && q.length >= 5;
      if (isDirectKnown || info.dist <= cappedDist || allowPhonetic2) {
        results.push({
          word: cand,
          dist: isDirectKnown ? Math.min(1, info.dist) : info.dist,
          kind: isDirectKnown ? 'transpose' : info.kind,
          keyAdj: info.keyAdj,
          vowelSwap: info.vowelSwap,
          sameFirst: info.sameFirst,
          sameSkeleton: info.sameSkeleton,
          isHighFreq: highFreqSet.has(cand),
          isDomain: domainSet.has(cand),
          freq: frequencies.get(cand) ?? 0,
        });
      }
    }

    results.sort((a, b) => {
      if (a.dist !== b.dist) return a.dist - b.dist;
      const ka = KIND_PRIORITY[a.kind] ?? 9;
      const kb = KIND_PRIORITY[b.kind] ?? 9;
      if (ka !== kb) return ka - kb;
      if (a.isDomain !== b.isDomain && a.freq < 5000 && b.freq < 5000) return a.isDomain ? -1 : 1;
      if (a.isHighFreq !== b.isHighFreq) return a.isHighFreq ? -1 : 1;
      if (a.freq !== b.freq) return b.freq - a.freq;
      return a.word < b.word ? -1 : a.word > b.word ? 1 : 0;
    });

    return results;
  }

  return {
    wordSet,
    domainSet,
    properDomainSet,
    highFreqSet,
    exactOnlySet,
    phraseSet,
    bigramSet,
    misspellingMap,
    frequencies,
    context,
    deletes,
    skeletons,
    maxEditDistance: 2,
    stats: {
      wordCount: wordSet.size,
      domainCount: domainSet.size,
      highFreqCount: highFreqSet.size,
      phraseCount: phraseSet.size,
      deleteKeyCount: deletes.size,
      buildMs,
    },
    hasWord,
    isKnownOrExact,
    isDomainWord,
    isProperDomainWord,
    isHighFreq,
    getFrequency,
    hasBigram,
    getBigramCount,
    getTrigramCount,
    lookup,
  };
}
