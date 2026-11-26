// Strategy 3: Extracted & Upgraded SWI-Prolog Symbolic + Phrase Context Spellchecker.
// Extracted from prolog-formaliser/src/spell.mjs & prolog-formaliser/src/spelling-training.mjs,
// upgraded to maintain a persistent SWI-Prolog worker process and load @sop-knowledge-worlds.

import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { existsSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_CONTEXT_PATH, DEFAULT_DICT_PATH, DEFAULT_FREQ_PATH, loadEnglishResources } from '../vocab.mjs';
import { DEFAULT_KNOWLEDGE_DIR, loadSopWorldLexicon } from '../kb-vocab.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..', '..');
const PROLOG_PROGRAM = join(ROOT, 'prolog', 'spell.pl');

const TOKEN_PATTERN = /\b(?:https?:\/\/|www\.)[^\s<>]+|[\p{L}\p{N}._%+-]+@[\p{L}\p{N}.-]+\.[\p{L}]{2,}|[\p{L}\p{M}\p{N}_]+(?:['’\p{Pd}][\p{L}\p{M}\p{N}_]+)*/giu;
const CORRECTABLE_RE = /^[a-z]+$|^[A-Z][a-z]+$/;
const CONTEXT_WORD_RE = /^[a-z]+$|^[A-Z][a-z]*$/;

function resolveSwiplBinary(explicitSwipl) {
  if (explicitSwipl && existsSync(explicitSwipl)) return explicitSwipl;
  const siblingSwipl = resolve(ROOT, '..', 'prolog-formaliser', 'tools', 'swipl');
  if (existsSync(siblingSwipl)) return siblingSwipl;
  return 'swipl';
}

export function* spellingNeighbors(text) {
  const tokens = [...text.matchAll(TOKEN_PATTERN)];
  for (let index = 0; index + 1 < tokens.length; index++) {
    const first = tokens[index];
    const second = tokens[index + 1];
    const gap = text.slice(first.index + first[0].length, second.index);
    if (CONTEXT_WORD_RE.test(first[0]) && CONTEXT_WORD_RE.test(second[0]) && /^[ \t]+$/.test(gap)) {
      yield [first, second];
    }
  }
}

export function spellcheckTokens(text) {
  return [...text.matchAll(TOKEN_PATTERN)]
    .filter(([token]) => token.length >= 3 && token.length <= 64 && CORRECTABLE_RE.test(token));
}

function observedCount(counts, word) {
  return counts && Object.hasOwn(counts, word) ? counts[word] : 0;
}

function phraseEvidence(word, neighbors, context) {
  if (!neighbors || !context?.allPairs) return 0;
  const [left, right] = neighbors;
  const before = left ? context.allPairs[left + ' ' + word] ?? 0 : 0;
  const after = right ? context.allPairs[word + ' ' + right] ?? 0 : 0;
  const exact = left && right && context.triples ? context.triples[left + ' ' + word + ' ' + right] ?? 0 : 0;
  return left && right ? exact + Math.min(before, after) / 4 : before + after;
}

function contextualRank(matches, neighbors, context) {
  if (!neighbors || matches.length < 2 || !context) return matches;
  const { counts = {}, pairs = {}, total = 1 } = context;
  const count = (word) => (Object.hasOwn(counts, word) ? counts[word] : 0);
  function association(first, second) {
    const expected = (count(first) * count(second)) / Math.max(1, total);
    const observed = pairs[first + ' ' + second] ?? 0;
    return (observed + 5) / (expected + 5);
  }
  return matches
    .map((match) => {
      const { word, score } = match;
      const [left, right] = neighbors;
      const leftWeight = left ? association(left, word) : 1;
      const rightWeight = right ? association(word, right) : 1;
      const evidence = context.allPairs && context.triples ? phraseEvidence(word, neighbors, context) : 0;
      return { ...match, score: score * Math.sqrt(leftWeight * rightWeight) * (1 + evidence) ** 1.3 };
    })
    .sort((a, b) => b.score - a.score);
}

function realWordRank(matches, original, neighbors, context) {
  const evidence = phraseEvidence(original, neighbors, context);
  const prevalence = observedCount(context.wordCounts, original);
  const ranked = matches
    .map((match) => ({
      word: match.word,
      score: phraseEvidence(match.word, neighbors, context) * Math.sqrt(match.weight),
    }))
    .filter((match) => match.score > 0)
    .sort((a, b) => b.score - a.score);
  if (ranked[0]?.score >= 15 * (evidence + 1) * (1 + Math.sqrt(prevalence / 12))) return ranked;
  return [];
}

function supportedSplit(splits, original, neighbors, context, matches) {
  if (!splits?.length || !neighbors || original !== original.toLowerCase() || observedCount(context.wordCounts, original)) {
    return undefined;
  }
  const [before, after] = neighbors;
  const eligible = splits.filter(([left, right]) => {
    const pair = left + ' ' + right;
    const support =
      (before ? context.triples?.[before + ' ' + pair] ?? 0 : 0) +
      (after ? context.triples?.[pair + ' ' + after] ?? 0 : 0);
    return (
      (context.allPairs?.[pair] ?? 0) >= 3 &&
      support >= 2 &&
      matches.every(({ word }) => phraseEvidence(word, neighbors, context) < support)
    );
  });
  if (eligible.length === 1) return eligible[0].join(' ');
  return undefined;
}

function preservesUnknown(original, observed, matches, neighbors, context) {
  const lower = original.toLowerCase();
  const evidence = neighbors ? phraseEvidence(lower, neighbors, context) : 0;
  const alternative = neighbors ? phraseEvidence(matches[0].word, neighbors, context) : 0;
  const prevalence = observedCount(context.wordCounts, lower);
  const candidatePrevalence = observedCount(context.wordCounts, matches[0].word);
  if (observed < 50 && matches[0].weight > 1 && candidatePrevalence > 15 * prevalence) return false;
  if (evidence >= 3 && alternative < 6 * evidence) return true;
  if (prevalence >= 8 && candidatePrevalence < 200 * prevalence && alternative < 12) return true;
  if (observed >= 50 && alternative < 12) return true;
  if (prevalence >= 8 && !neighbors?.[1] && candidatePrevalence < 4000 * prevalence) return true;
  if (prevalence >= 2 && candidatePrevalence < 20 && alternative < 2) return true;
  return false;
}

/**
 * Learn protected OOV proper names & domain words corroborated by SOP wires
 * (extracted from prolog-formaliser/src/spelling-training.mjs).
 */
export function learnSpellingProtection(rows, dictionary, parseSop) {
  const groundingSlots = new Map([
    ['w.request.target', ['name', 'sort', 'ids']],
    ['w.request.constraint', ['value']],
  ]);
  const minimumUtterances = 3;
  const evidence = new Map();
  const occurrenceCounts = new Map();
  const seen = new Set();

  for (const { text, sop } of rows) {
    if (!text || !sop) continue;
    const unknown = new Set(
      spellcheckTokens(text)
        .map(([word]) => word.toLowerCase())
        .filter((word) => !dictionary.has(word)),
    );
    if (!unknown.size) continue;

    const utterance = text.trim().toLowerCase().replace(/\s+/g, ' ');
    if (!seen.has(utterance)) {
      seen.add(utterance);
      for (const word of unknown) occurrenceCounts.set(word, (occurrenceCounts.get(word) ?? 0) + 1);
    }
    let wires;
    try { wires = parseSop(sop); } catch { continue; }
    for (const { type, attrs } of wires) {
      for (const field of groundingSlots.get(type) ?? []) {
        for (const value of attrs[field] ?? []) {
          const lower = String(value).toLowerCase();
          if (!unknown.has(lower)) continue;
          const utterances = evidence.get(lower) ?? new Set();
          utterances.add(utterance);
          evidence.set(lower, utterances);
        }
      }
    }
  }
  return [...evidence]
    .filter(([word, utterances]) => utterances.size >= minimumUtterances && utterances.size > occurrenceCounts.get(word) / 2)
    .map(([word]) => word)
    .sort();
}

export function learnPredicatePairs(rows, dictionary, parseSop) {
  const evidence = new Map();
  for (const { text, sop } of rows) {
    if (!text || !sop || !sop.includes('predicate=')) continue;
    let wires;
    try { wires = parseSop(sop); } catch { continue; }
    for (const wire of wires) {
      if (wire.type !== 'w.request.request' || !wire.attrs.predicate?.length) continue;
      const predicate = wire.attrs.predicate[0].toLowerCase();
      const scope = wire.attrs.words?.[0] ?? text;
      if (!dictionary.has(predicate) || !text.includes(scope)) continue;
      const pairs = [...spellingNeighbors(scope)].filter(([left]) => left[0].toLowerCase() === predicate);
      if (pairs.length !== 1) continue;
      const key = predicate + ' ' + pairs[0][1][0].toLowerCase();
      const witness = scope.trim().toLowerCase().replace(/\s+/g, ' ');
      const prior = evidence.get(key);
      if (!prior) evidence.set(key, witness);
      else if (prior !== witness) evidence.set(key, true);
    }
  }
  return Object.fromEntries([...evidence].filter(([, confirmed]) => confirmed === true).sort());
}

export async function createPrologStrategy({
  knowledgeDir = DEFAULT_KNOWLEDGE_DIR,
  overlayPaths,
  dictPath = DEFAULT_DICT_PATH,
  freqPath = DEFAULT_FREQ_PATH,
  contextPath = DEFAULT_CONTEXT_PATH,
  context: explicitContext,
  useWorlds = true,
  minimumOdds = 3,
  swiplPath,
} = {}) {
  if (!existsSync(dictPath) || !existsSync(freqPath)) {
    throw new Error(`English spelling resources missing (${dictPath}). Run npm run setup.`);
  }

  const eng = loadEnglishResources({ dictPath, freqPath, contextPath });
  const defaultContext = explicitContext !== undefined ? explicitContext : eng.context;
  const kbLex = useWorlds ? loadSopWorldLexicon({ knowledgeDir, overlayPaths }) : { domainWords: new Set(), joiners: new Set() };

  // Write SOP world extras to a temp file so the persistent Prolog daemon loads them once at startup!
  const tempDir = mkdtempSync(join(tmpdir(), 'symbolic-spell-pl-'));
  const extrasFile = join(tempDir, 'extras.txt');
  const baseExtras = [...kbLex.domainWords].filter((w) => /^[a-z]+$/.test(w));
  writeFileSync(extrasFile, baseExtras.join('\n') + (baseExtras.length ? '\n' : ''), 'utf8');

  const swiplBin = resolveSwiplBinary(swiplPath);
  const child = spawn(swiplBin, ['-q', '-f', PROLOG_PROGRAM, '--', dictPath, freqPath, extrasFile], {
    stdio: ['pipe', 'pipe', 'pipe'],
  });

  const rl = createInterface({ input: child.stdout, crlfDelay: Infinity });
  const pending = new Map();
  let reqCounter = 0;
  let readyResolve;
  let readyReject;
  const readyPromise = new Promise((res, rej) => {
    readyResolve = res;
    readyReject = rej;
  });

  let stderrBuf = '';
  child.stderr.on('data', (chunk) => { stderrBuf += String(chunk); });
  child.on('error', (err) => {
    readyReject(err);
    for (const [, p] of pending) p.reject(err);
    pending.clear();
  });
  child.on('exit', (code) => {
    if (code !== 0 && code !== null) {
      const err = new Error(stderrBuf.trim() || `SWI-Prolog exited with code ${code}`);
      readyReject(err);
      for (const [, p] of pending) p.reject(err);
      pending.clear();
    }
  });

  let initialized = false;
  rl.on('line', (line) => {
    if (!line.trim()) return;
    let msg;
    try { msg = JSON.parse(line); } catch { return; }
    if (!initialized && msg.ready) {
      initialized = true;
      readyResolve();
      return;
    }
    const entry = pending.get(msg.id);
    if (entry) {
      pending.delete(msg.id);
      entry.resolve(msg.results);
    }
  });

  await readyPromise;

  function queryProlog(words, extraWords, contextual) {
    const id = ++reqCounter;
    return new Promise((resolveReq, rejectReq) => {
      pending.set(id, { resolve: resolveReq, reject: rejectReq });
      child.stdin.write(JSON.stringify({ id, words, knownWords: extraWords, contextual }) + '\n');
    });
  }

  async function check(text, { knownWords = [], context = defaultContext, topK = 1 } = {}) {
    const t0 = performance.now();
    const rawText = String(text ?? '');
    const supplied = [...knownWords].map((w) => w.toLowerCase());
    const protectedWords = new Set([...(context?.protectedWords ?? []), ...supplied]);
    const contextual = Boolean(context?.allPairs && context?.triples && context?.wordCounts);
    const eligibleTokens = spellcheckTokens(rawText).filter(([word]) => !protectedWords.has(word.toLowerCase()));
    const words = [...new Set(eligibleTokens.map(([token]) => token.toLowerCase()))];

    const corrections = [];
    const ambiguities = [];
    if (!words.length) {
      return {
        ok: true,
        strategy: 'prolog',
        rawText,
        text: rawText,
        cleanText: rawText,
        changed: false,
        confidence: 0.96,
        corrections,
        ambiguities,
        tokens: [],
        alternatives: [{ cleanText: rawText, confidence: 0.96 }],
        elapsedMs: performance.now() - t0,
      };
    }

    const dynamicExtras = supplied.filter((w) => /^[a-z]+$/.test(w));
    const scored = await queryProlog(words, dynamicExtras, contextual);
    const suggestions = new Map(words.map((w, idx) => [w, scored[idx]]));

    const neighbors = new Map();
    if (context) {
      for (const [left, right] of spellingNeighbors(rawText)) {
        if (!neighbors.has(left.index)) neighbors.set(left.index, []);
        if (!neighbors.has(right.index)) neighbors.set(right.index, []);
        neighbors.get(left.index)[1] = right[0].toLowerCase();
        neighbors.get(right.index)[0] = left[0].toLowerCase();
      }
    }

    let output = '';
    let cursor = 0;
    const outTokens = [];

    for (const { 0: original, index: start } of eligibleTokens) {
      const lower = original.toLowerCase();
      const { known, count, matches: candidatesForWord, splits } = suggestions.get(lower);
      const adjacent = neighbors.get(start);
      const split = contextual && supportedSplit(splits, original, adjacent, context, candidatesForWord);
      if (!split && !candidatesForWord.length) continue;

      let matches;
      if (split) {
        matches = [{ word: split, score: 100 }];
      } else if (known) {
        if (!contextual || !adjacent?.[0] || !adjacent?.[1] || original !== lower) continue;
        if (kbLex.joiners.has(adjacent[0]) && context.predicatePairs?.[lower + ' ' + adjacent[1]]) continue;
        matches = realWordRank(candidatesForWord, lower, adjacent, context);
      } else {
        matches = context ? contextualRank(candidatesForWord, adjacent, context) : candidatesForWord;
        if (contextual && preservesUnknown(original, count, matches, adjacent, context)) continue;
      }
      if (!matches.length) continue;

      const candidates = matches.map(({ word }) => {
        const wStr = String(word);
        return original === lower ? wStr : wStr[0].toUpperCase() + wStr.slice(1);
      });
      const end = start + original.length;
      if (matches[1] && matches[0].score < minimumOdds * matches[1].score) {
        ambiguities.push({ original, start, end, candidates });
        continue;
      }

      const [replacement] = candidates;
      corrections.push({ original, replacement, start, end, candidates });
      output += rawText.slice(cursor, start) + replacement;
      cursor = end;
      for (const part of replacement.split(' ')) {
        outTokens.push({
          text: part,
          rawText: original,
          rawStart: start,
          rawEnd: end,
          op: replacement.includes(' ') ? 'split' : 'edit',
          editCost: 1,
        });
      }
    }

    const cleanText = output + rawText.slice(cursor);
    const changed = corrections.length > 0;
    const confidence = ambiguities.length > 0 ? 0.65 : changed ? 0.88 : 0.96;

    const alternatives = [{ cleanText, confidence }];
    if (topK > 1) {
      const altSource = ambiguities[0] ?? corrections.find((c) => c.candidates.length > 1);
      if (altSource) {
        for (const cand of altSource.candidates.slice(0, topK)) {
          const altText = rawText.slice(0, altSource.start) + cand + rawText.slice(altSource.end);
          if (!alternatives.some((a) => a.cleanText === altText)) {
            alternatives.push({ cleanText: altText, confidence: 0.45 });
          }
        }
      }
    }

    return {
      ok: true,
      strategy: 'prolog',
      rawText,
      text: cleanText,
      cleanText,
      changed,
      confidence,
      corrections,
      ambiguities,
      tokens: outTokens,
      alternatives,
      elapsedMs: performance.now() - t0,
    };
  }

  return {
    name: 'prolog',
    check,
    normalise: check,
    async close() {
      rl.close();
      try { child.stdin.end(); } catch {}
      try { child.kill(); } catch {}
      try { rmSync(tempDir, { recursive: true, force: true }); } catch {}
    },
  };
}
