#!/usr/bin/env node
// Build `.cache/spell/context.json` (bigram, trigram, word prevalence, protected names,
// and corroborated predicate pairs) from `webmeet-dataset` training split.

import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseCsv } from '../src/csv.mjs';
import { parseSopWires } from '../src/kb-vocab.mjs';
import { DEFAULT_CONTEXT_PATH, DEFAULT_DICT_PATH } from '../src/vocab.mjs';
import { learnPredicatePairs, learnSpellingProtection, spellcheckTokens, spellingNeighbors } from '../src/strategies/prolog.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..');
const WEBMEET = resolve(process.env.WEBMEET_DATASET ?? join(ROOT, '..', 'webmeet-dataset'));

if (!existsSync(DEFAULT_DICT_PATH)) {
  throw new Error(`Missing dictionary at ${DEFAULT_DICT_PATH}. Run npm run setup first.`);
}
const dictionary = new Set(readFileSync(DEFAULT_DICT_PATH, 'utf8').toLowerCase().trim().split(/\r?\n/));

const training = [];
for (const tab of ['drawing', 'diagram', 'document', 'calendar']) {
  const dir = join(WEBMEET, tab);
  if (!existsSync(dir)) continue;
  for (const file of readdirSync(dir).filter((f) => f.endsWith('.csv')).sort()) {
    const rows = parseCsv(readFileSync(join(dir, file), 'utf8'));
    for (let r = 1; r < rows.length; r++) {
      const [text, sop] = rows[r];
      if (!text || !sop) continue;
      // Exclude bucket 0 (1% holdout) identically to prolog-formaliser
      const bucket = createHash('sha256').update(`${tab}/${file}:${r}\0${text}`).digest()[0] % 100;
      if (bucket === 0) continue;
      training.push({ text, sop });
    }
  }
}

const counts = Object.create(null);
const pairs = Object.create(null);
const wordCounts = Object.create(null);
const allPairs = Object.create(null);
const triples = Object.create(null);
const increment = (counter, key) => { counter[key] = (counter[key] ?? 0) + 1; };
let total = 0;

for (const { text } of training) {
  for (const [word] of spellcheckTokens(text)) increment(wordCounts, word.toLowerCase());
  let previous;
  for (const [left, right] of spellingNeighbors(text)) {
    const first = left[0].toLowerCase();
    const second = right[0].toLowerCase();
    const key = first + ' ' + second;
    increment(allPairs, key);
    if (previous?.right === left.index) increment(triples, previous.first + ' ' + key);
    previous = { first, right: right.index };
    if (!dictionary.has(first) || !dictionary.has(second)) continue;
    pairs[key] = (pairs[key] ?? 0) + 1;
    counts[first] = (counts[first] ?? 0) + 1;
    counts[second] = (counts[second] ?? 0) + 1;
    total += 2;
  }
}

for (const counter of [pairs, allPairs, triples]) {
  for (const key of Object.keys(counter)) {
    if (counter[key] < 2) delete counter[key];
  }
}

const protectedWords = learnSpellingProtection(training, dictionary, parseSopWires);
const predicatePairs = learnPredicatePairs(training, dictionary, parseSopWires);

mkdirSync(dirname(DEFAULT_CONTEXT_PATH), { recursive: true });
const staging = `${DEFAULT_CONTEXT_PATH}.${process.pid}`;
writeFileSync(staging, JSON.stringify({
  rows: training.length,
  total,
  counts,
  pairs,
  wordCounts,
  allPairs,
  triples,
  protectedWords,
  predicatePairs,
}) + '\n');
renameSync(staging, DEFAULT_CONTEXT_PATH);
console.log(`Built ${DEFAULT_CONTEXT_PATH} from ${training.length} rows (${Object.keys(pairs).length} bigrams, ${protectedWords.length} protected words).`);
