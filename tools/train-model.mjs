#!/usr/bin/env node
// Train `models/char-ctx-reranker.json` strictly on `dataset/train/*.csv`.
// Verifies 0% sentence overlap against `dataset/eval/*.csv` before training!

import { existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadSpellDatasetCsv } from '../src/csv.mjs';
import { buildWorldVocab, DEFAULT_KNOWLEDGE_DIR, loadSopWorldLexicon } from '../src/kb-vocab.mjs';
import { segmentText } from '../src/tokenize.mjs';
import { generateCandidateEdges } from '../src/strategies/world-symspell.mjs';
import { DEFAULT_MODEL_PATH, extractEdgeFeatures, FEATURE_NAMES, scoreFeaturesWithModel } from '../src/strategies/trained-model.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..');
const TRAIN_DIR = join(ROOT, 'dataset', 'train');
const EVAL_DIR = join(ROOT, 'dataset', 'eval');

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

// 1. Load all `dataset/eval/*.csv` strings to assert 0% overlap!
const evalSentences = new Set();
const evalSingleWords = new Set();
if (existsSync(EVAL_DIR)) {
  for (const fn of readdirSync(EVAL_DIR).filter((f) => f.endsWith('.csv')).sort()) {
    for (const r of loadSpellDatasetCsv(join(EVAL_DIR, fn))) {
      evalSentences.add(r.mistake.trim().toLowerCase());
      evalSentences.add(r.correct.trim().toLowerCase());
      if (!r.mistake.includes(' ') && !r.correct.includes(' ')) {
        evalSingleWords.add(r.mistake.trim().toLowerCase());
        evalSingleWords.add(r.correct.trim().toLowerCase());
      }
    }
  }
}

// 2. Load training rows exclusively from `dataset/train/*.csv`
const trainFiles = existsSync(TRAIN_DIR) ? readdirSync(TRAIN_DIR).filter((f) => f.endsWith('.csv')).sort() : [];
if (trainFiles.length === 0) {
  throw new Error(`No training CSVs found in ${TRAIN_DIR}. Run: npm run fetch-datasets`);
}

const rawTrainRows = [];
const trainTargetsSet = new Set();
const trainWordsSet = new Set();
let skippedOverlap = 0;
for (const fn of trainFiles) {
  for (const r of loadSpellDatasetCsv(join(TRAIN_DIR, fn))) {
    if (evalSentences.has(r.mistake.trim().toLowerCase()) || evalSentences.has(r.correct.trim().toLowerCase())) {
      skippedOverlap++;
      continue;
    }
    rawTrainRows.push(r);
    trainTargetsSet.add(r.correct.trim().toLowerCase());
    for (const w of r.correct.toLowerCase().match(/[a-z]+/g) ?? []) trainWordsSet.add(w);
  }
}
console.log(
  `Training exclusively on dataset/train/*.csv (${rawTrainRows.length.toLocaleString('en-US')} rows, ` +
  `${trainTargetsSet.size.toLocaleString('en-US')} distinct sentences, ${trainWordsSet.size.toLocaleString('en-US')} distinct words across ${trainFiles.length} CSVs; ` +
  `verified 0% overlap with ${evalSentences.size.toLocaleString('en-US')} dataset/eval/ strings, skipped=${skippedOverlap}).`,
);

const kbLex = loadSopWorldLexicon({ knowledgeDir: DEFAULT_KNOWLEDGE_DIR });
const vocab = buildWorldVocab({ knowledgeDir: DEFAULT_KNOWLEDGE_DIR, includeEnglishDict: true, useContext: true });

const groups = [];

function addEdgesGroup(corruptedText, startChar, endChar, targetWordsLower) {
  const { segments } = segmentText(corruptedText, vocab);
  const edgesFrom = generateCandidateEdges(segments, vocab, { allowRealWord: true, joiners: kbLex.joiners });
  const sIdx = segments.findIndex((s) => s.start === startChar);
  if (sIdx < 0) return false;
  const list = edgesFrom[sIdx];
  if (!list || list.length < 2) return false;

  const targetJoined = targetWordsLower.join(' ');
  const tIdx = list.findIndex(
    (e) => segments[e.endSeg].end === endChar && e.lowerWords.join(' ') === targetJoined,
  );
  if (tIdx < 0) return false;

  groups.push({
    feats: list.map((e) => extractEdgeFeatures(e, segments, vocab)),
    targetIdx: tIdx,
  });
  return true;
}

// Extract candidate-lattice supervision directly from `(mistake, correct)` sentence pairs in `dataset/train/*.csv`!
for (const { mistake, correct } of rawTrainRows) {
  if (mistake === correct) {
    // Identical clean sentence: any word where `generateCandidateEdges` proposes a `real_word` or `split` temptation teaches `keep`!
    const { segments } = segmentText(mistake, vocab);
    const edgesFrom = generateCandidateEdges(segments, vocab, { allowRealWord: true, joiners: kbLex.joiners });
    for (let i = 0; i < segments.length; i++) {
      if (edgesFrom[i].length >= 2) {
        const tIdx = edgesFrom[i].findIndex((e) => e.endSeg === i && e.lowerWords.join(' ') === segments[i].lower);
        if (tIdx >= 0) {
          groups.push({
            feats: edgesFrom[i].map((e) => extractEdgeFeatures(e, segments, vocab)),
            targetIdx: tIdx,
          });
        }
      }
    }
    continue;
  }

  // Align differing span `[startChar .. endChar]` between `mistake` and `correct` by longest common prefix & suffix on tokens
  const mSegs = segmentText(mistake, vocab).segments;
  const cSegs = segmentText(correct, vocab).segments;
  let pref = 0;
  while (pref < mSegs.length && pref < cSegs.length && mSegs[pref].text === cSegs[pref].text) pref++;
  let suf = 0;
  while (
    suf < mSegs.length - pref &&
    suf < cSegs.length - pref &&
    mSegs[mSegs.length - 1 - suf].text === cSegs[cSegs.length - 1 - suf].text
  ) {
    suf++;
  }
  const mDiff = mSegs.slice(pref, mSegs.length - suf);
  const cDiff = cSegs.slice(pref, cSegs.length - suf);
  if (mDiff.length >= 1 && mDiff.length <= 3 && cDiff.length >= 1 && cDiff.length <= 3) {
    const startChar = mDiff[0].start;
    const endChar = mDiff[mDiff.length - 1].end;
    const targetLower = cDiff.filter((s) => s.isWord).map((s) => s.lower);
    if (targetLower.length > 0) {
      addEdgesGroup(mistake, startChar, endChar, targetLower);
    }
  } else if (mDiff.length > 0 && mSegs.length === cSegs.length) {
    // Multiple independent single-word typos in the same sentence
    for (let k = 0; k < mSegs.length; k++) {
      if (mSegs[k].text !== cSegs[k].text && mSegs[k].isWord && cSegs[k].isWord) {
        addEdgesGroup(mistake, mSegs[k].start, mSegs[k].end, [cSegs[k].lower]);
      }
    }
  }
}

// Supplement with legitimate OOV keep controls from corpus counts (strictly disjoint from evalSingleWords)
if (vocab.context?.wordCounts) {
  let keptOov = 0;
  for (const [w, cnt] of Object.entries(vocab.context.wordCounts)) {
    if (cnt >= 30 && !vocab.hasWord(w) && /^[a-z]{5,}$/.test(w) && !evalSingleWords.has(w)) {
      const hits = vocab.lookup(w, { maxDist: 1, includePhonetic: false });
      const top = hits[0];
      if (top && (top.kind === 'transpose' || top.kind === 'doubled' || top.freq > 15 * cnt)) continue;
      const sent = `please check the ${w} block`;
      if (evalSentences.has(sent)) continue;
      const pos = sent.indexOf(w);
      if (addEdgesGroup(sent, pos, pos + w.length, [w]) && ++keptOov >= 80) break;
    }
  }
}

for (let i = groups.length - 1; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1));
  [groups[i], groups[j]] = [groups[j], groups[i]];
}

const splitIdx = Math.floor(groups.length * 0.85);
const trainGroups = groups.slice(0, splitIdx);
const valGroups = groups.slice(splitIdx);
console.log(`Extracted ${groups.length.toLocaleString('en-US')} listwise candidate groups from dataset/train/ (train=${trainGroups.length}, val=${valGroups.length}).`);

const inDim = FEATURE_NAMES.length;
const hidDim = 24;
const model = {
  version: '2.0.0',
  trainedOn: 'dataset/train/*.csv (0% overlap with dataset/eval/*.csv)',
  trainFiles,
  architecture: 'mlp-relu-skip-listwise',
  usesSymbolicCost: false,
  usesWordEmbeddings: false,
  featureNames: FEATURE_NAMES,
  inDim,
  hidDim,
  numParams: hidDim * inDim + hidDim + hidDim + 1 + inDim,
  trainCsvRows: rawTrainRows.length,
  trainDistinctTargets: trainTargetsSet.size,
  trainDistinctWords: trainWordsSet.size,
  W1: Array.from({ length: hidDim * inDim }, () => (rng() - 0.5) * 0.25),
  b1: new Array(hidDim).fill(0.05),
  W2: Array.from({ length: hidDim }, () => (rng() - 0.5) * 0.25),
  b2: 0,
  wSkip: new Array(inDim).fill(0),
};

function makeAdamState(len) {
  return { m: new Float64Array(len), v: new Float64Array(len) };
}
const stW1 = makeAdamState(hidDim * inDim);
const stb1 = makeAdamState(hidDim);
const stW2 = makeAdamState(hidDim);
const stSkip = makeAdamState(inDim);

function adamStep(arr, grad, state, stepNum, lr, wd = 1e-4) {
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const bc1 = 1 - Math.pow(b1, stepNum);
  const bc2 = 1 - Math.pow(b2, stepNum);
  for (let i = 0; i < arr.length; i++) {
    const g = grad[i] + wd * arr[i];
    state.m[i] = b1 * state.m[i] + (1 - b1) * g;
    state.v[i] = b2 * state.v[i] + (1 - b2) * g * g;
    const mHat = state.m[i] / bc1;
    const vHat = state.v[i] / bc2;
    arr[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
  }
}

function evaluateSplit(splitGroups, m) {
  let loss = 0;
  let hits = 0;
  for (const g of splitGroups) {
    const logits = g.feats.map((f) => scoreFeaturesWithModel(f, m));
    let maxL = -Infinity;
    let bestIdx = 0;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxL) { maxL = logits[i]; bestIdx = i; }
    }
    let sumExp = 0;
    for (let i = 0; i < logits.length; i++) sumExp += Math.exp(logits[i] - maxL);
    loss += -(logits[g.targetIdx] - maxL - Math.log(sumExp));
    if (bestIdx === g.targetIdx) hits++;
  }
  return {
    loss: loss / Math.max(1, splitGroups.length),
    acc: hits / Math.max(1, splitGroups.length),
  };
}

let bestValAcc = -1;
let bestSnapshot = null;
let globalStep = 0;
const batchSize = 64;
const epochs = 55;

for (let ep = 1; ep <= epochs; ep++) {
  for (let i = trainGroups.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [trainGroups[i], trainGroups[j]] = [trainGroups[j], trainGroups[i]];
  }
  const lr = 0.015 * Math.pow(0.96, ep - 1);

  for (let start = 0; start < trainGroups.length; start += batchSize) {
    const end = Math.min(trainGroups.length, start + batchSize);
    const bLen = end - start;
    const gW1 = new Float64Array(hidDim * inDim);
    const gb1 = new Float64Array(hidDim);
    const gW2 = new Float64Array(hidDim);
    const gSkip = new Float64Array(inDim);

    for (let bi = start; bi < end; bi++) {
      const grp = trainGroups[bi];
      const m = grp.feats.length;
      const logits = new Float64Array(m);
      const hidActs = Array.from({ length: m }, () => new Float64Array(hidDim));

      let maxL = -Infinity;
      for (let c = 0; c < m; c++) {
        const f = grp.feats[c];
        let l = model.b2;
        for (let i = 0; i < inDim; i++) l += model.wSkip[i] * f[i];
        for (let h = 0; h < hidDim; h++) {
          let pre = model.b1[h];
          const off = h * inDim;
          for (let i = 0; i < inDim; i++) pre += model.W1[off + i] * f[i];
          if (pre > 0) {
            hidActs[c][h] = pre;
            l += model.W2[h] * pre;
          }
        }
        logits[c] = l;
        if (l > maxL) maxL = l;
      }

      let sumExp = 0;
      const probs = new Float64Array(m);
      for (let c = 0; c < m; c++) {
        probs[c] = Math.exp(logits[c] - maxL);
        sumExp += probs[c];
      }

      for (let c = 0; c < m; c++) {
        const dLogit = (probs[c] / sumExp - (c === grp.targetIdx ? 1 : 0)) / bLen;
        if (Math.abs(dLogit) < 1e-12) continue;
        const f = grp.feats[c];
        for (let i = 0; i < inDim; i++) gSkip[i] += dLogit * f[i];
        const ha = hidActs[c];
        for (let h = 0; h < hidDim; h++) {
          if (ha[h] > 0) {
            gW2[h] += dLogit * ha[h];
            const dPre = dLogit * model.W2[h];
            gb1[h] += dPre;
            const off = h * inDim;
            for (let i = 0; i < inDim; i++) gW1[off + i] += dPre * f[i];
          }
        }
      }
    }

    globalStep++;
    adamStep(model.W1, gW1, stW1, globalStep, lr, 1e-4);
    adamStep(model.b1, gb1, stb1, globalStep, lr, 0);
    adamStep(model.W2, gW2, stW2, globalStep, lr, 1e-4);
    adamStep(model.wSkip, gSkip, stSkip, globalStep, lr, 1e-4);
  }

  const val = evaluateSplit(valGroups, model);
  if (val.acc > bestValAcc || (val.acc === bestValAcc && val.loss < (bestSnapshot?.valLoss ?? Infinity))) {
    bestValAcc = val.acc;
    bestSnapshot = {
      ...model,
      W1: model.W1.map((x) => Number(x.toFixed(5))),
      b1: model.b1.map((x) => Number(x.toFixed(5))),
      W2: model.W2.map((x) => Number(x.toFixed(5))),
      wSkip: model.wSkip.map((x) => Number(x.toFixed(5))),
      valAcc: Number(val.acc.toFixed(4)),
      valLoss: Number(val.loss.toFixed(4)),
      trainGroups: trainGroups.length,
      valGroups: valGroups.length,
    };
  }
  if (ep === 1 || ep % 15 === 0 || ep === epochs) {
    const tr = evaluateSplit(trainGroups.slice(0, 800), model);
    console.log(`Epoch ${String(ep).padStart(2)}: trainLoss=${tr.loss.toFixed(4)} trainAcc=${(tr.acc * 100).toFixed(1)}% | valLoss=${val.loss.toFixed(4)} valAcc=${(val.acc * 100).toFixed(2)}%`);
  }
}

mkdirSync(dirname(DEFAULT_MODEL_PATH), { recursive: true });
writeFileSync(DEFAULT_MODEL_PATH, JSON.stringify(bestSnapshot, null, 2) + '\n', 'utf8');
console.log(`Saved trained MLP model to ${DEFAULT_MODEL_PATH} (best valAcc=${(bestSnapshot.valAcc * 100).toFixed(2)}%, size=${(JSON.stringify(bestSnapshot).length / 1024).toFixed(1)} KB).`);
