#!/usr/bin/env node
// Run all `symbolic-spell` strategies on unmodified public external benchmarks
// with published literature scores:
//   - Isolated-word benchmarks: Norvig spell-testset1, Norvig spell-testset2, GNU Aspell batch0.tab
//   - Contextual sentence benchmarks (NeuSpell protocol): BEA-60K, JFLEG, BEA-4660
//
// Options:
//   --only words|sentences   Run only isolated-word or only contextual sentence benchmarks
//   --strategies a,b         Comma-separated strategies (default: all available)
//   --full-z3                Run z3 on 100% of BEA-60K (default: deterministic 2,000-sentence slice)
//   --onnx-all               Run pretrained-onnx on 100% of sentence benchmarks (default: 150 per set)
//   --onnx-word-limit <N>    Cap pretrained-onnx rows on isolated-word sets (default: Infinity)
//   --json <file>            Save structured JSON results

import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { createSpellChecker, listStrategies, loadSpellDatasetCsv } from '../src/index.mjs';
import { isOnnxRuntimeAvailable } from '../src/strategies/pretrained-onnx.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..');
const CACHE_DIR = join(ROOT, '.cache', 'external-benchmarks');
const TRAIN_DIR = join(ROOT, 'dataset', 'train');

const WORD_BENCHMARKS = [
  {
    id: 'norvig1',
    name: 'Norvig spell-testset1',
    url: 'https://norvig.com/spell-testset1.txt',
    file: 'spell-testset1.txt',
    format: 'norvig',
  },
  {
    id: 'norvig2',
    name: 'Norvig spell-testset2',
    url: 'https://norvig.com/spell-testset2.txt',
    file: 'spell-testset2.txt',
    format: 'norvig',
  },
  {
    id: 'aspell-batch0',
    name: 'GNU Aspell batch0.tab',
    url: 'http://aspell.net/test/cur/batch0.tab',
    file: 'batch0.tab',
    format: 'tab',
  },
];

const SENT_BENCHMARKS = [
  {
    id: 'jfleg',
    name: 'NeuSpell JFLEG',
    cleanUrl: 'https://drive.usercontent.google.com/download?id=1jHR2f3JwnskDphQcaTXr0hLlp60qJxUl&export=download&confirm=t',
    noiseUrl: 'https://drive.usercontent.google.com/download?id=1sccH7dRhyctKAIQXBZEBmUWEiTN_-o6q&export=download&confirm=t',
    cleanFile: 'test.jfleg',
    noiseFile: 'test.jfleg.noise',
  },
  {
    id: 'bea4660',
    name: 'NeuSpell BEA-4660',
    cleanUrl: 'https://drive.usercontent.google.com/download?id=1v0tRcNZctvVGqrmjlda_6dH8AfZUzFGO&export=download&confirm=t',
    noiseUrl: 'https://drive.usercontent.google.com/download?id=1EmuKeNgBRzc760R0dSSuZ36xdikQRlIS&export=download&confirm=t',
    cleanFile: 'test.bea4660',
    noiseFile: 'test.bea4660.noise',
  },
  {
    id: 'bea60k',
    name: 'NeuSpell BEA-60K',
    cleanUrl: 'https://drive.usercontent.google.com/download?id=10VtrEThrDIiuFJf0gj4LeGDdP-y-yR--&export=download&confirm=t',
    noiseUrl: 'https://drive.usercontent.google.com/download?id=16AMIb6FVltgRR8xv8h7qacDUX8cOQK9d&export=download&confirm=t',
    cleanFile: 'test.bea60k',
    noiseFile: 'test.bea60k.noise',
  },
];

function normWordPred(pred, targets) {
  let out = String(pred ?? '').trim();
  const goldHasPunct = targets.some((t) => /[.!?]$/.test(t));
  if (!goldHasPunct) out = out.replace(/[.!?]+$/, '');
  return out.toLowerCase();
}

function evalWordItem(res, item) {
  const targets = item.targets.map((t) => t.toLowerCase());
  const top1 = normWordPred(res.cleanText, item.targets);
  const alts = (res.alternatives?.map((a) => normWordPred(a.cleanText, item.targets)) ?? [top1]);
  const ok1 = targets.includes(top1);
  const ok5 = ok1 || alts.slice(0, 5).some((a) => targets.includes(a));
  return { ok1, ok5 };
}

function evalSentenceItem(res, item) {
  const cleanTokens = item.clean.split(/\s+/);
  const corruptTokens = item.corrupt.split(/\s+/);
  const predTokens = String(res.cleanText ?? '').trim().split(/\s+/);
  let corr2corr = 0;
  let corr2incorr = 0;
  let incorr2corr = 0;
  let incorr2incorr = 0;

  for (let i = 0; i < cleanTokens.length; i++) {
    const cTok = cleanTokens[i];
    const xTok = corruptTokens[i];
    const pTok = predTokens[i] ?? '';
    const ok = pTok === cTok;
    if (cTok === xTok) {
      if (ok) corr2corr++;
      else corr2incorr++;
    } else if (ok) {
      incorr2corr++;
    } else {
      incorr2incorr++;
    }
  }
  return { corr2corr, corr2incorr, incorr2corr, incorr2incorr };
}

if (!isMainThread) {
  const { mode, strategy, items } = workerData;
  const checker = await createSpellChecker({ strategy });
  try {
    if (mode === 'word') {
      let top1 = 0;
      let top5 = 0;
      let sumMs = 0;
      const flags = [];
      for (const item of items) {
        const t0 = performance.now();
        const res = await checker.check(item.wrong, { topK: strategy === 'pretrained-onnx' ? 1 : 5 });
        const dt = Number.isFinite(res.elapsedMs) ? res.elapsedMs : performance.now() - t0;
        sumMs += dt;
        const { ok1, ok5 } = evalWordItem(res, item);
        if (ok1) top1++;
        if (ok5) top5++;
        flags.push(ok1 ? 1 : 0);
      }
      parentPort.postMessage({ count: items.length, top1, top5, sumMs, flags });
    } else {
      let corr2corr = 0;
      let corr2incorr = 0;
      let incorr2corr = 0;
      let incorr2incorr = 0;
      let sumMs = 0;
      for (const item of items) {
        const t0 = performance.now();
        const res = await checker.check(item.corrupt, { topK: 1 });
        const dt = Number.isFinite(res.elapsedMs) ? res.elapsedMs : performance.now() - t0;
        sumMs += dt;
        const m = evalSentenceItem(res, item);
        corr2corr += m.corr2corr;
        corr2incorr += m.corr2incorr;
        incorr2corr += m.incorr2corr;
        incorr2incorr += m.incorr2incorr;
      }
      parentPort.postMessage({
        count: items.length,
        corr2corr,
        corr2incorr,
        incorr2corr,
        incorr2incorr,
        sumMs,
      });
    }
  } finally {
    await checker.close();
  }
  process.exit(0);
}

function downloadCached(fileName, url) {
  mkdirSync(CACHE_DIR, { recursive: true });
  const dest = join(CACHE_DIR, fileName);
  if (existsSync(dest) && statSync(dest).size > 0) {
    const head = readFileSync(dest, 'utf8').slice(0, 256).trim().toLowerCase();
    if (!head.startsWith('<!doctype html') && !head.startsWith('<html')) {
      return dest;
    }
  }
  execFileSync('curl', ['-4', '-sSL', '--max-time', '120', '--retry', '2', '-o', dest, url], {
    stdio: 'pipe',
  });
  if (!existsSync(dest) || statSync(dest).size === 0) {
    throw new Error(`Empty download for ${fileName} (${url})`);
  }
  const head = readFileSync(dest, 'utf8').slice(0, 256).trim().toLowerCase();
  if (head.startsWith('<!doctype html') || head.startsWith('<html')) {
    throw new Error(`Received HTML error page instead of raw text for ${fileName} (${url})`);
  }
  return dest;
}

function parseNorvigFile(text) {
  const pairs = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || !line.includes(':')) continue;
    const colon = line.indexOf(':');
    const right = line.slice(0, colon).trim();
    const wrongs = line.slice(colon + 1).trim().split(/\s+/).filter(Boolean);
    for (const wrong of wrongs) {
      pairs.push({ wrong, targets: [right] });
    }
  }
  return pairs;
}

function parseTabFile(text) {
  const pairs = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const parts = line.split('\t');
    if (parts.length < 2) continue;
    const wrong = parts[0].trim();
    const targets = parts[1]
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (wrong && targets.length > 0) {
      pairs.push({ wrong, targets });
    }
  }
  return pairs;
}

function loadSentencePairs(cleanPath, noisePath) {
  const cleanLines = readFileSync(cleanPath, 'utf8').replace(/\r\n/g, '\n').split('\n');
  const noiseLines = readFileSync(noisePath, 'utf8').replace(/\r\n/g, '\n').split('\n');
  const n = Math.min(cleanLines.length, noiseLines.length);
  const pairs = [];
  let skippedMismatch = 0;
  for (let i = 0; i < n; i++) {
    const clean = cleanLines[i].trim();
    const corrupt = noiseLines[i].trim();
    if (!clean && !corrupt) continue;
    if (!clean || !corrupt) {
      skippedMismatch++;
      continue;
    }
    if (clean.split(/\s+/).length !== corrupt.split(/\s+/).length) {
      skippedMismatch++;
      continue;
    }
    pairs.push({ clean, corrupt });
  }
  return { pairs, skippedMismatch };
}

function evenlySpacedSlice(items, limit) {
  if (!Number.isFinite(limit) || limit >= items.length) return items;
  const out = [];
  const step = items.length / limit;
  for (let i = 0; i < limit; i++) {
    out.push(items[Math.min(items.length - 1, Math.floor(i * step))]);
  }
  return out;
}

function runWorkerSlice(workerDataObj) {
  return new Promise((resolvePromise, rejectPromise) => {
    const w = new Worker(fileURLToPath(import.meta.url), { workerData: workerDataObj });
    w.on('message', resolvePromise);
    w.on('error', rejectPromise);
    w.on('exit', (code) => {
      if (code !== 0) rejectPromise(new Error(`Worker exited with code ${code}`));
    });
  });
}

async function runWordDataset(strategy, items, numWorkers) {
  if (items.length >= 200 && strategy !== 'pretrained-onnx' && numWorkers > 1) {
    const workers = Math.min(numWorkers, items.length);
    const sliceSize = Math.ceil(items.length / workers);
    const tasks = [];
    for (let i = 0; i < items.length; i += sliceSize) {
      tasks.push(runWorkerSlice({ mode: 'word', strategy, items: items.slice(i, i + sliceSize) }));
    }
    const parts = await Promise.all(tasks);
    let count = 0;
    let top1 = 0;
    let top5 = 0;
    let sumMs = 0;
    for (const p of parts) {
      count += p.count;
      top1 += p.top1;
      top5 += p.top5;
      sumMs += p.sumMs;
    }
    return {
      count,
      top1,
      top5,
      top1Pct: Number(((100 * top1) / count).toFixed(2)),
      top5Pct: Number(((100 * top5) / count).toFixed(2)),
      meanMs: Number((sumMs / count).toFixed(3)),
    };
  }

  const checker = await createSpellChecker({ strategy });
  let top1 = 0;
  let top5 = 0;
  let sumMs = 0;
  try {
    for (const item of items) {
      const t0 = performance.now();
      const res = await checker.check(item.wrong, { topK: strategy === 'pretrained-onnx' ? 1 : 5 });
      const dt = Number.isFinite(res.elapsedMs) ? res.elapsedMs : performance.now() - t0;
      sumMs += dt;
      const { ok1, ok5 } = evalWordItem(res, item);
      if (ok1) top1++;
      if (ok5) top5++;
    }
  } finally {
    await checker.close();
  }
  return {
    count: items.length,
    top1,
    top5,
    top1Pct: Number(((100 * top1) / items.length).toFixed(2)),
    top5Pct: Number(((100 * top5) / items.length).toFixed(2)),
    meanMs: Number((sumMs / items.length).toFixed(3)),
  };
}

async function runSentenceDataset(strategy, items, numWorkers) {
  let corr2corr = 0;
  let corr2incorr = 0;
  let incorr2corr = 0;
  let incorr2incorr = 0;
  let sumMs = 0;

  if (items.length >= 200 && strategy !== 'pretrained-onnx' && numWorkers > 1) {
    const workers = Math.min(numWorkers, items.length);
    const sliceSize = Math.ceil(items.length / workers);
    const tasks = [];
    for (let i = 0; i < items.length; i += sliceSize) {
      tasks.push(runWorkerSlice({ mode: 'sentence', strategy, items: items.slice(i, i + sliceSize) }));
    }
    const parts = await Promise.all(tasks);
    for (const p of parts) {
      corr2corr += p.corr2corr;
      corr2incorr += p.corr2incorr;
      incorr2corr += p.incorr2corr;
      incorr2incorr += p.incorr2incorr;
      sumMs += p.sumMs;
    }
  } else {
    const checker = await createSpellChecker({ strategy });
    try {
      for (const item of items) {
        const t0 = performance.now();
        const res = await checker.check(item.corrupt, { topK: 1 });
        const dt = Number.isFinite(res.elapsedMs) ? res.elapsedMs : performance.now() - t0;
        sumMs += dt;
        const m = evalSentenceItem(res, item);
        corr2corr += m.corr2corr;
        corr2incorr += m.corr2incorr;
        incorr2corr += m.incorr2corr;
        incorr2incorr += m.incorr2incorr;
      }
    } finally {
      await checker.close();
    }
  }

  const totalTokens = corr2corr + corr2incorr + incorr2corr + incorr2incorr;
  const totalErrors = incorr2corr + incorr2incorr;
  const accPct = totalTokens ? Number(((100 * (corr2corr + incorr2corr)) / totalTokens).toFixed(2)) : 0;
  const wcrPct = totalErrors ? Number(((100 * incorr2corr) / totalErrors).toFixed(2)) : 0;
  const meanMs = Number((sumMs / Math.max(1, items.length)).toFixed(3));
  return {
    sentences: items.length,
    totalTokens,
    totalErrors,
    corr2corr,
    corr2incorr,
    incorr2corr,
    incorr2incorr,
    accPct,
    wcrPct,
    meanMs,
  };
}

function loadTrainTargets() {
  const targets = new Set();
  if (!existsSync(TRAIN_DIR)) return targets;
  for (const fn of readdirSync(TRAIN_DIR).filter((f) => f.endsWith('.csv'))) {
    for (const r of loadSpellDatasetCsv(join(TRAIN_DIR, fn))) {
      targets.add(r.correct.trim().toLowerCase());
    }
  }
  return targets;
}

const args = process.argv.slice(2);
const onlyMode = args.includes('--only') ? args[args.indexOf('--only') + 1] : 'all';
const fullZ3 = args.includes('--full-z3');
const onnxAll = args.includes('--onnx-all');
const onnxWordLimit = args.includes('--onnx-word-limit')
  ? Math.max(1, Number(args[args.indexOf('--onnx-word-limit') + 1]))
  : Infinity;
const jsonOut = args.includes('--json') ? args[args.indexOf('--json') + 1] : null;

const onnxAvailable = isOnnxRuntimeAvailable();
const requestedStrategies = args.includes('--strategies')
  ? args[args.indexOf('--strategies') + 1].split(',')
  : listStrategies();
const strategies = requestedStrategies.filter((s) => {
  if (s === 'pretrained-onnx' && !onnxAvailable && !args.includes('--strategies')) return false;
  return true;
});

const cpuWorkers = Math.min(10, Math.max(2, Math.floor(os.cpus().length / 2)));
const report = { wordBenchmarks: {}, sentenceBenchmarks: {}, hybridOnnxSlice: {}, strategies };

const trainTargets = loadTrainTargets();

if (onlyMode === 'all' || onlyMode === 'words') {
  console.log('=== Downloading & Parsing Isolated-Word Benchmarks ===');
  const wordSets = [];
  for (const spec of WORD_BENCHMARKS) {
    const filePath = downloadCached(spec.file, spec.url);
    const text = readFileSync(filePath, 'utf8');
    const items = spec.format === 'norvig' ? parseNorvigFile(text) : parseTabFile(text);
    wordSets.push({ ...spec, items });
    console.log(`- ${spec.name}: ${items.length} pairs (${spec.file})`);
  }

  for (const strat of strategies) {
    report.wordBenchmarks[strat] = {};
    for (const ws of wordSets) {
      const slice = strat === 'pretrained-onnx' ? evenlySpacedSlice(ws.items, onnxWordLimit) : ws.items;
      const stats = await runWordDataset(strat, slice, cpuWorkers);
      report.wordBenchmarks[strat][ws.id] = stats;
      console.log(
        `[words] ${strat.padEnd(15)} | ${ws.id.padEnd(13)} (${stats.count}/${ws.items.length}) -> ` +
        `Top-1: ${stats.top1Pct.toFixed(1)}% | Top-5: ${stats.top5Pct.toFixed(1)}% | ${stats.meanMs.toFixed(2)} ms/ex`,
      );
    }
  }
}

if (onlyMode === 'all' || onlyMode === 'sentences') {
  console.log('\n=== Downloading & Parsing Contextual Sentence Benchmarks (NeuSpell protocol) ===');
  const sentSets = [];
  for (const spec of SENT_BENCHMARKS) {
    const cleanPath = downloadCached(spec.cleanFile, spec.cleanUrl);
    const noisePath = downloadCached(spec.noiseFile, spec.noiseUrl);
    const { pairs, skippedMismatch } = loadSentencePairs(cleanPath, noisePath);
    let overlap = 0;
    for (const p of pairs) {
      if (trainTargets.has(p.clean.toLowerCase())) overlap++;
    }
    sentSets.push({ ...spec, pairs, skippedMismatch, trainOverlap: overlap });
    console.log(
      `- ${spec.name}: ${pairs.length.toLocaleString('en-US')} aligned sentences ` +
      `(skipped length-mismatch: ${skippedMismatch}, train overlap: ${overlap})`,
    );
  }

  for (const strat of strategies) {
    report.sentenceBenchmarks[strat] = {};
    for (const ss of sentSets) {
      let slice = ss.pairs;
      if (strat === 'pretrained-onnx' && !onnxAll) {
        slice = evenlySpacedSlice(ss.pairs, 150);
      } else if (strat === 'z3' && ss.id === 'bea60k' && !fullZ3) {
        slice = evenlySpacedSlice(ss.pairs, 2000);
      }
      const stats = await runSentenceDataset(strat, slice, cpuWorkers);
      report.sentenceBenchmarks[strat][ss.id] = {
        ...stats,
        poolSentences: ss.pairs.length,
        trainOverlap: ss.trainOverlap,
      };
      console.log(
        `[sents] ${strat.padEnd(15)} | ${ss.id.padEnd(8)} (${stats.sentences}/${ss.pairs.length}) -> ` +
        `WCR: ${stats.wcrPct.toFixed(1)}% | Acc: ${stats.accPct.toFixed(1)}% | ${stats.meanMs.toFixed(2)} ms/sent`,
      );
    }
  }

  // Also run hybrid 1-to-1 on the exact pretrained-onnx slice if onnx was subsampled
  if (!onnxAll && strategies.includes('pretrained-onnx') && strategies.includes('hybrid')) {
    console.log('\n=== 1-to-1 Hybrid vs Pretrained-ONNX on Same 150-Sentence Slices ===');
    for (const ss of sentSets) {
      const slice = evenlySpacedSlice(ss.pairs, 150);
      const hyb = await runSentenceDataset('hybrid', slice, cpuWorkers);
      const onnx = report.sentenceBenchmarks['pretrained-onnx'][ss.id];
      report.hybridOnnxSlice[ss.id] = { hybrid: hyb, onnx };
      console.log(
        `- ${ss.name} (150 ex): hybrid WCR=${hyb.wcrPct.toFixed(1)}% (Acc=${hyb.accPct.toFixed(1)}%, ${hyb.meanMs.toFixed(2)} ms) ` +
        `vs pretrained-onnx WCR=${onnx.wcrPct.toFixed(1)}% (Acc=${onnx.accPct.toFixed(1)}%, ${onnx.meanMs.toFixed(2)} ms)`,
      );
    }
  }
}

console.log('\n=== Markdown Tables Summary ===');

if (onlyMode === 'all' || onlyMode === 'sentences') {
  console.log('\n#### Contextual Sentence Benchmarks (NeuSpell Protocol — Word Correction Rate / Word Accuracy)');
  console.log('| System / Strategy | BEA-60K WCR | JFLEG WCR | BEA-4660 WCR | Latency |');
  console.log('|---|---:|---:|---:|---:|');
  console.log('| **GNU Aspell** *(published, CPU)* | 48.7% | 55.6% | 10.1% | 7.3 ms |');
  console.log('| **JamSpell** *(published, CPU)* | 68.9% | 74.5% | 72.9% | 2.6 ms |');
  console.log('| **NeuSpell SC-LSTM** *(published, GPU)* | 76.7% | 81.1% | 86.6% | 2.8 ms |');
  console.log('| **NeuSpell BERT** *(published, GPU)* | 79.1% | 85.0% | 92.5% | 7.1 ms |');
  console.log('| **NeuSpell SC-LSTM + ELMo** *(published, GPU)* | 79.8% | 85.0% | 91.9% | 15.8 ms |');
  for (const strat of strategies) {
    const b60 = report.sentenceBenchmarks[strat].bea60k;
    const jfl = report.sentenceBenchmarks[strat].jfleg;
    const b46 = report.sentenceBenchmarks[strat].bea4660;
    const avgMs = ((b60.meanMs + jfl.meanMs + b46.meanMs) / 3).toFixed(2);
    const suffix = b60.sentences < b60.poolSentences ? ` (${b60.sentences} ex*)` : '';
    console.log(
      `| **${strat}**${suffix} | ${b60.wcrPct.toFixed(1)}% | ${jfl.wcrPct.toFixed(1)}% | ${b46.wcrPct.toFixed(1)}% | ${avgMs} ms |`,
    );
  }
}

if (onlyMode === 'all' || onlyMode === 'words') {
  console.log('\n#### Isolated-Word Benchmarks (Top-1 Exact Accuracy)');
  console.log('| System / Strategy | Norvig Set 1 (270) | Norvig Set 2 (400) | Aspell batch0 (547) | Latency |');
  console.log('|---|---:|---:|---:|---:|');
  console.log('| **Norvig (21-line Python)** *(published)* | 75.0% | 68.0% | — | — |');
  console.log('| **GNU Aspell 0.60.8 Normal** *(published, 499 ex\*)* | — | — | 58.7% | — |');
  console.log('| **Hunspell 1.7** *(published, 499 ex\*)* | — | — | 56.7% | — |');
  console.log('| **Ispell 3.4.00** *(published, 499 ex\*)* | — | — | 39.5% | — |');
  for (const strat of strategies) {
    const n1 = report.wordBenchmarks[strat].norvig1;
    const n2 = report.wordBenchmarks[strat].norvig2;
    const ab = report.wordBenchmarks[strat]['aspell-batch0'];
    const avgMs = ((n1.meanMs + n2.meanMs + ab.meanMs) / 3).toFixed(2);
    console.log(
      `| **${strat}** | ${n1.top1Pct.toFixed(1)}% | ${n2.top1Pct.toFixed(1)}% | ${ab.top1Pct.toFixed(1)}% | ${avgMs} ms |`,
    );
  }
}

if (jsonOut) {
  writeFileSync(resolve(jsonOut), JSON.stringify(report, null, 2) + '\n', 'utf8');
}
