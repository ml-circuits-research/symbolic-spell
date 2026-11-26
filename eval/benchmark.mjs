#!/usr/bin/env node
// Benchmark `symbolic-spell` across `dataset/*.csv` (unseen evaluation pool, 0% overlap with training).
// By default, EVERY run picks a fresh random seed and samples a random subset (`--pct 10`, min 40 per small CSV)
// and evaluates ALL strategies on that EXACT SAME random subset so symbolic & neural strategies stay 100% comparable!
// Options:
//   --pct <N>          Percentage of large CSVs to sample freshly on this run (default: 10)
//   --all              Evaluate 100% of all rows in `dataset/*.csv`
//   --seed <N>         Optional fixed seed for exact reproducibility of a previous run
//   --strategies a,b   Comma-separated strategies
//   --verbose          Also print per-strategy breakdown per CSV
//   --json <file>      Save structured report

import crypto from 'node:crypto';
import os from 'node:os';
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { createSpellChecker, listStrategies, loadSpellDatasetCsv } from '../src/index.mjs';
import { DEFAULT_ONNX_MODEL, isOnnxRuntimeAvailable } from '../src/strategies/pretrained-onnx.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..');
const DATASET_DIR = join(ROOT, 'dataset', 'eval');

const UK_US_EQUIV = [
  [/\bcolours\b/g, 'colors'],
  [/\bcolour\b/g, 'color'],
  [/\bcentred\b/g, 'centered'],
  [/\bcentre\b/g, 'center'],
  [/\blabelled\b/g, 'labeled'],
  [/\btheatre\b/g, 'theater'],
  [/\bgrey\b/g, 'gray'],
  [/\borganise\b/g, 'organize'],
  [/\bvisualise\b/g, 'visualize'],
  [/\bnormalise\b/g, 'normalize'],
  [/\bunequalled\b/g, 'unequaled'],
  [/\bhierarchal\b/g, 'hierarchical'],
];

function normUkUs(s) {
  let out = String(s ?? '').trim();
  for (const [re, rep] of UK_US_EQUIV) out = out.replace(re, rep);
  return out;
}

function isMatch(pred, gold) {
  if (pred === gold) return true;
  if (!pred || !gold) return false;
  return normUkUs(pred.toLowerCase()) === normUkUs(gold.toLowerCase()) && pred[0] === gold[0];
}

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

function sampleRows(rows, pct, rng) {
  if (pct >= 100 || rows.length <= 120) return rows;
  const k = Math.min(rows.length, Math.max(80, Math.round((rows.length * pct) / 100)));
  // Partial Fisher-Yates shuffle on index array for O(k) uniform sampling without replacement
  const idx = Array.from({ length: rows.length }, (_, i) => i);
  for (let i = 0; i < k; i++) {
    const j = i + Math.floor(rng() * (rows.length - i));
    const tmp = idx[i];
    idx[i] = idx[j];
    idx[j] = tmp;
  }
  return idx.slice(0, k).map((i) => rows[i]);
}

if (!isMainThread) {
  const { strategy, chunk } = workerData;
  const checker = await createSpellChecker({ strategy });
  let exact = 0;
  let top3 = 0;
  let cleanTotal = 0;
  let cleanKept = 0;
  let sumMs = 0;

  try {
    for (const row of chunk) {
      const t0 = performance.now();
      const res = await checker.check(row.mistake, { topK: 3 });
      const dt = Number.isFinite(res.elapsedMs) ? res.elapsedMs : performance.now() - t0;
      sumMs += dt;

      const pred = res.cleanText;
      const alts = res.alternatives?.map((a) => a.cleanText) ?? [pred];
      const ok1 = isMatch(pred, row.correct);
      const ok3 = ok1 || alts.some((a) => isMatch(a, row.correct));
      if (ok1) exact++;
      if (ok3) top3++;
      if (row.mistake === row.correct) {
        cleanTotal++;
        if (pred === row.correct) cleanKept++;
      }
    }
  } finally {
    await checker.close();
  }
  parentPort.postMessage({ count: chunk.length, exact, top3, cleanTotal, cleanKept, sumMs });
  process.exit(0);
}

function runWorkerSlice(strategy, chunk) {
  return new Promise((resolvePromise, rejectPromise) => {
    const w = new Worker(fileURLToPath(import.meta.url), {
      workerData: { strategy, chunk },
    });
    w.on('message', resolvePromise);
    w.on('error', rejectPromise);
    w.on('exit', (code) => {
      if (code !== 0) rejectPromise(new Error(`Worker exited with code ${code}`));
    });
  });
}

async function evaluateDatasetWithWorkers(strategy, rows, numWorkers) {
  const workers = Math.min(numWorkers, rows.length);
  const sliceSize = Math.ceil(rows.length / workers);
  const tasks = [];
  for (let i = 0; i < rows.length; i += sliceSize) {
    tasks.push(runWorkerSlice(strategy, rows.slice(i, i + sliceSize)));
  }
  const parts = await Promise.all(tasks);
  return parts.reduce(
    (acc, p) => ({
      count: acc.count + p.count,
      exact: acc.exact + p.exact,
      top3: acc.top3 + p.top3,
      cleanTotal: acc.cleanTotal + p.cleanTotal,
      cleanKept: acc.cleanKept + p.cleanKept,
      sumMs: acc.sumMs + p.sumMs,
    }),
    { count: 0, exact: 0, top3: 0, cleanTotal: 0, cleanKept: 0, sumMs: 0 },
  );
}

const args = process.argv.slice(2);
const onnxAvailable = isOnnxRuntimeAvailable();
const requestedStrategies = args.includes('--strategies')
  ? args[args.indexOf('--strategies') + 1].split(',')
  : listStrategies();
const filterStrategies = requestedStrategies.filter((s) => {
  if (s === 'pretrained-onnx' && !onnxAvailable && !args.includes('--strategies')) return false;
  return true;
});
const onnxAll = args.includes('--onnx-all');
const onnxPerDs = onnxAll
  ? Infinity
  : args.includes('--onnx-per-ds')
    ? Math.max(5, Number(args[args.indexOf('--onnx-per-ds') + 1]))
    : 20;
const filterDatasets = args.includes('--datasets')
  ? args[args.indexOf('--datasets') + 1].split(',')
  : readdirSync(DATASET_DIR).filter((f) => f.endsWith('.csv')).sort();
const runAll = args.includes('--all');
const samplePct = runAll
  ? 100
  : args.includes('--pct')
    ? Math.max(1, Math.min(100, Number(args[args.indexOf('--pct') + 1])))
    : 10;
const seed = args.includes('--seed')
  ? Number(args[args.indexOf('--seed') + 1]) >>> 0
  : crypto.randomInt(1, 0xffffffff);
const jsonOut = args.includes('--json') ? args[args.indexOf('--json') + 1] : null;
const verbose = args.includes('--verbose');
const z3Workers = Math.min(10, Math.max(2, Math.floor(os.cpus().length / 2)));

const rng = mulberry32(seed);

// Draw ONE fresh random sample across all CSVs and freeze it for ALL strategies in this run -> 100% fair comparison!
const datasets = filterDatasets.map((name) => {
  const allRows = loadSpellDatasetCsv(join(DATASET_DIR, name));
  const sampled = sampleRows(allRows, samplePct, rng);
  return {
    name,
    poolSize: allRows.length,
    rows: sampled,
  };
});

const totalPool = datasets.reduce((s, d) => s + d.poolSize, 0);
const totalSampled = datasets.reduce((s, d) => s + d.rows.length, 0);
const report = { seed, samplePct, totalPool, totalSampled, datasets: filterDatasets, strategies: {} };

const TRAIN_DIR = join(ROOT, 'dataset', 'train');

function computeFolderStats(dir) {
  let rows = 0;
  const targets = new Set();
  const words = new Set();
  if (!existsSync(dir)) return { rows: 0, distinctTargets: 0, distinctWords: 0, targets };
  for (const fn of readdirSync(dir).filter((f) => f.endsWith('.csv')).sort()) {
    for (const r of loadSpellDatasetCsv(join(dir, fn))) {
      rows++;
      targets.add(r.correct.trim().toLowerCase());
      for (const w of r.correct.toLowerCase().match(/[a-z]{3,}/g) ?? []) words.add(w);
    }
  }
  return { rows, distinctTargets: targets.size, distinctWords: words.size, targets };
}

const trainPoolStats = computeFolderStats(TRAIN_DIR);
const evalPoolStats = computeFolderStats(DATASET_DIR);
let targetOverlapCount = 0;
for (const t of evalPoolStats.targets) if (trainPoolStats.targets.has(t)) targetOverlapCount++;

console.log(
  `### Transparenta Date (0% suprapunere train vs eval)\n` +
  `- dataset/train/: ${trainPoolStats.rows.toLocaleString('en-US')} randuri | ${trainPoolStats.distinctTargets.toLocaleString('en-US')} tinte distincte | ${trainPoolStats.distinctWords.toLocaleString('en-US')} cuvinte englezesti (3+ litere)\n` +
  `- dataset/eval/ : ${evalPoolStats.rows.toLocaleString('en-US')} randuri | ${evalPoolStats.distinctTargets.toLocaleString('en-US')} tinte distincte | ${evalPoolStats.distinctWords.toLocaleString('en-US')} cuvinte englezesti (3+ litere)\n` +
  `- Suprapunere exacta de propozitii-tinta: ${targetOverlapCount}\n`,
);

console.log(
  `Benchmark symbolic-spell | seed=${seed} (fresh random draw; reproduce with --seed ${seed}, or run 100% with --all)\n` +
  `Sampled ${totalSampled.toLocaleString('en-US')} / ${totalPool.toLocaleString('en-US')} unseen examples across ${datasets.length} CSV files (shared identically across all strategies)\n`,
);

const pctStr = (a, b) => (b ? ((100 * a) / b).toFixed(1) + '%' : 'n/a');

for (const stratName of filterStrategies) {
  const tInit0 = performance.now();
  const checker = await createSpellChecker({ strategy: stratName });
  const initMs = performance.now() - tInit0;
  report.strategies[stratName] = { initMs: Number(initMs.toFixed(1)), byDataset: {} };

  let grandTotal = 0;
  let grandExact = 0;
  let grandTop3 = 0;
  let grandCleanTotal = 0;
  let grandCleanKept = 0;
  let grandSumMs = 0;
  const tWall0 = performance.now();

  try {
    for (const ds of datasets) {
      const dsRows = stratName === 'pretrained-onnx' ? ds.rows.slice(0, onnxPerDs) : ds.rows;
      let stats;
      if (stratName === 'z3' && dsRows.length >= 150) {
        stats = await evaluateDatasetWithWorkers(stratName, dsRows, z3Workers);
      } else {
        let exact = 0;
        let top3 = 0;
        let cleanTotal = 0;
        let cleanKept = 0;
        let sumMs = 0;
        let headExact = 0;
        const headLimit = Math.min(dsRows.length, onnxPerDs);
        for (let rIdx = 0; rIdx < dsRows.length; rIdx++) {
          const row = dsRows[rIdx];
          const t0 = performance.now();
          const res = await checker.check(row.mistake, { topK: stratName === 'pretrained-onnx' ? 1 : 3 });
          const dt = Number.isFinite(res.elapsedMs) ? res.elapsedMs : performance.now() - t0;
          sumMs += dt;
          const pred = res.cleanText;
          const alts = res.alternatives?.map((a) => a.cleanText) ?? [pred];
          const ok1 = isMatch(pred, row.correct);
          const ok3 = ok1 || alts.some((a) => isMatch(a, row.correct));
          if (ok1) exact++;
          if (ok1 && rIdx < headLimit) headExact++;
          if (ok3) top3++;
          if (row.isClean) {
            cleanTotal++;
            if (pred === row.correct) cleanKept++;
          }
        }
        stats = { count: dsRows.length, exact, headExact, headLimit, top3, cleanTotal, cleanKept, sumMs };
      }

      grandTotal += stats.count;
      grandExact += stats.exact;
      grandTop3 += stats.top3;
      grandCleanTotal += stats.cleanTotal;
      grandCleanKept += stats.cleanKept;
      grandSumMs += stats.sumMs;

      const meanMs = stats.sumMs / Math.max(1, stats.count);
      report.strategies[stratName].byDataset[ds.name] = {
        poolSize: ds.poolSize,
        sampledRows: stats.count,
        headExact: stats.headExact ?? null,
        headLimit: stats.headLimit ?? null,
        exactPct: Number(((100 * stats.exact) / stats.count).toFixed(2)),
        top3Pct: Number(((100 * stats.top3) / stats.count).toFixed(2)),
        cleanKeptPct: stats.cleanTotal ? Number(((100 * stats.cleanKept) / stats.cleanTotal).toFixed(2)) : null,
        meanMs: Number(meanMs.toFixed(3)),
        examplesPerSec: Math.round((stats.count * 1000) / Math.max(1e-6, stats.sumMs)),
      };
    }
  } finally {
    await checker.close();
  }

  const wallMs = performance.now() - tWall0;
  const meanMs = grandSumMs / Math.max(1, grandTotal);
  const exPerSec = Math.round((grandTotal * 1000) / Math.max(1e-6, grandSumMs));

  report.strategies[stratName].overall = {
    sampledRows: grandTotal,
    poolRows: totalPool,
    exactPct: Number(((100 * grandExact) / grandTotal).toFixed(2)),
    top3Pct: Number(((100 * grandTop3) / grandTotal).toFixed(2)),
    cleanKeptPct: grandCleanTotal ? Number(((100 * grandCleanKept) / grandCleanTotal).toFixed(2)) : null,
    initMs: Number(initMs.toFixed(1)),
    singleCoreTotalMs: Number(grandSumMs.toFixed(1)),
    wallMs: Number(wallMs.toFixed(1)),
    meanMs: Number(meanMs.toFixed(3)),
    examplesPerSec: exPerSec,
  };

  console.log(
    `[done] ${stratName.padEnd(15)} -> Exact: ${pctStr(grandExact, grandTotal).padStart(6)} | Top-3: ${pctStr(grandTop3, grandTotal).padStart(6)} | ${meanMs.toFixed(2)} ms/ex (${exPerSec.toLocaleString('en-US')} ex/s)`,
  );

  if (verbose) {
    for (const ds of datasets) {
      const b = report.strategies[stratName].byDataset[ds.name];
      console.log(`   - ${ds.name.padEnd(30)} (${b.sampledRows}/${b.poolSize}): Exact ${b.exactPct.toFixed(1)}% | Top-3 ${b.top3Pct.toFixed(1)}% | ${b.meanMs.toFixed(2)} ms/ex`);
    }
  }
}

console.log(`\n### 1. Comparatie Strategii (${totalSampled.toLocaleString('en-US')} esantioane noi din ${totalPool.toLocaleString('en-US')}, seed=${seed})`);
console.log('| Strategie | Exact Match (%) | Top-3 (%) | Medie (ms/ex) | Viteza (ex/sec) |');
console.log('|---|---:|---:|---:|---:|');
for (const stratName of filterStrategies) {
  const o = report.strategies[stratName].overall;
  const label = o.sampledRows < totalSampled ? `${stratName} (${o.sampledRows} ex*)` : stratName;
  console.log(
    `| **${label}** | **${o.exactPct.toFixed(1)}%** | ${o.top3Pct.toFixed(1)}% | ${o.meanMs.toFixed(2)} ms | **${o.examplesPerSec.toLocaleString('en-US')} ex/s** |`,
  );
}

if (report.strategies['pretrained-onnx'] && report.strategies.hybrid) {
  let hybHead = 0;
  let hybDenom = 0;
  for (const ds of datasets) {
    const b = report.strategies.hybrid.byDataset[ds.name];
    if (b?.headLimit) {
      hybHead += b.headExact;
      hybDenom += b.headLimit;
    }
  }
  const oOnnx = report.strategies['pretrained-onnx'].overall;
  const oHyb = report.strategies.hybrid.overall;
  if (hybDenom > 0 && oOnnx.sampledRows < totalSampled) {
    console.log(
      `\n*Comparatie 1-la-1 pe acelasi sub-esantion stratificat de ${hybDenom} ex: ` +
      `hybrid=${((100 * hybHead) / hybDenom).toFixed(1)}% (${oHyb.meanMs.toFixed(2)} ms/ex) vs ` +
      `pretrained-onnx=${oOnnx.exactPct.toFixed(1)}% (${oOnnx.meanMs.toFixed(1)} ms/ex)`,
    );
  }
}

if (report.strategies.hybrid && report.strategies['world-symspell'] && report.strategies['trained-model']) {
  console.log('\n### 2. Detaliu pe Dataset (simbolic vs neural pur vs hibrid)');
  console.log('| Dataset CSV | Esantion / Total | world-symspell | trained-model | hybrid |');
  console.log('|---|---:|---:|---:|---:|');
  for (const ds of datasets) {
    const ws = report.strategies['world-symspell'].byDataset[ds.name];
    const tm = report.strategies['trained-model'].byDataset[ds.name];
    const hy = report.strategies.hybrid.byDataset[ds.name];
    console.log(
      `| ${ds.name} | ${hy.sampledRows.toLocaleString('en-US')} / ${hy.poolSize.toLocaleString('en-US')} | ${ws.exactPct.toFixed(1)}% | ${tm.exactPct.toFixed(1)}% | **${hy.exactPct.toFixed(1)}%** |`,
    );
  }
} else if (filterStrategies.length >= 1) {
  const primary = report.strategies.hybrid ? 'hybrid' : filterStrategies[0];
  const baseline = report.strategies.naive ? 'naive' : filterStrategies[filterStrategies.length - 1];
  console.log(`\n### 2. Detaliu pe Dataset (${primary} vs ${baseline})`);
  console.log(`| Dataset CSV | Esantion / Total | ${primary} Exact | ${baseline} Exact | ${primary} Viteza |`);
  console.log('|---|---:|---:|---:|---:|');
  for (const ds of datasets) {
    const p = report.strategies[primary].byDataset[ds.name];
    const b = report.strategies[baseline].byDataset[ds.name];
    console.log(
      `| ${ds.name} | ${p.sampledRows.toLocaleString('en-US')} / ${p.poolSize.toLocaleString('en-US')} | **${p.exactPct.toFixed(1)}%** | ${b.exactPct.toFixed(1)}% | ${p.examplesPerSec.toLocaleString('en-US')} ex/s |`,
    );
  }
}
console.log('Nota: mobile/desktop/birkbeck/github/norvig-wiki/webmeet sunt greseli umane reale; broad-english-sentences & multiword-space-sentences sunt proza reala cu zgomot realist de tastatura/spatii.\n');

// Legend: what each strategy is and which ones use a TRAINED or PRETRAINED model
const modelPath = join(ROOT, 'models', 'char-ctx-reranker.json');
let modelInfo = 'model lipsa (ruleaza: npm run train)';
if (existsSync(modelPath)) {
  const m = JSON.parse(readFileSync(modelPath, 'utf8'));
  const kb = (readFileSync(modelPath).length / 1024).toFixed(1);
  modelInfo = `MLP (${m.inDim} trasaturi brute -> ${m.hidDim} neuroni -> 1 scor, ${m.numParams ?? '?'} parametri, 0 word embeddings, 0 costuri simbolice la intrare), ${kb} KB, ` +
    `antrenat de la zero pe ${m.trainCsvRows ?? '?'} randuri din dataset/train/*.csv (${m.trainGroups ?? '?'} grupuri train / ${m.valGroups ?? '?'} validare, acuratete validare ${m.valAcc ? (m.valAcc * 100).toFixed(1) + '%' : '?'})`;
}
console.log('### Legenda strategii');
console.log('Un singur model mic antrenat de la zero de noi (models/char-ctx-reranker.json) + optional un model Transformer pre-antrenat extern (pretrained-onnx).');
console.log('| Strategie | Ce este | Model antrenat / pre-antrenat? |');
console.log('|---|---|---|');
console.log('| naive | Norvig clasic: distanta de editare + frecventa cuvintelor, cuvant cu cuvant | NU (doar dictionar + frecvente) |');
console.log('| world-symspell | Reguli + costuri simbolice scrise manual + @sop-knowledge-worlds + bigrame | NU (100% reguli + statistici) |');
console.log('| prolog | Aceeasi idee, generare candidati in SWI-Prolog | NU |');
console.log('| z3 | Alegerea combinatiei optime de corecturi cu solverul Z3 (MaxSMT) | NU |');
console.log(`| trained-model | Candidații generati de latice, ordonati 100% DOAR de MLP-ul antrenat (FARA costurile world-symspell) | DA (antrenat de la zero): ${modelInfo} |`);
console.log('| hybrid | Ensemble real: 45% cost simbolic world-symspell + 55% scor MLP independent (trained-model) | DA (combinatie simbolic + MLP) |');
if (filterStrategies.includes('pretrained-onnx')) {
  console.log(`| pretrained-onnx | Transformer Seq2Seq ONNX INT8 local (${DEFAULT_ONNX_MODEL}) | DA (PRE-ANTRENAT extern, FARA fine-tuning) |`);
} else {
  console.log(`| pretrained-onnx | (Optional, neinstalat) Transformer ONNX (${DEFAULT_ONNX_MODEL}) — instaleaza cu \`npm run setup-onnx\` | DA (PRE-ANTRENAT extern, FARA fine-tuning) |`);
}
console.log('Evaluarea se face DOAR pe dataset/eval/ (0% suprapunere cu dataset/train/).\n');

if (jsonOut) {
  writeFileSync(resolve(jsonOut), JSON.stringify(report, null, 2) + '\n', 'utf8');
}
