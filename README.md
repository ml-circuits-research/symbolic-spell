# symbolic-spell

Zero-dependency Node.js spellchecking & text-normalisation library designed as **Stage 1** of the SOP Lang natural-language pipeline:

```text
raw utterance  ──►  symbolic-spell  ──►  formaliser (Prolog / Z3)  ──►  reasoning
```

---

## Dataset Structure (`dataset/train/` vs `dataset/eval/`)

All datasets are simple two-column RFC 4180 CSVs (`mistake,correct`), physically separated into **two strictly disjoint directories (0% overlap verified by `npm test`)**:

```text
dataset/
├── train/                          # ONLY used by `npm run train` (~6,430 sentence pairs)
│   ├── desktop-train.csv           # Real desktop keyboard sentences (Aalto 136M Keystrokes, CHI 2018)
│   ├── mobile-train.csv            # Real smartphone touchscreen sentences (Aalto Typing37k, CHI 2019)
│   └── multiword-and-domain-train.csv  # Cross-word space errors, domain typos & identical clean controls
└── eval/                           # ONLY used by `npm run bench` (20,420 unseen examples, >95% full sentences)
    ├── desktop-sentences.csv       # 8,855 real physical desktop keyboard sentences (varied lengths)
    ├── mobile-sentences.csv        # 7,930 real mobile touchscreen sentences (varied lengths)
    ├── multiword-space-sentences.csv   # 2,200 cross-word errors (glued words, space-in-middle, shifted spaces, stray `[` / `]`)
    ├── formaliser-cases.csv        # 96 cases extracted from z3-formaliser & prolog-formaliser
    ├── webmeet-utterances.csv      # 252 utterances extracted from webmeet-dataset
    ├── public-github-sentences.csv # 122 real GitHub commit & Holbrook sentences
    └── public-words-norvig-wiki.csv # 965 classic single-word benchmarks (Norvig 1 & 2 + Wikipedia + Aspell)
```

Raw downloads are cached in `.cache/raw-datasets/` via `npm run fetch-datasets` (re-splitting via `node tools/build-split-datasets.mjs` is fully idempotent).

---

## Benchmark & Strategy Comparison (7 Strategies)

Running `npm run bench` picks a **fresh random seed** on every run and evaluates **all strategies on the exact same randomly drawn subset** of `dataset/eval/` (10% of large CSVs by default; pass `--seed <N>` to reproduce or `--all` to run all 20,420 examples).

### 1. Overall Accuracy & Speed (`2,252` fresh samples from `20,420` unseen examples, `seed=3509619121`)

| Strategy | Exact Match (%) | Top-3 (%) | Mean (ms/ex) | Speed (ex/sec) |
|---|---:|---:|---:|---:|
| **`hybrid`** *(default)* | **80.4%** | **87.4%** | **0.90 ms** | **1,110 ex/s** |
| **`trained-model`** | **80.0%** | **87.4%** | **0.91 ms** | **1,105 ex/s** |
| **`world-symspell`** | **76.0%** | 85.2% | **0.96 ms** | **1,043 ex/s** |
| **`z3`** | 64.2% | 75.5% | 36.43 ms | 27 ex/s |
| **`naive`** | 62.9% | 69.6% | **0.10 ms** | **10,343 ex/s** |
| **`prolog`** | 56.4% | 64.3% | 2.60 ms | 384 ex/s |
| **`pretrained-onnx`** *(140 ex\*)* | 20.7% | 20.7% | 179.55 ms | 6 ex/s |

*\*1-to-1 on the exact same stratified 140-example subset: **`hybrid` = 76.4% (`0.90 ms/ex`)** vs **`pretrained-onnx` = 20.7% (`179.6 ms/ex`)**. Pretrained seq2seq GEC transformers alter phrasing, capitalization, punctuation, or repeat short fragments (`"copy the atble"` → `"Copy the atble atble atble."`), making them ~200× slower and far less reliable than our neuro-symbolic lattice.*

### 2. Per-Dataset Breakdown (`hybrid` vs `naive`)

| Dataset (`dataset/eval/`) | Sample / Total | `hybrid` Exact | `naive` Exact | `hybrid` Speed |
|---|---:|---:|---:|---:|
| `desktop-sentences.csv` | 886 / 8,855 | **81.6%** | 70.1% | 993 ex/s |
| `mobile-sentences.csv` | 793 / 7,930 | **81.8%** | 67.3% | 1,141 ex/s |
| `multiword-space-sentences.csv` | 220 / 2,200 | **66.4%** | 5.0% | 1,129 ex/s |
| `formaliser-cases.csv` | 96 / 96 | **92.7%** | 71.9% | 1,239 ex/s |
| `webmeet-utterances.csv` | 80 / 252 | **97.5%** | 75.0% | 1,720 ex/s |
| `public-github-sentences.csv` | 80 / 122 | **73.8%** | 68.8% | 931 ex/s |
| `public-words-norvig-wiki.csv` | 97 / 965 | 68.0% | **69.1%** | 2,669 ex/s |

### 3. Strategy Legend (Trained vs Pretrained vs Pure Symbolic)

`symbolic-spell` uses **one compact custom model trained from scratch** (`models/char-ctx-reranker.json`) plus an **optional external pretrained ONNX Transformer** (`pretrained-onnx`, no fine-tuning).

| Strategy | What it does | Trained / Pretrained model? |
|---|---|---|
| `naive` | Classic Norvig Damerau-Levenshtein + word frequency, isolated word-by-word | No (dictionary + counts only) |
| `world-symspell` | Candidate DAG lattice (edit / split / merge / shifted space / stray `[` / real-word) + `@sop-knowledge-worlds` + bigrams | No (rules + statistics) |
| `prolog` | Persistent SWI-Prolog candidate & split daemon + contextual scoring | No |
| `z3` | Z3 WASM `Optimize` MaxSMT solver over character-span lattices | No |
| `trained-model` | Same candidate lattice as `world-symspell`, ranked **only** by our custom MLP | **Yes (trained from scratch)**: `11.2 KB` MLP (`31 -> 24 -> 1`), trained solely on `dataset/train/*.csv` (`91.1%` val accuracy, 0% overlap with `eval/`) |
| `hybrid` | Combined score: 45% symbolic lattice cost + 55% our trained MLP score | **Yes** (same `models/char-ctx-reranker.json`) |
| `pretrained-onnx` | Local ONNX INT8 Transformer (`Xenova/t5-base-grammar-correction`) | **Yes (PRETRAINED externally, NO fine-tuning)** |

---

## Commands

```bash
# Download dictionaries (SCOWL + OpenSubtitles frequencies)
npm run setup

# Optional: install Transformers.js + ONNX runtime in .cache/onnx-runtime/ (keeps package.json dependency-free)
npm run setup-onnx

# Download & split real mobile/desktop/public datasets into dataset/train/ & dataset/eval/
npm run fetch-datasets

# Train models/char-ctx-reranker.json strictly on dataset/train/ (0% eval overlap)
npm run train

# Run unit, ONNX, & dataset-disjointness tests
npm test

# Run benchmark (fresh random sample every run; use --all for 100%, --seed N to reproduce)
npm run bench
npm run bench -- --all
```

---

## Programmatic & CLI Usage

```js
import { createSpellChecker, registerStrategy, regroundSopToRaw } from 'symbolic-spell';

const spell = await createSpellChecker({ strategy: 'hybrid' });
const res = await spell.check('the losing months should stando ut, so make theb ars below 7 teal', { topK: 2 });
console.log(res.cleanText);
// => "the losing months should stand out, so make the bars below 7 teal"
await spell.close();
```

```bash
# Single utterance
npx symbolic-spell "Please [put the chart on page 2"
# => Please put the chart on page 2

# Persistent streaming JSONL pipeline mode
npx symbolic-spell --batch --strategy hybrid < raw.jsonl > clean.jsonl
```
