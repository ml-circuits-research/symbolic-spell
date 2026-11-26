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
├── train/                          # ONLY used by `npm run train` (~6,767 sentence pairs)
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

## Benchmark & Strategy Comparison

Running `npm run bench` picks a **fresh random seed** on every run and evaluates **all 6 strategies on the exact same randomly drawn subset** of `dataset/eval/` (10% of large CSVs by default; pass `--seed <N>` to reproduce or `--all` to run all 20,420 examples).

### 1. Overall Accuracy & Speed (`2,252` fresh samples from `20,420` unseen examples, `seed=2540468073`)

| Strategy | Exact Match (%) | Top-3 (%) | Mean (ms/ex) | Speed (ex/sec) |
|---|---:|---:|---:|---:|
| **`hybrid`** *(default)* | **79.8%** | **87.2%** | **0.90 ms** | **1,108 ex/s** |
| **`trained-model`** | **79.3%** | **87.1%** | **0.89 ms** | **1,122 ex/s** |
| **`world-symspell`** | **74.7%** | 84.3% | **0.87 ms** | **1,145 ex/s** |
| **`z3`** | 64.4% | 76.5% | 34.22 ms | 29 ex/s |
| **`naive`** | 62.7% | 69.9% | **0.09 ms** | **10,694 ex/s** |
| **`prolog`** | 56.3% | 64.3% | 2.59 ms | 386 ex/s |

### 2. Per-Dataset Breakdown (`hybrid` vs `naive`)

| Dataset (`dataset/eval/`) | Sample / Total | `hybrid` Exact | `naive` Exact | `hybrid` Speed |
|---|---:|---:|---:|---:|
| `desktop-sentences.csv` | 886 / 8,855 | **81.5%** | 71.6% | 1,013 ex/s |
| `mobile-sentences.csv` | 793 / 7,930 | **78.9%** | 64.1% | 1,118 ex/s |
| `multiword-space-sentences.csv` | 220 / 2,200 | **65.9%** | 5.9% | 1,214 ex/s |
| `formaliser-cases.csv` | 96 / 96 | **94.8%** | 71.9% | 1,196 ex/s |
| `webmeet-utterances.csv` | 80 / 252 | **98.8%** | 81.3% | 1,629 ex/s |
| `public-github-sentences.csv` | 80 / 122 | **72.5%** | 63.8% | 825 ex/s |
| `public-words-norvig-wiki.csv` | 97 / 965 | **77.3%** | 74.2% | 2,352 ex/s |

### 3. Strategy Legend (Trained vs Pure Symbolic)

No pretrained model (ByT5, BERT, T5) and no fine-tuning is used. Only **one compact model trained from scratch** exists: `models/char-ctx-reranker.json` (`11.4 KB` MLP: `31 features -> 24 hidden ReLU -> 1 score`), trained strictly on `dataset/train/*.csv` (0% overlap with `dataset/eval/*.csv`).

| Strategy | What it does | Trained model? |
|---|---|---|
| `naive` | Classic Norvig Damerau-Levenshtein + word frequency, isolated word-by-word | No (dictionary + counts only) |
| `world-symspell` | Candidate DAG lattice (edit / split / merge / shifted space / stray bracket / real-word) + `@sop-knowledge-worlds` + bigrams | No (rules + statistics) |
| `prolog` | Persistent SWI-Prolog candidate & split daemon + contextual scoring | No |
| `z3` | Z3 WASM `Optimize` MaxSMT solver over character-span lattices | No |
| `trained-model` | Same candidate lattice as `world-symspell`, ranked **only** by the trained MLP | **Yes** (`models/char-ctx-reranker.json`, trained from scratch on `dataset/train/`) |
| `hybrid` | Combined score: 45% symbolic lattice cost + 55% trained MLP score | **Yes** (same `models/char-ctx-reranker.json`) |

---

## Commands

```bash
# Download dictionaries (SCOWL + OpenSubtitles frequencies)
npm run setup

# Download & split real mobile/desktop/public datasets into dataset/train/ & dataset/eval/
npm run fetch-datasets

# Train models/char-ctx-reranker.json strictly on dataset/train/ (0% eval overlap)
npm run train

# Run unit & dataset-disjointness tests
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
