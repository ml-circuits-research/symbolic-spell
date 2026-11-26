# symbolic-spell

Zero-dependency Node.js spellchecking & text-normalisation library designed as **Stage 1** of the SOP Lang natural-language pipeline:

```text
raw utterance  ──►  symbolic-spell  ──►  formaliser (Prolog / Z3)  ──►  reasoning
```

---

## What Is Trained (and What Is Not)

To keep comparisons scientifically honest and reproducible:

- **One compact custom neural reranker trained from scratch**: [`models/char-ctx-reranker.json`](models/char-ctx-reranker.json) (`11.6 KB`).
  - **Architecture**: `31 raw features ──► 24 ReLU hidden units ──► 1 scalar score` + residual linear skip (**`824` learned parameters total**).
  - **Zero word embeddings & zero lexical memorization**: the network never sees raw words or strings; it only receives 31 bounded numerical features per candidate edge (`isDist1`, `isDist2`, `isTranspose`, `isDoubledOrUndoubled`, `isInsOrDel`, `isSub`, `isSplit`, `isMerge`, `isShiftSpace`, `isRealWord`, `isSpaceKeySub`, `keyAdj`, `vowelSwap`, `sameFirst`, `sameLast`, `sameSkeleton`, `charDice`, `logFreqNorm`, `isDomainWord`, `isHighFreq`, `isKnownMisspelling`, `logLeftBigram`, `logRightBigram`, `logTrigram`, `logPairBg`, etc.).
  - **Zero hand-tuned symbolic costs at input**: `trained-model` does **not** receive any `world-symspell` heuristic cost or warm-start prior (`usesSymbolicCost: false`, `usesWordEmbeddings: false`).
  - **Training set (`dataset/train/*.csv`)**: trained via [`tools/train-model.mjs`](tools/train-model.mjs) strictly on **`8,430` rows** (`4,053` distinct target sentences, `7,154` distinct lowercase words; `5,610` training groups / `991` internal validation groups, **`94.05%` validation accuracy**).
  - **Strict `0` sentence overlap**: verified automatically by `npm test` — **0** target sentences from `dataset/eval/` appear anywhere in `dataset/train/`.
- **One optional external pretrained Transformer**: `pretrained-onnx` runs [`Xenova/t5-base-grammar-correction`](https://huggingface.co/Xenova/t5-base-grammar-correction) (`ONNX INT8`) locally via `npm run setup-onnx`, with **zero fine-tuning**.
- **Purely symbolic / statistical baselines**: `naive`, `world-symspell`, `prolog`, and `z3` contain **no trained neural model**.

---

## Dataset Inventory (`dataset/train/` vs `dataset/eval/`)

All datasets are two-column RFC 4180 CSVs (`mistake,correct`) separated into strictly disjoint folders (`0` shared target sentences). Because human typing studies (*Aalto Typing37k* & *136M Keystrokes*) collect many typos over ~2,300 shared prompt sentences, we also integrate **Birkbeck** and **14,000 distinct English prose sentences** (WikiText-2 + Project Gutenberg) so `dataset/eval/` tests **`17,043` distinct English words (3+ chars)**.

### `dataset/train/` — Training Only (`8,442` rows, `4,054` distinct sentences, `7,089` distinct 3+ char words)

| File | Source / Type | Rows | Distinct Targets | Clean Controls |
|---|---|---:|---:|---:|
| `desktop-train.csv` | Real human physical keyboards (Aalto 136M, CHI'18) | 2,493 | 296 | 137 |
| `mobile-train.csv` | Real human touchscreens (Aalto Typing37k, CHI'19) | 2,196 | 298 | 159 |
| `broad-english-train.csv` | English prose (WikiText-2 / Gutenberg) + realistic noise | 2,000 | 2,000 | 216 |
| `multiword-and-domain-train.csv` | Cross-word spaces (`split`/`merge`/`shift`/`[`) & domain | 1,753 | 1,753 | 245 |

### `dataset/eval/` — Evaluation Only (`36,920` rows, `17,370` distinct targets, `17,043` distinct 3+ char words)

| File | Source / Type | Rows | Distinct Targets | Clean Controls |
|---|---|---:|---:|---:|
| `desktop-sentences.csv` | **Real** physical desktop keyboards (Aalto 136M, CHI'18) | 8,855 | 1,180 | 539 |
| `mobile-sentences.csv` | **Real** smartphone touchscreens (Aalto Typing37k, CHI'19) | 7,930 | 1,178 | 641 |
| `public-birkbeck-human.csv` | **Real** human misspellings (Birkbeck corpus) | 4,500 | 3,249 | 0 |
| `public-words-norvig-wiki.csv` | **Real** errors (Norvig 1 & 2, Wikipedia, GNU Aspell) | 965 | 763 | 0 |
| `webmeet-utterances.csv` | **Real** SOP domain utterances (`webmeet-dataset`) | 252 | 208 | 56 |
| `public-github-sentences.csv` | **Real** GitHub commit typos & Holbrook sentences | 122 | 122 | 35 |
| `formaliser-cases.csv` | SOP formaliser regression & entity-shield cases | 96 | 96 | 11 |
| `broad-english-sentences.csv` | Diverse WikiText-2 / Gutenberg prose (`15,335` words) + noise | 12,000 | 12,000 | 1,228 |
| `multiword-space-sentences.csv` | Cross-word spacebar/glue/split/shift errors | 2,200 | 1,001 | 0 |

---

## Benchmark & Strategy Comparison (7 Distinct Strategies)

`npm run bench` picks a **fresh random seed** on every run and evaluates **all strategies on the exact same randomly drawn subset** of `dataset/eval/` (10% of large CSVs by default; pass `--seed <N>` to reproduce or `--all` to run all `36,920` rows).

### 1. Overall Accuracy & Speed (`3,902` fresh samples from `36,920` unseen examples, `seed=1213777802`)

| Strategy | Exact Match (%) | Top-3 (%) | Mean (ms/ex) | Speed (ex/sec) |
|---|---:|---:|---:|---:|
| **`hybrid`** *(default)* | **82.2%** | **88.6%** | **1.02 ms** | **978 ex/s** |
| **`trained-model`** *(pure MLP)* | **81.4%** | **88.6%** | **1.02 ms** | **976 ex/s** |
| **`world-symspell`** *(pure symbolic)* | **77.8%** | 87.1% | **1.00 ms** | **1,000 ex/s** |
| **`z3`** | 68.4% | 79.9% | 40.26 ms | 25 ex/s |
| **`naive`** | 62.7% | 69.1% | **0.09 ms** | **10,858 ex/s** |
| **`prolog`** | 55.9% | 63.7% | 2.81 ms | 355 ex/s |
| **`pretrained-onnx`** *(180 ex\*)* | 27.8% | 27.8% | 216.28 ms | 5 ex/s |

*\*1-to-1 on the exact same stratified 180-example subset: **`hybrid` = 83.9% (`1.02 ms/ex`)** vs **`pretrained-onnx` = 27.8% (`216.3 ms/ex`)**. Pretrained seq2seq GEC transformers alter phrasing, capitalization, punctuation, or repeat short fragments (`"copy the atble"` → `"Copy the atble atble atble."`), making them ~212× slower and unsuitable for deterministic formaliser pipelines.*

### 2. Per-Dataset Breakdown (Pure Symbolic vs Pure Neural MLP vs True Ensemble)

| Dataset (`dataset/eval/`) | Sample / Total | `world-symspell` | `trained-model` | `hybrid` |
|---|---:|---:|---:|---:|
| `broad-english-sentences.csv` | 1,200 / 12,000 | 84.8% | 87.8% | **89.8%** |
| `desktop-sentences.csv` | 886 / 8,855 | 78.9% | **83.5%** | 83.3% |
| `mobile-sentences.csv` | 793 / 7,930 | 74.4% | 80.6% | **80.7%** |
| `multiword-space-sentences.csv` | 220 / 2,200 | 57.3% | 55.0% | **59.5%** |
| `public-birkbeck-human.csv` | 450 / 4,500 | 67.3% | 69.3% | **70.0%** |
| `public-words-norvig-wiki.csv` | 97 / 965 | 78.3% | **82.5%** | **82.5%** |
| `public-github-sentences.csv` | 80 / 122 | 67.5% | **73.8%** | 72.5% |
| `formaliser-cases.csv` | 96 / 96 | 93.8% | **94.8%** | **94.8%** |
| `webmeet-utterances.csv` | 80 / 252 | 97.5% | **100.0%** | 97.5% |

---

## Commands

```bash
# Download SCOWL dictionary & OpenSubtitles frequencies into .cache/spell/
npm run setup

# Optional: install Transformers.js + ONNX runtime in .cache/onnx-runtime/ (keeps package.json dependency-free)
npm run setup-onnx

# Download & build all train/ and eval/ datasets (including Birkbeck & 14k broad-vocab WikiText/Gutenberg sentences)
npm run fetch-datasets

# Train models/char-ctx-reranker.json strictly on dataset/train/*.csv (0% overlap with eval/)
npm run train

# Run unit, ONNX, 12k+ vocab coverage, & 0%-overlap tests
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
