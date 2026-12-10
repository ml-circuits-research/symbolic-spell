# symbolic-spell

Zero-dependency Node.js spellchecking and text-normalisation library built as **Stage 1** of the SOP Lang natural-language pipeline:

```text
raw utterance  ──►  symbolic-spell  ──►  formaliser (Prolog / Z3)  ──►  reasoning
```

It combines fast symbolic candidate lattices, keyboard/phonetic priors, cross-word spacing repair (`split`, `merge`, `shift_space`), Google Web 1T bigrams, an optional 824-parameter neural reranker (`11.6 KB`), logic/SMT backends (SWI-Prolog, Z3 WASM), and an optional local ONNX Transformer baseline — with **zero runtime dependencies** in [`package.json`](package.json).

---

## Quick Start

```bash
# Install Base Dictionary (SCOWL) + OpenSubtitles unigram & Web 1T bigram caches
npm run setup

# Run deterministic multi-strategy tests
npm test
```

### JavaScript API

```js
import { createSpellChecker, registerStrategy, regroundSopToRaw } from 'symbolic-spell';

const spell = await createSpellChecker({ strategy: 'hybrid' });
const res = await spell.check('the losing months should stando ut, so make theb ars below 7 teal', { topK: 2 });
console.log(res.cleanText);
// => "the losing months should stand out, so make the bars below 7 teal"
await spell.close();
```

### Browser build

Build the standalone ES module and its ZIP archive from the Node dictionary
cache and SOP knowledge worlds. Use a sibling `sop-knowledge-worlds` checkout
or point `SOP_KNOWLEDGE` at the checkout. The build also accepts
`--knowledge-dir`, `--resources-dir` and `--out-dir` after `--`.

```bash
npm ci
npm run setup
npm run build:browser
```

Serve `dist/browser/symbolic-spell.mjs` and `dist/browser/spell-assets.zip`
together over HTTP. The module fetches its sibling ZIP by default. To host the
archive elsewhere, pass a URL as `assets`.

```js
import { createSpellChecker, loadSpellAssets } from './symbolic-spell.mjs';

const assets = await loadSpellAssets(new URL('./spell-assets.zip', import.meta.url));
const spell = await createSpellChecker({ strategy: 'hybrid', assets });
const result = await spell.check('the losing months should stando ut', { topK: 2 });
console.log(result.cleanText, result.corrections, result.alternatives);
await spell.close();
```

Use `listStrategies()` to discover the four portable strategies
(`hybrid`, `world-symspell`, `trained-model`, `naive`). The browser checker
returns the same corrections, original-text token offsets and alternatives as
its Node counterpart when built with the same resources. It also exports the
alignment and SOP re-grounding helpers. Build-time assets include the learned
reranker, English dictionary and frequencies, SOP vocabulary and typo rules,
and available bigram and local context files. Any active `SOP_WORLDS` overlays
are folded into the built vocabulary. Initialise and reuse a checker for
multiple messages. The module runs on the page or in a module worker and
continues to check locally once the archive has loaded.

### CLI

```bash
# Single utterance
npx symbolic-spell "Please [put the chart on page 2"
# => Please put the chart on page 2

# Persistent streaming JSONL pipeline mode
npx symbolic-spell --batch --strategy hybrid < raw.jsonl > clean.jsonl
```

---

## Strategies

All 7 strategies share a unified API (`createSpellChecker({ strategy })`), allowing controlled 1-to-1 comparison between symbolic rules, classical logic/SMT solvers, our tiny trained MLP reranker, and pretrained neural Transformers:

| Strategy | Paradigm | How It Works |
|---|---|---|
| **`naive`** | Isolated statistical | Classic Norvig Damerau-Levenshtein (edit distance <= 2) + word frequencies; checks one token at a time with no context or space fixes. |
| **`world-symspell`** | Pure symbolic + N-gram | Lattice with hand-tuned edit costs, cross-word `split`/`merge`/`shift_space`, QWERTY adjacency, metaphone skeletons, Google Web 1T bigrams, and `@sop-knowledge-worlds`. |
| **`prolog`** | Logic (SWI-Prolog) | Persistent SWI-Prolog subprocess generating candidate edits/splits paired with contextual frequency scoring. |
| **`z3`** | SMT (Z3 WASM) | Z3 `Optimize` MaxSMT solver choosing the globally optimal sequence of edits across pruned ambiguous spans. |
| **`trained-model`** | Pure small MLP (`11.6 KB`) | Reranks candidate lattice paths using **only** our 824-parameter MLP (`31` structural/statistical features; zero word embeddings, zero symbolic cost input). |
| **`hybrid`** *(default)* | Neuro-symbolic ensemble | Combines **45%** `world-symspell` symbolic cost with **55%** independent `trained-model` neural negative log-likelihood (`-ln P`). |
| **`pretrained-onnx`** *(optional)* | Pretrained Transformer | Local [`Xenova/t5-base-grammar-correction`](https://huggingface.co/Xenova/t5-base-grammar-correction) (`ONNX INT8`) installed via `npm run setup-onnx`; zero fine-tuning. |

---

## Public External Benchmarks

To benchmark `symbolic-spell` fairly outside our own datasets, [`eval/external-benchmarks.mjs`](eval/external-benchmarks.mjs) (`npm run bench:external`) downloads and runs all 7 strategies on **unmodified public benchmarks** that have verified published scores in the literature. Exact train-sentence overlap against `BEA-60K`, `JFLEG`, and `BEA-4660` is **`0` sentences**.

### 1. Contextual Sentence Benchmarks (NeuSpell EMNLP 2020 Protocol)

Following [*NeuSpell: A Neural Spelling Correction Toolkit*](https://arxiv.org/abs/2010.11085) (Jayanthi, Pruthi & Neubig, EMNLP 2020), each cell reports **`Acc / WCR`**:
- **Acc** *(Word Accuracy %)*: fraction of all tokens matching the clean reference.
- **WCR** *(Word Correction Rate %)*: fraction of **actual misspelled tokens** fixed to the exact case-sensitive target (`incorr2corr / total_errors`, NeuSpell's headline metric).

| System / Strategy | BEA-60K (63,044) | JFLEG (1,601) | BEA-4660 (4,660) | BEA-60K ms/sent |
|---|---:|---:|---:|---:|
| **GNU Aspell** *(published, CPU)* | 68.0% / 48.7% | 73.1% / 55.6% | 68.5% / 10.1% | 7.3 ms |
| **JamSpell** *(published, CPU)* | 97.2% / 68.9% | 98.3% / 74.5% | 98.5% / 72.9% | 2.6 ms |
| **NeuSpell SC-LSTM** *(450 MB, GPU)* | 96.0% / 76.7% | 97.6% / 81.1% | 97.3% / 86.6% | 2.8 ms |
| **NeuSpell BERT** *(740 MB, GPU)* | 93.4% / 79.1% | 97.9% / 85.0% | 98.4% / 92.5% | 7.1 ms |
| **NeuSpell SC-LSTM + ELMo** *(840 MB, GPU)* | 96.5% / 79.8% | 97.8% / 85.0% | 98.2% / 91.9% | 15.8 ms |
| **`hybrid`** *(symbolic + 11.6 KB MLP, CPU)* | **94.8% / 66.2%** | **97.8% / 70.1%** | **96.2% / 72.2%** | **1.47 ms** |
| **`trained-model`** *(11.6 KB MLP only, CPU)* | **95.3% / 66.4%** | 97.8% / 69.8% | 96.6% / 71.7% | **1.46 ms** |
| **`world-symspell`** *(pure symbolic, CPU)* | 92.7% / 61.8% | 96.2% / 67.0% | 96.1% / 66.4% | **1.40 ms** |
| **`naive`** *(CPU)* | 97.0% / 62.7% | 97.9% / 66.6% | 97.1% / 31.5% | **0.10 ms** |
| **`prolog`** *(CPU)* | 96.7% / 57.2% | 97.6% / 62.5% | 96.8% / 24.1% | 4.31 ms |
| **`z3`** *(2,000 ex on BEA-60K\*, CPU)* | 84.6% / 49.3% | 87.2% / 52.7% | 76.6% / 32.1% | 26.07 ms |
| **`pretrained-onnx`** *(150 ex\*, CPU)* | 36.0% / 25.1% | 35.8% / 32.8% | 27.0% / 29.7% | 275.54 ms |

*Notes:*
- *Published NeuSpell baselines use a GeForce RTX 2080 Ti GPU (`450–840 MB` checkpoints trained on 1.6M One-Billion-Word sentences), while Aspell, JamSpell, and all `symbolic-spell` strategies run on **CPU**.*
- *On the ambiguous real-word benchmark **`BEA-4660`** (`whitch -> witch/which`), **`hybrid` reaches `72.2%` WCR**, outperforming GNU Aspell (`10.1%`), `naive` (`31.5%`), and pure `world-symspell` (`66.4%`), and matching JamSpell (`72.9%`) at `2.78 ms/sent` using an `11.6 KB` reranker.*
- *1-to-1 on the exact 150-sentence slices used for **`pretrained-onnx`**: **`hybrid`** achieves `73.0%` WCR on BEA-60K (`1.36 ms`), `73.1%` on JFLEG (`1.62 ms`), and `69.7%` on BEA-4660 (`2.42 ms`). Pretrained GEC seq2seq models paraphrase/re-punctuate tokens, dropping token-aligned accuracy to `27%–36%`.*

### 2. Isolated-Word Benchmarks (Norvig & GNU Aspell Test Kernel)

Evaluated case-insensitively on raw single words (no sentence context): [*Peter Norvig's `spell-testset1` / `spell-testset2`*](https://norvig.com/spell-correct.html) and [*GNU Aspell `batch0.tab`*](http://aspell.net/test/cur/). Scores below report **Top-1 exact accuracy (%)**.

| System / Strategy | Norvig Set 1 (270) | Norvig Set 2 (400) | Aspell batch0 (547) | Mean ms/word |
|---|---:|---:|---:|---:|
| **Norvig (21-line Python)** *(published)* | 75.0% | 68.0% | — | — |
| **GNU Aspell 0.60.8 Normal** *(published, 499 ex\*)* | — | — | 58.7% | — |
| **Hunspell 1.7** *(published, 499 ex\*)* | — | — | 56.7% | — |
| **Ispell 3.4.00** *(published, 499 ex\*)* | — | — | 39.5% | — |
| **`hybrid`** *(Top-5: 90.0% / 86.5% / 68.6%)* | **81.5%** | **72.8%** | **55.8%** | **0.92 ms** |
| **`trained-model`** *(Top-5: 90.0% / 86.0% / 68.6%)* | 81.1% | 72.5% | 54.7% | 0.93 ms |
| **`world-symspell`** *(Top-5: 90.0% / 86.0% / 68.2%)* | 80.4% | 70.3% | 53.8% | 0.83 ms |
| **`naive`** *(Top-5: 87.0% / 81.8% / 62.7%)* | 75.6% | 70.0% | 50.1% | **0.38 ms** |
| **`z3`** *(Top-5: 86.3% / 83.8% / 65.5%)* | 67.8% | 64.8% | 47.5% | 33.90 ms |
| **`prolog`** *(Top-5: 70.0% / 69.8% / 44.8%)* | 59.3% | 59.0% | 35.1% | 1.21 ms |
| **`pretrained-onnx`** | 3.7% | 4.5% | 2.7% | 163.54 ms |

*\*`aspell.net/test/cur/` filters `batch0.tab` down to 499 pairs present across all compared dictionaries (GNU Aspell Top-5 is `82.6%`; Hunspell 1.7 Top-5 is `78.4%`); all `symbolic-spell` rows are evaluated unfiltered on all 547 pairs.*

---

## Internal Evaluation Suite (`dataset/eval/`)

External benchmarks mostly test isolated single words or space-separated GEC tokens. To also measure **touchscreen thumb typos, desktop key-rollover, spacebar split/merge/shift errors, clean-sentence preservation, and SOP formaliser entities**, [`eval/benchmark.mjs`](eval/benchmark.mjs) (`npm run bench`) evaluates all strategies on a fresh random draw from our unseen `36,920`-row `dataset/eval/` pool (`0` target overlap with `dataset/train/`).

### Overall Accuracy & Speed (`3,902` unseen samples, `seed=1213777802`)

| Strategy | Exact Match (%) | Top-3 (%) | Mean (ms/ex) | Speed (ex/sec) |
|---|---:|---:|---:|---:|
| **`hybrid`** *(default)* | **82.2%** | **88.6%** | **1.02 ms** | **978 ex/s** |
| **`trained-model`** *(pure MLP)* | **81.4%** | **88.6%** | **1.02 ms** | **976 ex/s** |
| **`world-symspell`** *(pure symbolic)* | **77.8%** | 87.1% | **1.00 ms** | **1,000 ex/s** |
| **`z3`** | 68.4% | 79.9% | 40.26 ms | 25 ex/s |
| **`naive`** | 62.7% | 69.1% | **0.09 ms** | **10,858 ex/s** |
| **`prolog`** | 55.9% | 63.7% | 2.81 ms | 355 ex/s |
| **`pretrained-onnx`** *(180 ex\*)* | 27.8% | 27.8% | 216.28 ms | 5 ex/s |

*\*1-to-1 on the exact same stratified 180-example subset: **`hybrid` = 83.9% (`1.02 ms/ex`)** vs **`pretrained-onnx` = 27.8% (`216.3 ms/ex`)**. Seq2seq GEC transformers alter capitalization/punctuation or repeat fragments (`"copy the atble"` → `"Copy the atble atble atble."`), breaking downstream formaliser grounding.*

### Per-Dataset Breakdown (`world-symspell` vs `trained-model` vs `hybrid`)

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

## Datasets (`dataset/train/` vs `dataset/eval/`)

All internal datasets are two-column CSVs (`mistake,correct`) split strictly into two disjoint folders (`0` shared target sentences, automatically asserted by `npm test`):

- **Real human typing & misspelling corpora**: desktop keystrokes (*Aalto 136M Keystrokes, CHI'18*), mobile touchscreens (*Aalto Typing37k, CHI'19*), *Birkbeck `missp.dat`*, *Norvig / Wikipedia / GNU Aspell*, *GitHub / Holbrook*, plus real SOP/WebMeet domain utterances.
- **Broad English vocabulary expansion**: because Aalto typing studies reuse ~2,300 prompt sentences across typists, we complement them with `14,000` distinct WikiText-2 / Project Gutenberg prose sentences with realistic typo/spacing noise (`2,000` train, `12,000` eval), raising evaluation coverage to **`17,043` distinct English words (3+ chars)**.

### `dataset/train/` — Training Only (`8,442` rows, `4,054` distinct targets, `7,089` distinct 3+ char words)

| File | Source / Type | Rows | Distinct Targets | Clean Controls |
|---|---|---:|---:|---:|
| `desktop-train.csv` | Real human desktop keyboards (Aalto 136M) | 2,493 | 296 | 137 |
| `mobile-train.csv` | Real human touchscreens (Aalto Typing37k) | 2,196 | 298 | 159 |
| `broad-english-train.csv` | WikiText-2 / Gutenberg prose + synthetic typo noise | 2,000 | 2,000 | 216 |
| `multiword-and-domain-train.csv` | Cross-word spacebar (`split`/`merge`/`shift`) + domain | 1,753 | 1,753 | 245 |
| `generated-sop-typos.csv` | Typos in SOP-domain messages generated by GLM 5.3 (2026-11-28), corrected by Mistral Large 4; moved here from webmeet-dataset's syntactic layer | 267 | 267 | 0 |

### `dataset/eval/` — Evaluation Only (`36,920` rows, `17,370` distinct targets, `17,043` distinct 3+ char words)

| File | Source / Type | Rows | Distinct Targets | Clean Controls |
|---|---|---:|---:|---:|
| `desktop-sentences.csv` | **Real** desktop keyboards (Aalto 136M) | 8,855 | 1,180 | 539 |
| `mobile-sentences.csv` | **Real** smartphone touchscreens (Aalto Typing37k) | 7,930 | 1,178 | 641 |
| `public-birkbeck-human.csv` | **Real** human misspellings (Birkbeck corpus) | 4,500 | 3,249 | 0 |
| `public-words-norvig-wiki.csv` | **Real** errors (Norvig 1 & 2, Wikipedia, Aspell) | 965 | 763 | 0 |
| `webmeet-utterances.csv` | **Real** SOP domain utterances (`webmeet-dataset`) | 252 | 208 | 56 |
| `public-github-sentences.csv` | **Real** GitHub commit typos & Holbrook sentences | 122 | 122 | 35 |
| `formaliser-cases.csv` | SOP formaliser regression & entity-shield cases | 96 | 96 | 11 |
| `broad-english-sentences.csv` | WikiText-2 / Gutenberg prose (`15,335` words) + noise | 12,000 | 12,000 | 1,228 |
| `multiword-space-sentences.csv` | Cross-word spacebar/glue/split/shift errors | 2,200 | 1,001 | 0 |

---

## How the Trained Reranker Works

Only one compact custom model exists in the repository: [`models/char-ctx-reranker.json`](models/char-ctx-reranker.json) (`11.6 KB`). Pure symbolic baselines (`naive`, `world-symspell`, `prolog`, `z3`) use no neural network, and `pretrained-onnx` uses an external unmodified Hugging Face checkpoint.

- **Architecture (`824` parameters total)**: a 2-layer MLP with a linear skip connection (`31 inputs -> 24 ReLU hidden units -> 1 scalar score`), trained with listwise softmax cross-entropy over competing candidate edges generated by the spelling lattice (`tools/train-model.mjs`).
- **What it sees (no memorization)**: the network never sees raw words, character tokens, or word embeddings, and receives **zero** `world-symspell` heuristic costs (`usesSymbolicCost: false`, `usesWordEmbeddings: false`). Every candidate edge is described purely by `31` bounded numerical features:
  1. *Edit geometry & length*: edit distance (`1` / `2`), transpose, double/undouble, insertion/deletion, substitution, cross-word `split` / `merge` / `shift_space`, space-key confusion, word length, length difference, character Dice similarity.
  2. *Keyboard & phonetic cues*: QWERTY key adjacency, vowel swap, matching first/last character, matching metaphone skeleton, known-misspelling indicator.
  3. *Statistical & context fit*: normalized unigram log-frequency, Google Web 1T left-bigram / right-bigram / trigram / split-pair log-probabilities, attested-raw guard, and domain/high-frequency flags.
- **Exact training split**: trained from scratch exclusively on `dataset/train/*.csv` (`8,430` parsed training rows covering `4,053` target sentences and `7,154` lowercase words), yielding **`5,610` training candidate groups** and **`991` validation groups** (**`94.05%` validation accuracy**). It never touches `dataset/eval/` or any external benchmark.
- **How `hybrid` combines it**: during decoding, `hybrid` scores every candidate edge as `0.45 * symbolicCost + 0.55 * neuralNll`, where `neuralNll` is the negative log-probability from the softmax over the MLP's candidate scores.

---

## Commands

```bash
# Download SCOWL lexicon, OpenSubtitles frequencies & Web 1T bigrams into .cache/spell/
npm run setup

# Optional: install Transformers.js + ONNX runtime in .cache/onnx-runtime/
npm run setup-onnx

# Rebuild split train/eval datasets (cached raw downloads in .cache/raw-datasets/)
npm run fetch-datasets

# Train models/char-ctx-reranker.json strictly on dataset/train/*.csv
npm run train

# Run unit, ONNX, 12k+ vocab coverage, and 0%-overlap tests
npm test

# Benchmark on internal dataset/eval/ (fresh random sample; --all for 100%)
npm run bench

# Benchmark all 7 strategies on unmodified public benchmarks (Norvig, Aspell, BEA-60K, JFLEG, BEA-4660)
npm run bench:external
```
