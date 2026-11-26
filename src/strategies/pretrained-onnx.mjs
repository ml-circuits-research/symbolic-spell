// Strategy 7 (Optional): Pretrained Seq2Seq Transformer via `@huggingface/transformers` + ONNX Runtime INT8.
// Kept strictly optional so `symbolic-spell` retains zero mandatory npm dependencies.
// Install runtime via `npm run setup-onnx`; model weights (~240 MB INT8) are cached in `.cache/onnx-models/`.

import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
export const ROOT_DIR = resolve(HERE, '..', '..');
export const DEFAULT_ONNX_MODEL = 'Xenova/t5-base-grammar-correction';
export const DEFAULT_PROMPT_PREFIX = 'grammar: ';

export function isOnnxRuntimeAvailable() {
  return (
    existsSync(join(ROOT_DIR, 'node_modules', '@huggingface', 'transformers')) ||
    existsSync(join(ROOT_DIR, '.cache', 'onnx-runtime', 'node_modules', '@huggingface', 'transformers', 'dist', 'transformers.node.mjs'))
  );
}

async function loadTransformers() {
  try {
    return await import('@huggingface/transformers');
  } catch {
    const cachedEntry = join(
      ROOT_DIR,
      '.cache',
      'onnx-runtime',
      'node_modules',
      '@huggingface',
      'transformers',
      'dist',
      'transformers.node.mjs',
    );
    if (existsSync(cachedEntry)) {
      return await import(pathToFileURL(cachedEntry).href);
    }
    throw new Error(
      'Optional `@huggingface/transformers` runtime is not installed. Run `npm run setup-onnx` first.',
    );
  }
}

export async function createPretrainedOnnxStrategy({
  modelId = DEFAULT_ONNX_MODEL,
  dtype = 'q8',
  promptPrefix = DEFAULT_PROMPT_PREFIX,
  cacheDir = join(ROOT_DIR, '.cache', 'onnx-models'),
  maxNewTokens = 96,
} = {}) {
  const { env, pipeline } = await loadTransformers();
  env.cacheDir = cacheDir;

  const generator = await pipeline('text2text-generation', modelId, { dtype });

  async function check(text, { topK = 1 } = {}) {
    const t0 = performance.now();
    const rawText = String(text ?? '');
    if (!rawText.trim()) {
      return {
        ok: true,
        strategy: 'pretrained-onnx',
        modelId,
        rawText,
        text: rawText,
        cleanText: rawText,
        changed: false,
        confidence: 1,
        corrections: [],
        tokens: [],
        alternatives: [{ cleanText: rawText, confidence: 1 }],
        elapsedMs: performance.now() - t0,
      };
    }

    const out = await generator(`${promptPrefix}${rawText}`, {
      max_new_tokens: Math.min(128, Math.max(24, rawText.length + 24, maxNewTokens)),
      ...(topK > 1 ? { num_beams: Math.min(4, topK), num_return_sequences: Math.min(4, topK) } : {}),
    });

    const seqs = Array.isArray(out) ? out : [out];
    const cleanCandidates = [];
    for (const item of seqs) {
      let cleanText = String(item?.generated_text ?? rawText).trim();
      // Preserve absence of trailing period if input was a phrase/fragment and T5 added an artificial period
      if (!/[.?!]$/.test(rawText.trim()) && cleanText.endsWith('.') && rawText.trim().length > 0) {
        cleanText = cleanText.slice(0, -1);
      }
      if (!cleanCandidates.includes(cleanText)) cleanCandidates.push(cleanText);
    }

    const primary = cleanCandidates[0] ?? rawText;
    const elapsedMs = performance.now() - t0;
    const corrections = primary !== rawText
      ? [{ original: rawText, replacement: primary, start: 0, end: rawText.length, op: 'seq2seq', candidates: cleanCandidates }]
      : [];

    return {
      ok: true,
      strategy: 'pretrained-onnx',
      modelId,
      rawText,
      text: primary,
      cleanText: primary,
      changed: primary !== rawText,
      confidence: primary === rawText ? 0.95 : 0.85,
      corrections,
      tokens: [],
      alternatives: cleanCandidates.map((c, idx) => ({
        cleanText: c,
        confidence: idx === 0 ? 0.85 : Number((0.15 / Math.max(1, cleanCandidates.length - 1)).toFixed(3)),
      })),
      elapsedMs,
    };
  }

  return {
    name: 'pretrained-onnx',
    modelId,
    check,
    normalise: check,
    async close() {
      await generator.dispose?.();
    },
  };
}
