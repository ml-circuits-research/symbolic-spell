#!/usr/bin/env node
// Standalone & JSONL-batch CLI for symbolic-spell:
//   node bin/spell.mjs [--strategy hybrid] [--top 2] [--json] "copy the atble"
//   node bin/spell.mjs --batch [--strategy hybrid] < inputs.jsonl > outputs.jsonl

import { once } from 'node:events';
import { readFileSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { createSpellChecker, listStrategies } from '../src/index.mjs';

const args = process.argv.slice(2);
const opts = {
  strategy: 'hybrid',
  topK: 2,
  json: false,
  batch: false,
  knowledgeDir: undefined,
};
const positionals = [];

for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === '--') {
    positionals.push(...args.slice(i + 1));
    break;
  }
  if (a === '--strategy' || a === '-s') opts.strategy = args[++i] ?? 'hybrid';
  else if (a === '--top' || a === '-k') opts.topK = Number(args[++i] ?? 2);
  else if (a === '--knowledge') opts.knowledgeDir = args[++i];
  else if (a === '--json') opts.json = true;
  else if (a === '--batch') opts.batch = true;
  else if (a === '--list-strategies') {
    console.log(listStrategies().join('\n'));
    process.exit(0);
  } else if (a === '--help' || a === '-h') {
    console.log(
      `Usage: node bin/spell.mjs [--strategy <${listStrategies().join('|')}>] [--top K] [--json] "<text>"\n` +
      `       node bin/spell.mjs --batch [--strategy <name>] < inputs.jsonl`,
    );
    process.exit(0);
  } else {
    positionals.push(a);
  }
}

const checker = await createSpellChecker({
  strategy: opts.strategy,
  ...(opts.knowledgeDir ? { knowledgeDir: opts.knowledgeDir } : {}),
});

try {
  if (opts.batch) {
    const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
    for await (const line of rl) {
      if (!line.trim()) continue;
      let out;
      try {
        const rec = JSON.parse(line);
        if (!rec || typeof rec.text !== 'string') throw new Error('Expected {"text":"..."}');
        const res = await checker.check(rec.text, { topK: opts.topK });
        out = {
          strategy: res.strategy,
          rawText: res.rawText,
          text: res.cleanText,
          changed: res.changed,
          confidence: res.confidence,
          ambiguous: Boolean(res.ambiguous),
          alternatives: res.alternatives?.map((a) => a.cleanText) ?? [res.cleanText],
          corrections: res.corrections,
        };
      } catch (err) {
        out = { ok: false, error: err.message };
      }
      if (!process.stdout.write(JSON.stringify(out) + '\n')) {
        await once(process.stdout, 'drain');
      }
    }
  } else {
    const input = positionals.length > 0 ? positionals.join(' ') : readFileSync(0, 'utf8');
    const res = await checker.check(input, { topK: opts.topK });
    if (opts.json) {
      console.log(JSON.stringify(res, null, 2));
    } else {
      process.stdout.write(res.cleanText);
      if (!res.cleanText.endsWith('\n') && process.stdout.isTTY) process.stdout.write('\n');
    }
  }
} finally {
  await checker.close();
}
