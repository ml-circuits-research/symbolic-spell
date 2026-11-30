import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readdirSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  createSpellChecker,
  listStrategies,
  registerStrategy,
  damerauLevenshtein,
  isProductiveMorphology,
  loadSpellDatasetCsv,
  regroundSopToRaw,
  originalEvidence,
} from '../src/index.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..');

test('damerauLevenshtein & productive morphology shield work accurately', () => {
  assert.equal(damerauLevenshtein('atble', 'table'), 1);
  assert.equal(damerauLevenshtein('rtee', 'tree'), 1);
  assert.equal(damerauLevenshtein('beeside', 'beside'), 1);
  assert.equal(damerauLevenshtein('somothly', 'smoothly'), 1);

  const base = new Set(['hat', 'letter', 'tint', 'label', 'colour']);
  assert.equal(isProductiveMorphology('hatless', (w) => base.has(w)), true);
  assert.equal(isProductiveMorphology('unletter', (w) => base.has(w)), true);
  assert.equal(isProductiveMorphology('retint', (w) => base.has(w)), true);
  assert.equal(isProductiveMorphology('relabel', (w) => base.has(w)), true);
  assert.equal(isProductiveMorphology('relabelled', (w) => base.has(w)), false);
  assert.equal(isProductiveMorphology('zzzblarg', (w) => base.has(w)), false);
});

test('all CSV datasets in dataset/train/ and dataset/eval/ parse cleanly with 0% overlap and broad vocab', () => {
  const trainTargets = new Set();
  const trainFiles = readdirSync(join(ROOT, 'dataset', 'train')).filter((f) => f.endsWith('.csv')).sort();
  assert.ok(trainFiles.length >= 3);
  for (const name of trainFiles) {
    const rows = loadSpellDatasetCsv(join(ROOT, 'dataset', 'train', name));
    assert.ok(rows.length >= 200, `Expected >= 200 rows in train/${name}, got ${rows.length}`);
    for (const r of rows) {
      assert.ok(r.mistake.length > 0 && r.correct.length > 0);
      trainTargets.add(r.correct.trim().toLowerCase());
    }
  }

  const evalWords = new Set();
  const evalFiles = readdirSync(join(ROOT, 'dataset', 'eval')).filter((f) => f.endsWith('.csv')).sort();
  assert.ok(evalFiles.length >= 7);
  for (const name of evalFiles) {
    const rows = loadSpellDatasetCsv(join(ROOT, 'dataset', 'eval', name));
    assert.ok(rows.length >= 50, `Expected >= 50 rows in eval/${name}, got ${rows.length}`);
    for (const r of rows) {
      assert.ok(r.mistake.length > 0 && r.correct.length > 0);
      assert.equal(trainTargets.has(r.correct.trim().toLowerCase()), false, `Target overlap found in ${name}: ${r.correct}`);
      for (const w of r.correct.toLowerCase().match(/[a-z]{3,}/g) ?? []) evalWords.add(w);
    }
  }
  assert.ok(evalWords.size >= 12000, `Expected >= 12000 distinct English words in eval/, got ${evalWords.size}`);
});

test('custom pluggable strategies can be registered dynamically', async () => {
  assert.deepEqual(
    listStrategies().sort(),
    ['hybrid', 'naive', 'pretrained-onnx', 'prolog', 'trained-model', 'world-symspell', 'z3'],
  );
  registerStrategy('echo-custom', async () => ({
    name: 'echo-custom',
    async check(text) {
      return { ok: true, strategy: 'echo-custom', rawText: text, text, cleanText: text, changed: false, corrections: [], tokens: [] };
    },
    async close() {},
  }));
  const custom = await createSpellChecker({ strategy: 'echo-custom' });
  const res = await custom.check('hello');
  assert.equal(res.cleanText, 'hello');
  await custom.close();
});

test('hybrid & world-symspell strategies solve all 6 pipeline noise types + Hard Entity Shield', async () => {
  const checker = await createSpellChecker({ strategy: 'hybrid' });
  try {
    const cases = [
      ['copy the atble', 'copy the table'],
      ['a small rtee', 'a small tree'],
      ['selct the word "intro" in the Introduction heading', 'select the word "intro" in the Introduction heading'],
      ['2024 beeside 2023', '2024 beside 2023'],
      ['a drop shadow onte sail onthe boat', 'a drop shadow on the sail on the boat'],
      ['the losing months should stando ut, so make theb ars below 7 teal', 'the losing months should stand out, so make the bars below 7 teal'],
      ['bar ch art', 'bar chart'],
      ['Please move the block too the left.', 'Please move the block to the left.'],
      ['Please dray the red rectangle.', 'Please draw the red rectangle.'],
      ['bodl the Pack label and ink the words navy', 'bold the Pack label and ink the words navy'],
      ['quicko ne: relabel shape n4 to Maybe, because it looks clugtered', 'quick one: relabel shape n4 to Maybe, because it looks cluttered'],
      ['I amcolour blind, what colour isshape n1?', 'I am colour blind, what colour is shape n1?'],
      ['It was the best conversation we had ina long time.', 'It was the best conversation we had in a long time.'],
      ['Take them one a t a time.', 'Take them one at a time.'],
      ['Please [put the chart on page 2]', 'Please [put the chart on page 2]'],
      ['Please [put the chart on page 2', 'Please put the chart on page 2'],
      ['The Jets will try to control the clock againstbthe Rams.', 'The Jets will try to control the clock against the Rams.'],
      ['Does Dan know about Julia changi g groups?', 'Does Dan know about Julia changing groups?'],
      ['Itried that to no avail.', 'I tried that to no avail.'],
      ['The delegation is to vist a metal works.', 'The delegation is to visit a metal works.'],
      ['Thanks for keeping your eyes out ther on our stuff!', 'Thanks for keeping your eyes out there on our stuff!'],
      ['They are concerned about the intercompany matchup downfield.', 'They are concerned about the intercompany matchup downfield.'],
      ['We need to bring themalong slowly.', 'We need to bring them along slowly.'],
      ['Seeclient Help for more information.', 'See client Help for more information.'],
      ['Never mi d, I already deleted it.', 'Never mind, I already deleted it.'],
      ['The auction this yearvis hosted by EGS.', 'The auction this year is hosted by EGS.'],
      ['Samantha would needaround-the-clock care.', 'Samantha would need around-the-clock care.'],
      ['Mr.Rao, go to Washington.', 'Mr.Rao, go to Washington.'],
      ['Our politicians are rising to he occasion.', 'Our politicians are rising to the occasion.'],
      ['How many fishs are there?', 'How many fish are there?'],
      ['stop setting babys to face', 'stop setting babies to face'],
      // Hard Entity & Productive Morphology Shields (must stay 100% untouched!)
      ['place Sri above the starbucks block', 'place Sri above the starbucks block'],
      ['move n1 to 260,180 on 2026-12-07 at 15:00 UTC', 'move n1 to 260,180 on 2026-12-07 at 15:00 UTC'],
      ['Reposition the hatless woman. Set Calibri at 36 points. That is enough thx. Actually nvm.', 'Reposition the hatless woman. Set Calibri at 36 points. That is enough thx. Actually nvm.'],
      ['unletter the old sign before relabeling it', 'unletter the old sign before relabeling it'],
      ['retint part Intro 2 to Second and drop the height to 400', 'retint part Intro 2 to Second and drop the height to 400'],
      ['freshen the haeding at Intro, name Mian, level 2, justify', 'freshen the heading at Intro, name Mian, level 2, justify'],
      ['waht do pengiuns eat on Mras?', 'what do penguins eat on Mars?'],
      ['tell me abotu venuss and Venuss', 'tell me about venus and Venus'],
      ['wich countries boder Rmania and wich are landlokced?', 'which countries border Romania and which are landlocked?'],
    ];

    for (const [raw, expected] of cases) {
      const res = await checker.check(raw, { topK: 2 });
      assert.equal(res.ok, true);
      assert.equal(res.cleanText, expected, `Input: "${raw}" -> got "${res.cleanText}", expected "${expected}"`);
    }
  } finally {
    await checker.close();
  }
});

test('naive, prolog, z3, and trained-model strategies all initialise, check, and close cleanly', async () => {
  for (const strat of ['naive', 'prolog', 'z3', 'trained-model']) {
    const checker = await createSpellChecker({ strategy: strat });
    try {
      const r1 = await checker.check('Teh speling.');
      assert.equal(r1.ok, true);
      assert.equal(r1.cleanText, 'The spelling.', `Strategy ${strat} failed on "Teh speling." -> "${r1.cleanText}"`);

      const r2 = await checker.check('move n1 to 260,180');
      assert.equal(r2.cleanText, 'move n1 to 260,180');
    } finally {
      await checker.close();
    }
  }
});

test('alignment & SOP re-grounding helpers preserve exact raw substrings', () => {
  const simpleParse = (sop) =>
    sop.split('\n').filter(Boolean).map((line) => {
      const [, id, type, rest] = line.match(/^@(\S+)\s+(\S+)\s*(.*)$/);
      const attrs = {};
      for (const [, k, v] of rest.matchAll(/([a-z_]+)=("[^"]*"|\S+)/g)) {
        (attrs[k] ??= []).push(v);
      }
      return { id, type, attrs };
    });

  const raw = 'copy the atble';
  const clean = 'copy the table';
  const sop = '@r1 w.request.request act=copy mood=do predicate=copy\n@r1.t w.request.target request=$r1 family=drawn mode=existing determiner=definite fill=description sort=table';
  const regrounded = regroundSopToRaw(sop, {
    rawText: raw,
    cleanText: clean,
    spellTokens: [
      { text: 'copy', rawText: 'copy', rawStart: 0, rawEnd: 4, op: 'keep' },
      { text: 'the', rawText: 'the', rawStart: 5, rawEnd: 8, op: 'keep' },
      { text: 'table', rawText: 'atble', rawStart: 9, rawEnd: 14, op: 'edit' },
    ],
    parse: simpleParse,
  });
  assert.ok(regrounded.includes('sort=table sort_words=atble'));

  const projected = originalEvidence(
    { tokens: [{ text: 'damp', start: 8, end: 12 }, { text: 'soil', start: 13, end: 17 }], spans: [] },
    'Put teh dampsoil here',
    [{ start: 4, end: 7, replacement: 'the' }, { start: 8, end: 16, replacement: 'damp soil' }],
  );
  assert.deepEqual(projected.tokens.map((t) => t.originalText), ['damp', 'soil']);
});

test('CLI supports both single-utterance --json and --batch JSONL pipeline mode', () => {
  const cli = join(ROOT, 'bin', 'spell.mjs');
  const single = spawnSync(process.execPath, [cli, '--strategy', 'hybrid', '--json', 'copy the atble'], { encoding: 'utf8' });
  assert.equal(single.status, 0, single.stderr);
  const parsed = JSON.parse(single.stdout);
  assert.equal(parsed.cleanText, 'copy the table');

  const batch = spawnSync(process.execPath, [cli, '--batch', '--strategy', 'hybrid'], {
    input: '{"text":"a small rtee"}\n{"text":"bar ch art"}\n',
    encoding: 'utf8',
  });
  assert.equal(batch.status, 0, batch.stderr);
  const lines = batch.stdout.trim().split('\n').map((l) => JSON.parse(l));
  assert.equal(lines[0].text, 'a small tree');
  assert.equal(lines[1].text, 'bar chart');
});

test('optional pretrained-onnx strategy runs real seq2seq inference when installed', async (t) => {
  const { isOnnxRuntimeAvailable } = await import('../src/strategies/pretrained-onnx.mjs');
  if (!isOnnxRuntimeAvailable()) {
    t.skip('Optional ONNX runtime not installed (run npm run setup-onnx)');
    return;
  }
  const checker = await createSpellChecker({ strategy: 'pretrained-onnx' });
  try {
    const res = await checker.check('We need to bring themalong slowly.');
    assert.equal(res.ok, true);
    assert.equal(res.strategy, 'pretrained-onnx');
    assert.equal(res.cleanText, 'We need to bring them along slowly.');
  } finally {
    await checker.close();
  }
});
