import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { test } from 'node:test';
import { createSpellChecker as createNodeChecker } from '../src/index.mjs';

test('browser bundle preserves Node results with the same archive resources', async (t) => {
  const outDir = await mkdtemp(join(tmpdir(), 'symbolic-spell-'));
  t.after(() => rm(outDir, { recursive: true, force: true }));
  execFileSync(process.execPath, ['tools/build-browser.mjs', '--out-dir', outDir]);

  const { createSpellChecker, listStrategies, loadSpellAssets } = await import(
    pathToFileURL(join(outDir, 'symbolic-spell.mjs'))
  );
  const zip = await readFile(join(outDir, 'spell-assets.zip'));
  await assert.rejects(loadSpellAssets(new Response(null, { status: 404 })), /HTTP 404/);
  const assets = await loadSpellAssets(new Response(zip));
  assert.equal(await loadSpellAssets(assets), assets);

  for (const strategy of listStrategies()) {
    const portable = await createSpellChecker({ strategy, assets });
    const node = await createNodeChecker({ strategy });
    for (const input of [
      '',
      'teh',
      'Expect fishs and childs',
      'the losing months should stando ut, so make theb ars below 7 teal',
      'Visit https://example.com and message @Somebody.',
    ]) {
      const actual = await portable.check(input, { topK: 3 });
      const expected = await node.check(input, { topK: 3 });
      delete actual.elapsedMs;
      delete expected.elapsedMs;
      assert.deepEqual(actual, expected, `${strategy}: ${input}`);
    }
    await portable.close();
    await node.close();
  }
});
