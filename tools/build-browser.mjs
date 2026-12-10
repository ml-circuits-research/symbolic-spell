import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { build } from 'esbuild';
import { strToU8, zipSync } from 'fflate';
import { DEFAULT_KNOWLEDGE_DIR, loadSopWorldLexicon } from '../src/kb-vocab.mjs';
import { DEFAULT_MODEL_PATH } from '../src/strategies/trained-model.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const { values } = parseArgs({
  options: {
    'knowledge-dir': { type: 'string', default: DEFAULT_KNOWLEDGE_DIR },
    'resources-dir': { type: 'string', default: join(root, '.cache', 'spell') },
    'out-dir': { type: 'string', default: join(root, 'dist', 'browser') },
  },
});
const knowledgeDir = resolve(values['knowledge-dir']);
const resourcesDir = resolve(values['resources-dir']);
const outDir = resolve(values['out-dir']);

async function readOptional(path) {
  try {
    return await readFile(path);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
    return null;
  }
}

const [dictionary, frequency, bigrams, contextFile, model, scowlLicense, resourceNotices, spellLicense, fflateLicense] = await Promise.all([
  readOptional(join(resourcesDir, 'english.txt')),
  readOptional(join(resourcesDir, 'frequency-en.txt')),
  readOptional(join(resourcesDir, 'bigrams-en.txt')),
  readOptional(join(resourcesDir, 'context.json')),
  readFile(DEFAULT_MODEL_PATH),
  readFile(join(root, 'resources', 'spell', 'LICENSE')),
  readFile(join(root, 'resources', 'spell', 'README.md')),
  readFile(join(root, 'LICENSE')),
  readFile(join(root, 'node_modules', 'fflate', 'LICENSE')),
]);

if (!dictionary?.length || !frequency?.length) {
  throw new Error(`Missing English dictionary or frequency data in ${resourcesDir}. Run npm run setup.`);
}
if (!await readOptional(join(knowledgeDir, 'docs', 'worlds', 'vocab-kinds.json')) &&
    !await readOptional(join(knowledgeDir, 'vocab-kinds.json'))) {
  throw new Error(`No vocabulary index found under ${knowledgeDir}. Set SOP_KNOWLEDGE or pass --knowledge-dir.`);
}

const lexicon = loadSopWorldLexicon({ knowledgeDir });
const { knownMisspellings, joiners, ...knowledge } = lexicon;
const knowledgeLicense = await readOptional(join(knowledgeDir, 'LICENSE'))
  ?? await readOptional(resolve(knowledgeDir, '..', '..', 'LICENSE'));
const json = (data) => strToU8(JSON.stringify(data));
const assets = {
  'manifest.json': json({ format: 'symbolic-spell', version: 1 }),
  'knowledge.json': json(Object.fromEntries(
    Object.entries(knowledge).map(([key, entries]) => [key, [...entries]]),
  )),
  'rules.json': json({ knownMisspellings: [...knownMisspellings], joiners: [...joiners] }),
  'models/char-ctx-reranker.json': model,
  'english/dictionary.txt': dictionary,
  'english/frequency.txt': frequency,
  'notices/SCOWL-LICENSE': scowlLicense,
  'notices/english-resources.md': resourceNotices,
  'notices/symbolic-spell-LICENSE': spellLicense,
  'notices/fflate-LICENSE': fflateLicense,
};
if (bigrams) assets['english/bigrams.txt'] = bigrams;
if (contextFile) {
  try {
    JSON.parse(contextFile.toString('utf8'));
    assets['english/context.json'] = contextFile;
  } catch {
    console.warn('Skipping invalid English context.json');
  }
}
if (knowledgeLicense) assets['notices/sop-knowledge-worlds-LICENSE'] = knowledgeLicense;

const modulePath = join(outDir, 'symbolic-spell.mjs');
const assetsPath = join(outDir, 'spell-assets.zip');
const result = await build({
  entryPoints: [join(root, 'src', 'browser.mjs')],
  outfile: modulePath,
  platform: 'browser',
  format: 'esm',
  bundle: true,
  write: false,
});
const archive = zipSync(assets, { mtime: new Date(1980, 0, 1) });
await mkdir(dirname(modulePath), { recursive: true });
await Promise.all([
  writeFile(modulePath, result.outputFiles[0].contents),
  writeFile(assetsPath, archive),
]);
console.log(`Built ${modulePath} (${result.outputFiles[0].contents.byteLength} bytes)`);
console.log(`Built ${assetsPath} (${archive.byteLength} bytes)`);
