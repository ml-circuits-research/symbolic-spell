// Zero-dependency SOP Lang (@sop-knowledge-worlds) reader & vocabulary extractor.
// Reads `docs/worlds/vocab-kinds.json` AND live `.sop` shards (w.lang.en, k.actions, w.request,
// plus optional SOP_WORLDS overlay files/directories) to build rich domain & grammar vocabulary.

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { delimiter, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildSpellVocab, loadEnglishResources, normWord, VALID_SHORT_ENGLISH_WORDS } from './vocab.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
export const DEFAULT_KNOWLEDGE_DIR = resolve(
  process.env.SOP_KNOWLEDGE ?? join(HERE, '..', '..', 'sop-knowledge-worlds'),
);

const CVC_VERB_RE = /^[bcdfghjklmnpqrstvwxyz]*[aeiou][bcdfghjklmnpqrstvxz]$/;
const STRESSED_CVC_VERBS = new Set([
  'begin', 'overlap', 'occur', 'refer', 'prefer', 'transfer', 'admit', 'commit',
  'permit', 'submit', 'omit', 'forget', 'regret', 'control', 'compel', 'propel',
  'rebel', 'embed', 'reset', 'offset', 'unpin', 'unwrap',
]);
const ALPHA_INFLECT_RE = /^[a-z]{2,}$/;

export function addVerbInflections(word, targetSet) {
  if (!ALPHA_INFLECT_RE.test(word)) return;
  targetSet.add(word);
  if (/(?:s|x|z|ch|sh)$/.test(word) || /[^aeiou]o$/.test(word)) {
    targetSet.add(`${word}es`);
  } else if (/[^aeiou]y$/.test(word)) {
    targetSet.add(`${word.slice(0, -1)}ies`);
  } else {
    targetSet.add(`${word}s`);
  }
  const doubleFinal = (word.length <= 5 && CVC_VERB_RE.test(word)) || STRESSED_CVC_VERBS.has(word);
  if (word.endsWith('e')) {
    targetSet.add(`${word}d`);
  } else if (/[^aeiou]y$/.test(word)) {
    targetSet.add(`${word.slice(0, -1)}ied`);
  } else if (doubleFinal) {
    if (word !== 'begin' && word !== 'forget' && word !== 'reset' && word !== 'offset') {
      targetSet.add(`${word}${word[word.length - 1]}ed`);
    }
  } else {
    targetSet.add(`${word}ed`);
  }
  if (word.endsWith('ie')) {
    targetSet.add(`${word.slice(0, -2)}ying`);
  } else if (word.endsWith('e') && !/(?:ee|ye|oe)$/.test(word)) {
    targetSet.add(`${word.slice(0, -1)}ing`);
  } else if (doubleFinal) {
    targetSet.add(`${word}${word[word.length - 1]}ing`);
  } else {
    targetSet.add(`${word}ing`);
  }
}

export function addPluralInflection(word, targetSet) {
  if (!ALPHA_INFLECT_RE.test(word)) return;
  targetSet.add(word);
  if (/(?:s|x|z|ch|sh)$/.test(word)) {
    targetSet.add(`${word}es`);
  } else if (/[^aeiou]y$/.test(word)) {
    targetSet.add(`${word.slice(0, -1)}ies`);
  } else if (!word.endsWith('s')) {
    targetSet.add(`${word}s`);
  }
  if (word.endsWith('ies') && word.length > 4) {
    targetSet.add(`${word.slice(0, -3)}y`);
  } else if (word.endsWith('s') && !/(?:ss|us|is)$/.test(word) && word.length > 3) {
    targetSet.add(word.slice(0, -1));
  }
}

function unq(raw) {
  if (!raw) return '';
  if (raw.startsWith('"') && raw.endsWith('"')) {
    try { return JSON.parse(raw); } catch { return raw.slice(1, -1); }
  }
  return raw;
}

/**
 * Lightweight zero-dependency SOP wire parser for `.sop` files (supports multi-line wires).
 */
export function parseSopWires(content) {
  const wires = [];
  let current = null;
  for (const rawLine of String(content ?? '').split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    if (trimmed.startsWith('@')) {
      if (current) wires.push(current);
      const m = trimmed.match(/^@(\S+)\s+(\S+)\s*(.*)$/);
      if (!m) { current = null; continue; }
      current = { id: m[1], type: m[2], rest: m[3] || '' };
    } else if (current) {
      current.rest += ' ' + trimmed;
    }
  }
  if (current) wires.push(current);

  return wires.map(({ id, type, rest }) => {
    const attrs = {};
    const re = /([A-Za-z0-9_.-]+)=("(?:[^"\\]|\\.)*"|\S+)/g;
    let m;
    while ((m = re.exec(rest)) !== null) {
      (attrs[m[1]] ??= []).push(unq(m[2]));
    }
    return { id, type, attrs };
  });
}

function collectSopFiles(targetPath, out = []) {
  if (!existsSync(targetPath)) return out;
  const st = statSync(targetPath);
  if (st.isFile() && targetPath.endsWith('.sop')) {
    out.push(targetPath);
  } else if (st.isDirectory()) {
    for (const name of readdirSync(targetPath).sort()) {
      collectSopFiles(join(targetPath, name), out);
    }
  }
  return out;
}

const SPELLING_PAIRS = [
  ['colour', 'color'],
  ['colours', 'colors'],
  ['centre', 'center'],
  ['centred', 'centered'],
  ['labelled', 'labeled'],
  ['grey', 'gray'],
  ['organise', 'organize'],
  ['organisation', 'organization'],
  ['customise', 'customize'],
  ['behaviour', 'behavior'],
  ['favour', 'favor'],
  ['neighbour', 'neighbor'],
  ['finalise', 'finalize'],
  ['normalise', 'normalize'],
  ['visualise', 'visualize'],
  ['theatre', 'theater'],
];

const MOBILE_APOSTROPHE_MISSPELLINGS = [
  ['dont', "don't"],
  ['doesnt', "doesn't"],
  ['didnt', "didn't"],
  ['isnt', "isn't"],
  ['arent', "aren't"],
  ['wasnt', "wasn't"],
  ['werent', "weren't"],
  ['havent', "haven't"],
  ['hasnt', "hasn't"],
  ['hadnt', "hadn't"],
  ['wouldnt', "wouldn't"],
  ['couldnt', "couldn't"],
  ['shouldnt', "shouldn't"],
  ['youre', "you're"],
  ['theyre', "they're"],
  ['weve', "we've"],
  ['theyve', "they've"],
  ['youve', "you've"],
  ['thats', "that's"],
  ['whats', "what's"],
];

const cachedKbRaw = new Map();

/**
 * Load raw vocabulary sets directly from `@sop-knowledge-worlds` (+ optional `overlayPaths` / `SOP_WORLDS`).
 */
export function loadSopWorldLexicon({
  knowledgeDir = DEFAULT_KNOWLEDGE_DIR,
  overlayPaths = process.env.SOP_WORLDS ? process.env.SOP_WORLDS.split(delimiter).filter(Boolean) : [],
} = {}) {
  const cacheKey = `${resolve(knowledgeDir)}||${overlayPaths.map((p) => resolve(p)).join(':')}`;
  if (cachedKbRaw.has(cacheKey)) return cachedKbRaw.get(cacheKey);

  const worldsRoot = existsSync(join(knowledgeDir, 'docs', 'worlds'))
    ? join(knowledgeDir, 'docs', 'worlds')
    : knowledgeDir;

  const domainWords = new Set();
  const properDomainWords = new Set();
  const highFreqWords = new Set();
  const phrases = new Set();
  const exactOnlyWords = new Set();
  const knownMisspellings = new Map();
  const joiners = new Set(['and', 'or', 'then', 'but', 'plus']);

  const addPhraseOrWord = (raw, { isHf = false, inflectNoun = false, inflectVerb = false } = {}) => {
    const s = normWord(raw).replace(/_/g, ' ').replace(/\s+/g, ' ').trim();
    if (!s) return;
    if (s.includes(' ')) {
      phrases.add(s);
      const parts = s.split(' ');
      for (let i = 0; i < parts.length; i++) {
        const p = parts[i];
        if (!/^[a-z][a-z'-]*$/.test(p)) continue;
        domainWords.add(p);
        if (isHf) highFreqWords.add(p);
        if (inflectVerb && i === 0) addVerbInflections(p, domainWords);
        if (inflectNoun && i === parts.length - 1) addPluralInflection(p, domainWords);
      }
    } else if (/^[a-z][a-z'-]*$/.test(s)) {
      domainWords.add(s);
      if (isHf) highFreqWords.add(s);
      if (inflectVerb) addVerbInflections(s, domainWords);
      if (inflectNoun) addPluralInflection(s, domainWords);
    }
  };

  // 1. Fast bulk scan of `vocab-kinds.json` (covers all k.* domain worlds, given names, actions, grammar).
  const vocabKindsPath = join(worldsRoot, 'vocab-kinds.json');
  if (existsSync(vocabKindsPath)) {
    const vk = JSON.parse(readFileSync(vocabKindsPath, 'utf8'));
    for (const [entry, kindsObj] of Object.entries(vk)) {
      const kinds = Object.keys(kindsObj);
      const isCoreGeoOrSpaceProper = kinds.some(
        (k) => k === 'k.space.body' || k === 'k.geo.country' || k === 'k.geo.continent',
      );
      const normEntry = normWord(entry);
      if (isCoreGeoOrSpaceProper && /^[a-z]{4,}$/.test(normEntry)) {
        addPhraseOrWord(normEntry);
        properDomainWords.add(normEntry);
      }
      const isProperEntityOnly = kinds.every(
        (k) => k.startsWith('k.people.given_name') || k.startsWith('k.named') || k.startsWith('k.geo.'),
      );
      if (isProperEntityOnly) {
        const isNamedOrPerson = kinds.some((k) => k.startsWith('k.people.given_name') || k.startsWith('k.named'));
        if (isNamedOrPerson) {
          for (const p of normWord(entry).split(/\s+/)) {
            if (!/^[a-z]{3,}$/.test(p)) continue;
            // Never shield 3-4 letter lowercase strings that are two glued English function words ("ina" = "in a", "ona" = "on a", "toa" = "to a")
            let isGluedShortWords = false;
            if (p.length <= 4) {
              for (let k = 1; k < p.length; k++) {
                if (VALID_SHORT_ENGLISH_WORDS.has(p.slice(0, k)) && VALID_SHORT_ENGLISH_WORDS.has(p.slice(k))) {
                  isGluedShortWords = true;
                  break;
                }
              }
            }
            if (!isGluedShortWords) exactOnlyWords.add(p);
          }
        }
        continue;
      }

      // Skip huge raw WordNet sense dictionary entries (`k.words.*`) and obscure geographic toponyms (`k.geo.*`)
      const nonWordNetKinds = kinds.filter(
        (k) => !k.startsWith('k.words.') && !k.startsWith('k.music.') && !k.startsWith('k.geo.'),
      );
      if (nonWordNetKinds.length === 0) continue;

      const isGrammar = nonWordNetKinds.some((k) =>
        k.startsWith('w.lang.en.closed') ||
        k.startsWith('w.lang.en.det') ||
        k.startsWith('w.lang.en.prep') ||
        k.startsWith('w.lang.en.pron') ||
        k.startsWith('w.lang.en.skip'),
      );
      const isVerb = nonWordNetKinds.some((k) => k.startsWith('k.actions.verb') || k.startsWith('k.actions.act'));
      const isNoun = nonWordNetKinds.some((k) =>
        k.startsWith('k.objects.') ||
        k.startsWith('k.shapes.') ||
        k.startsWith('k.diagrams.') ||
        k.startsWith('k.charts.') ||
        k.startsWith('k.body.') ||
        k.startsWith('k.wearables.') ||
        k.startsWith('k.scenes.') ||
        k.startsWith('k.people.role') ||
        k.startsWith('w.drawing') ||
        k.startsWith('w.diagram') ||
        k.startsWith('w.document') ||
        k.startsWith('w.calendar'),
      );

      addPhraseOrWord(entry, { isHf: isGrammar, inflectVerb: isVerb, inflectNoun: isNoun });
    }
  }

  // 2. Parse key `.sop` shards in w.lang.en, k.actions, and w.request for irregulars, request keys, & misspellings.
  const shardFiles = [
    ...collectSopFiles(join(worldsRoot, 'w.lang.en', 'shards')),
    ...collectSopFiles(join(worldsRoot, 'k.actions', 'shards')),
    ...collectSopFiles(join(worldsRoot, 'w.request', 'shards')),
  ];

  const prepositions = new Set();
  const articles = new Set(['a', 'an', 'the', 'it', 'this', 'that', 'all', 'each', 'every']);

  for (const file of shardFiles) {
    // Skip huge template/frame shards we don't need to re-parse wire-by-wire
    if (/templates-|frames-acts/.test(file)) continue;
    const wires = parseSopWires(readFileSync(file, 'utf8'));
    for (const w of wires) {
      if (w.type === 'w.lang.en.number' && w.attrs.misspelled?.[0] === 'true') {
        const wrong = w.attrs.text?.[0];
        const val = Number(w.attrs.value?.[0]);
        const numFixes = { 15: 'fifteen', 18: 'eighteen', 40: 'forty', 90: 'ninety' };
        if (wrong && numFixes[val]) knownMisspellings.set(normWord(wrong), numFixes[val]);
        continue;
      }
      if (w.type === 'w.lang.en.irregular') {
        const sg = normWord(w.attrs.singular?.[0]);
        const pl = normWord(w.attrs.plural?.[0]);
        if (sg) domainWords.add(sg);
        if (pl) domainWords.add(pl);
        // Register common over-regularized plural typos (e.g., fishs->fish, babys->babies, childs->children)!
        if (sg && pl) {
          if (sg === pl && !sg.endsWith('s')) knownMisspellings.set(`${sg}s`, pl);
          else if (sg.endsWith('y') && pl.endsWith('ies')) knownMisspellings.set(`${sg}s`, pl);
          else if (!pl.endsWith('s') && !sg.endsWith('s')) knownMisspellings.set(`${sg}s`, pl);
        }
      } else if (w.type === 'w.lang.en.irregular_form') {
        const lem = normWord(w.attrs.lemma?.[0]);
        const form = normWord(w.attrs.form?.[0]);
        if (lem) {
          domainWords.add(lem);
          if (w.attrs.vform) addVerbInflections(lem, domainWords);
        }
        if (form) domainWords.add(form);
      } else if (w.type === 'w.lang.en.prep') {
        for (const t of w.attrs.text ?? []) {
          addPhraseOrWord(t, { isHf: true });
          if (!t.includes(' ')) prepositions.add(normWord(t));
        }
      } else if (w.type === 'w.lang.en.closed' || w.type === 'w.lang.en.det' || w.type === 'w.lang.en.pron' || w.type === 'w.lang.en.skip') {
        const cls = w.attrs.class?.[0];
        for (const t of w.attrs.text ?? []) {
          addPhraseOrWord(t, { isHf: true });
          if (cls === 'conjunction' && !t.includes(' ')) joiners.add(normWord(t));
        }
      } else if (w.type === 'k.actions.verb' || w.type === 'k.actions.act') {
        for (const t of [...(w.attrs.text ?? []), ...(w.attrs.name ?? [])]) {
          addPhraseOrWord(t, { inflectVerb: true });
        }
      } else if (w.type === 'w.request.key') {
        for (const fam of w.attrs.family ?? []) addPhraseOrWord(fam, { inflectNoun: true });
        for (const nm of w.attrs.name ?? []) {
          const short = nm.split('.').pop().replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/_/g, ' ');
          addPhraseOrWord(short, { inflectNoun: true });
        }
        for (const val of w.attrs.value ?? []) addPhraseOrWord(val);
      } else if (w.type === 'core.word') {
        for (const t of w.attrs.text ?? []) addPhraseOrWord(t, { inflectNoun: true });
      }
    }
  }

  // Generate grammatical preposition + article/pronoun phrases ("on the", "in a", "to the", "make it", etc.)
  for (const prep of prepositions) {
    for (const art of articles) phrases.add(`${prep} ${art}`);
  }
  for (const v of ['make', 'move', 'put', 'set', 'keep', 'turn', 'give', 'draw', 'place', 'copy', 'delete', 'select']) {
    highFreqWords.add(v);
    for (const pron of ['it', 'them', 'the', 'a', 'an', 'all']) {
      phrases.add(`${v} ${pron}`);
    }
  }

  for (const [uk, us] of SPELLING_PAIRS) {
    if (domainWords.has(uk)) domainWords.add(us);
    if (domainWords.has(us)) domainWords.add(uk);
  }

  // Common irregular plural typos in English/WebMeet
  for (const [wrong, right] of [
    ['babys', 'babies'],
    ['fishs', 'fish'],
    ['childs', 'children'],
    ['mans', 'men'],
    ['womans', 'women'],
    ['leafs', 'leaves'],
    ['knifes', 'knives'],
    ['shelfs', 'shelves'],
    ...MOBILE_APOSTROPHE_MISSPELLINGS,
  ]) {
    knownMisspellings.set(wrong, right);
  }

  // 3. Support custom SOP_WORLDS overlay files/directories (respecting active status filters!)
  for (const overlay of overlayPaths) {
    for (const sopFile of collectSopFiles(resolve(overlay))) {
      const wires = parseSopWires(readFileSync(sopFile, 'utf8'));
      const bindings = new Map();
      const filters = new Map();
      const byType = new Map();
      for (const w of wires) {
        let list = byType.get(w.type);
        if (!list) { list = []; byType.set(w.type, list); }
        list.push(w);
        if (w.type === 'w.reader.en.binding') {
          const bName = w.attrs.name?.[0];
          if (bName) bindings.set(bName, w);
        } else if (w.type === 'w.reader.en.filter') {
          const bName = w.attrs.binding?.[0];
          if (bName) {
            let fList = filters.get(bName);
            if (!fList) { fList = []; filters.set(bName, fList); }
            fList.push(w);
          }
        }
      }

      for (const w of wires) {
        if (w.type === 'core.word' || w.type === 'k.actions.verb' || w.type === 'pro.reader.target') {
          for (const t of [...(w.attrs.text ?? []), ...(w.attrs.sort ?? []), ...(w.attrs.family ?? [])]) {
            addPhraseOrWord(t, { inflectNoun: w.type !== 'k.actions.verb', inflectVerb: w.type === 'k.actions.verb' });
          }
        } else if (w.type === 'w.request.key') {
          for (const v of w.attrs.value ?? []) addPhraseOrWord(v);
          for (const nm of w.attrs.name ?? []) addPhraseOrWord(nm.split('.').pop().replace(/_/g, ' '));
        }
      }

      for (const [bName, bWire] of bindings) {
        const srcType = bWire.attrs.source_type?.[0];
        const textKey = bWire.attrs.text_key?.[0] ?? 'name';
        const srcId = bWire.attrs.source_id?.[0];
        const bFilters = filters.get(bName) ?? [];
        for (const fact of byType.get(srcType) ?? []) {
          if (srcId && fact.id !== srcId) continue;
          const ok = bFilters.every((flt) => {
            const k = flt.attrs.key?.[0];
            const v = flt.attrs.value?.[0];
            return k && (fact.attrs[k] ?? []).includes(v);
          });
          if (!ok) continue;
          for (const surf of fact.attrs[textKey] ?? []) addPhraseOrWord(surf);
        }
      }
    }
  }

  const out = {
    domainWords,
    properDomainWords,
    highFreqWords,
    phrases,
    exactOnlyWords,
    knownMisspellings,
    joiners,
  };
  cachedKbRaw.set(cacheKey, out);
  return out;
}

/**
 * Build a full `SpellVocab` combining `@sop-knowledge-worlds` with optional general English
 * dictionary, frequencies, and n-gram phrase context.
 */
export function buildWorldVocab({
  knowledgeDir = DEFAULT_KNOWLEDGE_DIR,
  overlayPaths,
  includeEnglishDict = true,
  useContext = true,
  extraWords = [],
  dictPath,
  freqPath,
  contextPath,
} = {}) {
  const kbLex = loadSopWorldLexicon({ knowledgeDir, overlayPaths });
  const eng = loadEnglishResources({ dictPath, freqPath, contextPath });

  const words = new Set(kbLex.domainWords);
  if (includeEnglishDict) {
    for (const w of eng.lowercaseWords) words.add(w);
  }
  for (const ew of extraWords) words.add(normWord(ew));

  const exactOnlyWords = new Set(kbLex.exactOnlyWords);
  if (includeEnglishDict) {
    for (const tw of eng.titleOnlyWords) {
      if (!words.has(tw)) exactOnlyWords.add(tw);
    }
  }

  return buildSpellVocab({
    words,
    domainWords: kbLex.domainWords,
    properDomainWords: kbLex.properDomainWords,
    highFreqWords: kbLex.highFreqWords,
    phrases: kbLex.phrases,
    exactOnlyWords,
    knownMisspellings: kbLex.knownMisspellings,
    frequencies: eng.frequencies,
    generalBigrams: useContext ? eng.generalBigrams : new Map(),
    context: useContext ? eng.context : null,
  });
}
