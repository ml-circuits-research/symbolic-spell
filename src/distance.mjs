// Zero-dependency edit distance, QWERTY keyboard adjacency, phonetic skeleton,
// and productive English morphology utilities.

/**
 * True Damerau-Levenshtein edit distance (insertions, deletions, substitutions,
 * and unrestricted adjacent transpositions) using a flat Int32Array buffer.
 */
export function damerauLevenshtein(a, b) {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  if (a === b) return 0;

  const maxDist = m + n;
  const cols = n + 2;
  const d = new Int32Array((m + 2) * cols);
  d[0] = maxDist;
  for (let i = 0; i <= m; i++) {
    d[(i + 1) * cols] = maxDist;
    d[(i + 1) * cols + 1] = i;
  }
  for (let j = 0; j <= n; j++) {
    d[j + 1] = maxDist;
    d[cols + j + 1] = j;
  }

  const da = new Map();
  for (let i = 1; i <= m; i++) {
    let db = 0;
    const chA = a[i - 1];
    for (let j = 1; j <= n; j++) {
      const chB = b[j - 1];
      const i1 = da.get(chB) ?? 0;
      const j1 = db;
      let cost = 1;
      if (chA === chB) {
        cost = 0;
        db = j;
      }
      const sub = d[i * cols + j] + cost;
      const ins = d[(i + 1) * cols + j] + 1;
      const del = d[i * cols + j + 1] + 1;
      const trans = d[i1 * cols + j1] + (i - i1 - 1) + 1 + (j - j1 - 1);

      let best = sub < ins ? sub : ins;
      if (del < best) best = del;
      if (trans < best) best = trans;
      d[(i + 1) * cols + j + 1] = best;
    }
    da.set(chA, i);
  }
  return d[(m + 1) * cols + n + 1];
}

// Physical QWERTY coordinates for keyboard-slip probability estimation.
const QWERTY_ROWS = [
  'qwertyuiop',
  'asdfghjkl',
  'zxcvbnm',
];
const KEY_COORDS = new Map();
for (let r = 0; r < QWERTY_ROWS.length; r++) {
  const offset = r === 1 ? 0.25 : r === 2 ? 0.75 : 0;
  for (let c = 0; c < QWERTY_ROWS[r].length; c++) {
    KEY_COORDS.set(QWERTY_ROWS[r][c], [r, c + offset]);
  }
}

export function areAdjacentKeys(ch1, ch2) {
  if (!ch1 || !ch2 || ch1 === ch2) return false;
  const p1 = KEY_COORDS.get(ch1.toLowerCase());
  const p2 = KEY_COORDS.get(ch2.toLowerCase());
  if (!p1 || !p2) return false;
  const dr = p1[0] - p2[0];
  const dc = p1[1] - p2[1];
  return (dr * dr + dc * dc) <= 1.65;
}

const VOWELS = new Set(['a', 'e', 'i', 'o', 'u']);
export function isVowelSwap(ch1, ch2) {
  return VOWELS.has(ch1) && VOWELS.has(ch2) && ch1 !== ch2;
}

/**
 * Phonetic / consonant-skeleton signature (collapses doubled letters, normalizes
 * common English phonetic confusions like ph->f, ck->k, c(e/i)->s, vowel runs).
 * Helps rank perceptual misspellings like "seperately"->"separately", "accomodate"->"accommodate",
 * "pronounciation"->"pronunciation", "ecstacy"->"ecstasy".
 */
export function phoneticSkeleton(word) {
  let s = String(word ?? '').toLowerCase();
  if (!s) return '';
  s = s
    .replace(/ph/g, 'f')
    .replace(/ck/g, 'k')
    .replace(/qu/g, 'kw')
    .replace(/c(?=[eiy])/g, 's')
    .replace(/c/g, 'k')
    .replace(/ght/g, 't')
    .replace(/kn|^gn|^wr/g, (m) => m[1])
    .replace(/([a-z])\1+/g, '$1');
  const first = s[0];
  const rest = s.slice(1).replace(/[aeiouy]+/g, '');
  return first + rest;
}

/**
 * Classify a distance <= 2 edit from `raw` to `cand` into fine-grained typo operations,
 * including keyboard-neighbor substitutions, vowel confusions, missing doubled letters, etc.
 */
export function analyzeEdit(raw, cand) {
  if (raw === cand) {
    return { dist: 0, kind: 'exact', keyAdj: false, vowelSwap: false, sameFirst: true, sameSkeleton: true };
  }
  const lr = raw.length;
  const lc = cand.length;
  const sameFirst = lr > 0 && lc > 0 && raw[0] === cand[0];
  const sameSkeleton = phoneticSkeleton(raw) === phoneticSkeleton(cand);

  if (lr === lc) {
    let diff1 = -1;
    let diff2 = -1;
    let diffs = 0;
    for (let i = 0; i < lr; i++) {
      if (raw[i] !== cand[i]) {
        diffs++;
        if (diffs === 1) diff1 = i;
        else if (diffs === 2) diff2 = i;
        else break;
      }
    }
    if (diffs === 1) {
      const c1 = raw[diff1];
      const c2 = cand[diff1];
      return {
        dist: 1,
        kind: 'sub',
        keyAdj: areAdjacentKeys(c1, c2),
        vowelSwap: isVowelSwap(c1, c2),
        sameFirst,
        sameSkeleton,
      };
    }
    if (diffs === 2 && diff2 === diff1 + 1 && raw[diff1] === cand[diff2] && raw[diff2] === cand[diff1]) {
      return { dist: 1, kind: 'transpose', keyAdj: false, vowelSwap: false, sameFirst, sameSkeleton };
    }
  } else if (lr + 1 === lc) {
    let i = 0;
    let j = 0;
    let skippedIdx = -1;
    let ok = true;
    while (i < lr && j < lc) {
      if (raw[i] === cand[j]) {
        i++;
        j++;
      } else if (skippedIdx === -1) {
        skippedIdx = j;
        j++;
      } else {
        ok = false;
        break;
      }
    }
    if (ok) {
      if (skippedIdx === -1) skippedIdx = lc - 1;
      const ch = cand[skippedIdx];
      const undoubled = (skippedIdx > 0 && cand[skippedIdx - 1] === ch)
        || (skippedIdx + 1 < lc && cand[skippedIdx + 1] === ch);
      return {
        dist: 1,
        kind: undoubled ? 'undoubled' : 'ins',
        keyAdj: false,
        vowelSwap: false,
        sameFirst,
        sameSkeleton,
      };
    }
  } else if (lr === lc + 1) {
    let i = 0;
    let j = 0;
    let skippedIdx = -1;
    let ok = true;
    while (i < lr && j < lc) {
      if (raw[i] === cand[j]) {
        i++;
        j++;
      } else if (skippedIdx === -1) {
        skippedIdx = i;
        i++;
      } else {
        ok = false;
        break;
      }
    }
    if (ok) {
      if (skippedIdx === -1) skippedIdx = lr - 1;
      const ch = raw[skippedIdx];
      const isDoubled = (skippedIdx > 0 && raw[skippedIdx - 1] === ch)
        || (skippedIdx + 1 < lr && raw[skippedIdx + 1] === ch);
      return {
        dist: 1,
        kind: isDoubled ? 'doubled' : 'del',
        keyAdj: false,
        vowelSwap: false,
        sameFirst,
        sameSkeleton,
      };
    }
  }

  const dist = damerauLevenshtein(raw, cand);
  if (dist === 2) return { dist: 2, kind: 'dist2', keyAdj: false, vowelSwap: false, sameFirst, sameSkeleton };
  return { dist, kind: 'far', keyAdj: false, vowelSwap: false, sameFirst, sameSkeleton };
}

const PRODUCTIVE_PREFIXES = [
  're', 'un', 'de', 'non', 'over', 'under', 'sub', 'mis', 'out', 'co',
  'anti', 'multi', 'auto', 'inter', 'intra', 'pre', 'post', 'counter', 'cross',
  'super', 'hyper', 'ultra', 'micro', 'macro', 'mid', 'up', 'down', 'by',
];
const PRODUCTIVE_SUFFIXES = [
  'less', 'ness', 'able', 'ible', 'ful', 'ish', 'like', 'wise',
  'up', 'out', 'off', 'back', 'down', 'over', 'shot', 'field', 'side', 'wide', 'bound',
];
const NON_COMPOUND_STEMS = new Set([
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'any', 'can', 'had', 'her', 'was', 'one', 'our',
  'with', 'from', 'into', 'onto', 'upon', 'what', 'that', 'this', 'they', 'them', 'then', 'than', 'were',
  'have', 'been', 'will', 'your', 'some', 'very', 'when', 'here', 'there', 'where', 'which', 'their', 'about',
]);

/**
 * Check whether an out-of-dictionary word is a transparent productive English
 * morphological derivation or closed compound of a known base word (e.g. "hatless" = hat+less,
 * "unletter" = un+letter, "retint" = re+tint, "intercompany" = inter+company, "matchup" = match+up).
 * Protects valid compositional words from harmful edits!
 */
export function isProductiveMorphology(lowerWord, hasBaseWord) {
  if (!lowerWord || lowerWord.length < 6 || !/^[a-z]+$/.test(lowerWord)) return false;
  // Never treat obvious doubled-letter typos as valid morphology (3 identical chars, or undoubling yields a known word like "beeside"->"beside")
  if (/([a-z])\1\1/.test(lowerWord)) return false;
  for (let i = 0; i + 1 < lowerWord.length; i++) {
    if (lowerWord[i] === lowerWord[i + 1]) {
      const undoubled = lowerWord.slice(0, i) + lowerWord.slice(i + 1);
      if (hasBaseWord(undoubled)) return false;
    }
  }

  for (const pref of PRODUCTIVE_PREFIXES) {
    if (lowerWord.startsWith(pref)) {
      const stem = lowerWord.slice(pref.length);
      const minStem = pref === 'de' || pref === 'co' || pref === 'up' || pref === 'by' ? 5 : 4;
      if (stem.length >= minStem && !NON_COMPOUND_STEMS.has(stem) && hasBaseWord(stem)) return true;
      if (stem.length >= 5 && stem.endsWith('s') && !stem.endsWith('ss') && !NON_COMPOUND_STEMS.has(stem.slice(0, -1)) && hasBaseWord(stem.slice(0, -1))) return true;
    }
  }

  const DERIVATIONAL_SUFFIXES = new Set(['less', 'ness', 'able', 'ible', 'ful', 'ish', 'like', 'wise']);
  for (const suf of PRODUCTIVE_SUFFIXES) {
    if (lowerWord.endsWith(suf)) {
      const stem = lowerWord.slice(0, -suf.length);
      const minStem = DERIVATIONAL_SUFFIXES.has(suf) ? 3 : 4;
      if (stem.length >= minStem && !NON_COMPOUND_STEMS.has(stem) && hasBaseWord(stem)) return true;
      if ((suf === 'less' || suf === 'ness' || suf === 'ful') && stem.length >= 4 && stem.endsWith('i') && hasBaseWord(stem.slice(0, -1) + 'y')) return true;
    }
  }
  return false;
}
