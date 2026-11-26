// Clean <-> Raw text offset alignment & SOP Lang circuit re-grounding utilities.
// Extracted from z3-formaliser/src/pipeline.mjs and prolog-formaliser/src/evidence.mjs
// so downstream formalisers in the pipeline can map clean-text spans back to exact raw input substrings.

function unquoteSop(v) {
  const s = String(v ?? '');
  if (s.startsWith('"') && s.endsWith('"')) {
    try { return JSON.parse(s); } catch { return s.slice(1, -1); }
  }
  return s;
}

function fmtSopValue(v) {
  const s = String(v ?? '');
  if (!s || /[\s"$@]/.test(s) || !/^[A-Za-z0-9_.:/-]+$/.test(s)) {
    return JSON.stringify(s);
  }
  return s;
}

/**
 * Build a clean-offset -> raw-offset alignment table from `tokens` returned by any spell strategy.
 */
export function buildCleanToRawAlignment(cleanText, spellTokens) {
  const entries = [];
  let cursor = 0;
  for (const tok of spellTokens ?? []) {
    if (!tok?.text) continue;
    const idx = cleanText.indexOf(tok.text, cursor);
    if (idx < 0) continue;
    entries.push({
      cleanStart: idx,
      cleanEnd: idx + tok.text.length,
      cleanText: tok.text,
      rawStart: tok.rawStart,
      rawEnd: tok.rawEnd,
      rawText: tok.rawText,
      op: tok.op,
    });
    cursor = idx + tok.text.length;
  }
  return entries;
}

/**
 * Map a substring `cleanSpan` of `cleanText` back to the exact covering substring of `rawText`.
 */
export function mapCleanSpanToRaw(cleanSpan, cleanText, rawText, alignment) {
  if (!cleanSpan) return cleanSpan;
  if (rawText.includes(cleanSpan)) return cleanSpan;
  const idx = cleanText.indexOf(cleanSpan);
  if (idx < 0 || !alignment.length) return null;
  const end = idx + cleanSpan.length;

  let minRaw = Infinity;
  let maxRaw = -1;
  for (const e of alignment) {
    if (e.cleanEnd <= idx || e.cleanStart >= end) continue;
    if (e.rawStart < minRaw) minRaw = e.rawStart;
    if (e.rawEnd > maxRaw) maxRaw = e.rawEnd;
  }
  if (minRaw < Infinity && maxRaw > minRaw) {
    return rawText.slice(minRaw, maxRaw);
  }
  return null;
}

const SURFACE_KEYS = new Set([
  'words',
  'predicate',
  'sort_words',
  'family_words',
  'key_words',
  'name_words',
  'count_words',
  'measure_words',
  'asked_words',
  'code_words',
  'description',
]);

/**
 * Re-ground a SOP Lang circuit emitted over `cleanText` so that every wire is 100% grounded
 * in `rawText` (attaching `sort_words=<raw>` or `words=<raw>` when a typo was repaired).
 */
export function regroundSopToRaw(sopText, { rawText, cleanText, spellTokens, parse }) {
  if (!sopText || rawText === cleanText) return sopText;
  const alignment = buildCleanToRawAlignment(cleanText, spellTokens);
  let wires;
  try {
    wires = parse(sopText);
  } catch {
    return sopText;
  }

  const outLines = [];
  for (const w of wires) {
    const pairs = [];
    let hasWords = false;
    let sortVal = null;
    let hasSortWords = false;
    let constraintVals = [];

    for (const [k, vals] of Object.entries(w.attrs)) {
      if (k === 'words') hasWords = true;
      if (k === 'sort') sortVal = unquoteSop(vals[0]);
      if (k === 'sort_words') hasSortWords = true;
      if (k === 'value') constraintVals = vals.map(unquoteSop);

      for (const rawV of vals) {
        if (String(rawV).startsWith('$')) {
          pairs.push([k, rawV, true]);
          continue;
        }
        const v = unquoteSop(rawV);
        const isSurface = SURFACE_KEYS.has(k) || (k === 'text' && (w.type === 'w.request.filler' || w.type === 'w.request.unread'));
        if (isSurface) {
          const mapped = mapCleanSpanToRaw(v, cleanText, rawText, alignment);
          if (mapped && rawText.includes(mapped)) {
            pairs.push([k, mapped, false]);
          } else if (rawText.includes(v)) {
            pairs.push([k, v, false]);
          }
        } else {
          pairs.push([k, rawV, true]);
        }
      }
    }

    if (w.type === 'w.request.target' && sortVal && !hasSortWords && !new RegExp(`\\b${sortVal.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}e?s?\\b`, 'i').test(rawText)) {
      const mappedSort = mapCleanSpanToRaw(sortVal, cleanText, rawText, alignment);
      if (mappedSort && rawText.includes(mappedSort)) {
        pairs.push(['sort_words', mappedSort, false]);
      }
    }

    if (w.type === 'w.request.constraint' && !hasWords && constraintVals.length > 0) {
      const missingVal = constraintVals.find((cv) => cv && !rawText.toLowerCase().includes(cv.toLowerCase()));
      if (missingVal) {
        const mappedVal = mapCleanSpanToRaw(missingVal, cleanText, rawText, alignment);
        if (mappedVal && rawText.includes(mappedVal) && mappedVal !== missingVal) {
          pairs.push(['words', mappedVal, false]);
        }
      }
    }

    const body = pairs
      .map(([k, v, rawAtom]) => `${k}=${rawAtom ? v : fmtSopValue(v)}`)
      .join(' ');
    outLines.push(`@${w.id} ${w.type}${body ? ' ' + body : ''}`);
  }
  return outLines.join('\n');
}

/**
 * Project UTF-16 token and span evidence coordinates from corrected text back to original text
 * (extracted from prolog-formaliser/src/evidence.mjs).
 */
export function originalEvidence(report, original, corrections) {
  let shift = 0;
  const edits = (corrections ?? []).map((c) => {
    const begin = c.start + shift;
    const after = begin + c.replacement.length;
    shift += c.replacement.length - (c.end - c.start);
    const space = c.replacement.indexOf(' ');
    const cut = space > 0 && c.replacement.slice(0, space) + c.replacement.slice(space + 1) === original.slice(c.start, c.end)
      ? begin + space
      : undefined;
    return { begin, after, start: c.start, end: c.end, cut };
  });

  function project(point, isEnd) {
    let offset = 0;
    for (const e of edits) {
      if (point <= e.begin) break;
      if (point < e.after) {
        if (e.cut !== undefined) return e.start + point - e.begin - Number(point > e.cut);
        return isEnd ? e.end : e.start;
      }
      offset = e.end - e.after;
    }
    return point + offset;
  }

  return {
    ...report,
    tokens: (report.tokens ?? []).map((t) => {
      const originalStart = project(t.start, false);
      const originalEnd = project(t.end, true);
      return { ...t, originalStart, originalEnd, originalText: original.slice(originalStart, originalEnd) };
    }),
    spans: (report.spans ?? []).map((s) => ({
      ...s,
      originalRanges: (s.ranges ?? []).map(([a, b]) => [project(a, false), project(b, true)]),
    })),
  };
}
