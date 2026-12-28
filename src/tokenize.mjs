// Exact UTF-16 offset tokenizer & Hard Entity Shield for pipeline spellchecking.
// Never corrupts URLs, email addresses, quoted literals, ISO dates, clock times,
// 2D coordinates, node/item IDs (n1, R2D2, item_12), timezones, acronyms, or proper names.

const TZ_PATH_RE = /^[A-Z][A-Za-z_]+\/[A-Za-z_]+(?:\/[A-Za-z_]+)?$/;
const TZ_ABBR_RE = /^(?:UTC|GMT|EST|EDT|CST|CDT|MST|MDT|PST|PDT|CET|CEST|EET|EEST|BST|IST|JST)$/;
const CODE_RE = /^[$@]?(?:[a-zA-Z]{1,2}\d+|\d+[a-zA-Z]{1,2}|[A-Za-z]+\d+[A-Za-z0-9]*)$/;
const NAME_INTRO_WORDS = new Set(['called', 'named', 'titled', 'labelled', 'labeled', 'renamed', 'name', 'id']);
const CALENDAR_PROPER_WORDS = new Set([
  'january', 'february', 'march', 'april', 'may', 'june', 'july', 'august',
  'september', 'october', 'november', 'december',
  'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
]);

const SENTENCE_END_PUNCT = new Set(['.', '!', '?', ';', '\n']);

const TOKEN_PATTERNS = [
  { kind: 'url', re: /(?:https?:\/\/|www\.)[^\s<>]+/iy },
  { kind: 'email', re: /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/y },
  { kind: 'quote', re: /"(?:[^"\\]|\\.)*"|“[^”]*”/y },
  { kind: 'date', re: /\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?(?![A-Za-z0-9_])/y },
  { kind: 'time', re: /\d{1,2}:\d{2}(?::\d{2})?(?:\s?(?:am|pm))?(?![A-Za-z0-9_])|\d{1,2}(?:am|pm)(?![A-Za-z0-9_])/iy },
  { kind: 'entity', re: /[A-Z][A-Za-z_]+\/[A-Za-z_]+(?:\/[A-Za-z_]+)?(?![A-Za-z0-9_])/y },
  { kind: 'coord', re: /-?(?:\d+(?:\.\d+)?|\.\d+)[,]-?(?:\d+(?:\.\d+)?|\.\d+)(?![A-Za-z0-9_])/y },
  { kind: 'number', re: /[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:st|nd|rd|th|%|px|pt|em|cm|mm|in)?(?![A-Za-z0-9_])/iy },
  { kind: 'ident', re: /[$@]?[A-Za-z0-9]*_[A-Za-z0-9_]+/y },
  { kind: 'code', re: /[$@]?(?:[A-Za-z]{1,2}\d+[A-Za-z0-9]*|\d+[A-Za-z]{1,2}[A-Za-z0-9]*)(?![A-Za-z0-9_])/y },
  // Stray QWERTY bracket/backslash slip directly attached to an alphabetic word (e.g. "[please", "table]") when unbalanced in text
  { kind: 'word', re: /[\p{L}\p{M}]+(?:['\u2019-][\p{L}\p{M}]+)*['\u2019]?/uy },
];

export function preserveCase(rawToken, cleanWord) {
  if (!rawToken || !cleanWord) return cleanWord;
  // All-caps acronym (>=2 chars, all uppercase): keep uppercase unless it's a Shift-hold prefix
  if (rawToken.length >= 2 && rawToken === rawToken.toUpperCase() && /[A-Z]/.test(rawToken)) {
    return cleanWord.toUpperCase();
  }
  if (/^[A-Z]/.test(rawToken)) {
    return cleanWord[0].toUpperCase() + cleanWord.slice(1);
  }
  return cleanWord;
}

/**
 * Segment `text` into exact `[start, end)` tokens with `leadingWs` preservation
 * and Hard Entity Shield classification.
 */
export function segmentText(text, vocab) {
  const src = String(text ?? '');
  const hasBalancedSquare = (src.match(/\[/g)?.length ?? 0) > 0 && (src.match(/\[/g)?.length ?? 0) === (src.match(/\]/g)?.length ?? 0);
  const segments = [];
  let pos = 0;
  let pendingWs = '';
  let atSentenceStart = true;

  while (pos < src.length) {
    if (/\s/.test(src[pos])) {
      const wsStart = pos;
      while (pos < src.length && /\s/.test(src[pos])) pos++;
      const ws = src.slice(wsStart, pos);
      pendingWs += ws;
      if (ws.includes('\n')) atSentenceStart = true;
      continue;
    }

    let matched = null;
    // Detect unbalanced stray `[` or `]` or `\` keystroke attached directly to a word (e.g. "pe [punem", "[please", "box]")
    if (!hasBalancedSquare && (src[pos] === '[' || src[pos] === ']' || src[pos] === '\\') && pos + 1 < src.length && /[A-Za-z]/.test(src[pos + 1])) {
      const wRe = /[[\]\\][A-Za-z]{2,}/y;
      wRe.lastIndex = pos;
      const bm = wRe.exec(src);
      if (bm) {
        matched = { kind: 'stray_key_word', raw: bm[0], start: pos, end: pos + bm[0].length };
      }
    }

    if (!matched) {
      for (const spec of TOKEN_PATTERNS) {
        if (spec.kind === 'number' && (src[pos] === '-' || src[pos] === '+') && pos > 0 && /[A-Za-z0-9_]/.test(src[pos - 1])) {
          continue;
        }
        spec.re.lastIndex = pos;
        const m = spec.re.exec(src);
        if (m) {
          let mRaw = m[0];
          // Only absorb trailing apostrophe when it's a transposed contraction typo like "Dont'" or plural possessive "boys'"
          if (spec.kind === 'word' && /['\u2019]$/.test(mRaw)) {
            const stem = mRaw.slice(0, -1).toLowerCase();
            if (!stem.endsWith('s') && !vocab?.misspellingMap?.has(stem)) {
              mRaw = mRaw.slice(0, -1);
            }
          }
          // Absorb trailing unbalanced `]` or `\` stuck right onto the end of a word (e.g. "please]")
          if (spec.kind === 'word' && !hasBalancedSquare && pos + mRaw.length < src.length && (src[pos + mRaw.length] === ']' || src[pos + mRaw.length] === '[' || src[pos + mRaw.length] === '\\')) {
            const nextCh = src[pos + mRaw.length + 1];
            if (!nextCh || /\s|[.,;!?]/.test(nextCh)) {
              matched = { kind: 'stray_key_word', raw: mRaw + src[pos + mRaw.length], start: pos, end: pos + mRaw.length + 1 };
              break;
            }
          }
          matched = { kind: spec.kind, raw: mRaw, start: pos, end: pos + mRaw.length };
          break;
        }
      }
    }

    if (!matched) {
      const cp = src.codePointAt(pos);
      const step = cp > 0xffff ? 2 : 1;
      matched = { kind: 'punct', raw: src.slice(pos, pos + step), start: pos, end: pos + step };
    }

    const raw = matched.raw;
    const isStrayKeyWord = matched.kind === 'stray_key_word';
    const strippedRaw = isStrayKeyWord ? raw.replace(/^[[\]\\]+|[[\]\\]+$/g, '') : raw;
    const lower = (isStrayKeyWord ? strippedRaw : raw).toLowerCase().replace(/\u2019/g, "'").replace(/(?<!s)'$/, '');
    const isWord = matched.kind === 'word' || isStrayKeyWord;
    const isAsciiAlpha = isWord && (isStrayKeyWord || /^[a-zA-Z]+(?:['-][a-zA-Z]+)*'?$/.test(raw));

    let isProtected = !isWord || !isAsciiAlpha;
    let shiftHoldTypo = isStrayKeyWord || (isWord && /(?<!s)['\u2019]$/.test(raw));
    if (isWord && isAsciiAlpha && !isStrayKeyWord) {
      const startsUpper = /^[A-Z]/.test(raw);
      // Desktop Shift-hold rollover pattern: exactly 2 leading capitals followed by >=2 lowercase letters ("THeir", "PLease", "CLintion")
      shiftHoldTypo = /^[A-Z]{2}[a-z]{2,}(?:['-][a-z]+)*$/.test(raw);
      const hasInnerUpper = !shiftHoldTypo && (/[a-z][A-Z]/.test(raw) || /^[A-Z]{2,}/.test(raw));
      const prevSeg = segments[segments.length - 1];
      const prevWordSeg = [...segments].reverse().find((s) => s.isWord || s.kind === 'PUNCT');
      const afterNameIntro = prevWordSeg && prevWordSeg.isWord && NAME_INTRO_WORDS.has(prevWordSeg.lower);
      const isSeparatedContractionSuffix =
        prevSeg &&
        prevSeg.text === "'" &&
        pendingWs === '' &&
        /^(?:s|t|re|ve|ll|d|m)$/.test(lower);
      const isSeparatedOrdinalSuffix =
        prevSeg &&
        prevSeg.kind === 'NUMBER' &&
        /^\d+$/.test(prevSeg.text) &&
        /^(?:st|nd|rd|th)$/.test(lower);

      if (hasInnerUpper || TZ_ABBR_RE.test(raw) || TZ_PATH_RE.test(raw) || CODE_RE.test(raw) || isSeparatedContractionSuffix || isSeparatedOrdinalSuffix) {
        isProtected = true;
      } else if (afterNameIntro && (startsUpper || !vocab?.hasWord(lower))) {
        isProtected = true;
      } else if (startsUpper && !atSentenceStart && !shiftHoldTypo) {
        // Mid-sentence TitleCase word: protect unless it is an obvious repeated-letter typo ("Enerrgy"),
        // a known misspelling ("Febuary"), a dist-1 calendar typo ("Marhc"), or a spacebar-slip glued word ("Terryvis" -> "Terry is")!
        const d1Hits = !vocab?.isKnownOrExact(lower) ? (vocab?.lookup(lower, { maxDist: 1, includePhonetic: false }) ?? []) : [];
        const hasObviousDouble = /([a-z])\1/i.test(raw) && d1Hits.some((h) => h.kind === 'doubled' && h.freq >= 500);
        const isCalendarTypo = d1Hits.some((h) => CALENDAR_PROPER_WORDS.has(h.word));
        const isProperDomainTypo =
          lower.length >= 4 &&
          d1Hits.some(
            (h) =>
              vocab?.isProperDomainWord?.(h.word) &&
              (h.kind === 'transpose' || h.kind === 'doubled' || h.kind === 'undoubled' || (h.sameFirst && (h.kind === 'ins' || h.kind === 'del'))),
          );
        const isKnownMisspelling = vocab?.misspellingMap?.has(lower);
        let isSpacebarGluedProper = false;
        if (vocab && !vocab.isKnownOrExact(lower) && lower.length >= 6 && /^[a-z]+$/.test(lower)) {
          for (let k = 3; k <= lower.length - 2; k++) {
            if ('vbnmc'.includes(lower[k])) {
              const lp = lower.slice(0, k);
              const rp = lower.slice(k + 1);
              if (vocab.isKnownOrExact(lp) && vocab.isHighFreq(rp)) {
                isSpacebarGluedProper = true;
                break;
              }
            }
          }
        }
        if (!hasObviousDouble && !isCalendarTypo && !isProperDomainTypo && !isKnownMisspelling && !isSpacebarGluedProper) {
          isProtected = true;
        }
      } else if (vocab && !vocab.hasWord(lower) && vocab.isKnownOrExact(lower)) {
        // Exact-only protected word (given name, informal word like thx/nvm, or productive morphology like hatless/retint)
        isProtected = true;
      }
    }

    let inVocab = false;
    if (isWord && !isProtected && vocab) {
      if (vocab.misspellingMap?.has(lower)) {
        inVocab = false;
      } else {
        inVocab = vocab.hasWord(lower);
        if (!inVocab && lower.includes('-')) {
          const parts = lower.split('-').filter(Boolean);
          if (parts.length >= 2 && parts.every((p) => vocab.hasWord(p))) inVocab = true;
        }
        if (!inVocab && lower.includes("'")) {
          const apoIdx = lower.indexOf("'");
          const stem = lower.slice(0, apoIdx);
          const suf = lower.slice(apoIdx);
          if (vocab.hasWord(stem) && ["'s", "'d", "'ll", "'re", "'ve", "'m", "s'"].includes(suf)) {
            inVocab = true;
          }
        }
      }
    }

    const seg = {
      index: segments.length,
      text: raw,
      lower,
      start: matched.start,
      end: matched.end,
      leadingWs: pendingWs,
      kind: isWord ? 'WORD' : matched.kind.toUpperCase(),
      isWord,
      protected: isProtected,
      inVocab,
      isOov: isWord && !isProtected && !inVocab,
      shiftHoldTypo,
      capitalize: isWord && !isProtected && /^[A-Z]/.test(strippedRaw),
      atSentenceStart,
    };
    segments.push(seg);
    pendingWs = '';
    pos = matched.end;

    if (matched.kind === 'punct' && SENTENCE_END_PUNCT.has(raw)) {
      if (raw !== '.' || pos >= src.length || /\s/.test(src[pos])) {
        atSentenceStart = true;
      }
    } else if (isWord || matched.kind === 'quote' || matched.kind === 'number' || matched.kind === 'code') {
      atSentenceStart = false;
    }
  }

  // Second pass: protect sentence-initial proper nouns:
  //   (a) when repeated verbatim mid-sentence (e.g. "Socrate is a man... Is Socrate a mortal?"), OR
  //   (b) when immediately followed by a capitalized LastName ("Zack Crockett"),
  // unless the OOV token cleanly splits into two common dictionary words ("Seeclient Help" -> "See client Help").
  for (let i = 0; i < segments.length; i++) {
    const cur = segments[i];
    if (
      cur.atSentenceStart &&
      cur.isWord &&
      !cur.protected &&
      !cur.inVocab &&
      !cur.shiftHoldTypo &&
      /^[A-Z][a-z]{2,}$/.test(cur.text) &&
      !vocab?.misspellingMap?.has(cur.lower)
    ) {
      const repeatsMidSentence = segments.some((other, j) => j !== i && other.isWord && !other.atSentenceStart && other.text === cur.text);
      if (repeatsMidSentence) {
        cur.protected = true;
        cur.isOov = false;
        cur.capitalize = false;
        continue;
      }
    }
    const nxt = segments[i + 1];
    if (
      nxt &&
      cur.atSentenceStart &&
      cur.isWord &&
      !cur.protected &&
      !cur.inVocab &&
      !cur.shiftHoldTypo &&
      /^[A-Z][a-z]{2,}$/.test(cur.text) &&
      nxt.isWord &&
      nxt.leadingWs === ' ' &&
      /^[A-Z][a-z]{2,}$/.test(nxt.text) &&
      !vocab?.misspellingMap?.has(cur.lower)
    ) {
      let splitsIntoCommonWords = false;
      if (vocab && cur.lower.length >= 5) {
        for (let k = 2; k <= cur.lower.length - 3; k++) {
          const lp = cur.lower.slice(0, k);
          const rp = cur.lower.slice(k);
          if (vocab.hasWord(lp) && vocab.hasWord(rp) && (vocab.getFrequency(lp) >= 1000 || vocab.getFrequency(rp) >= 1000)) {
            splitsIntoCommonWords = true;
            break;
          }
        }
      }
      if (!splitsIntoCommonWords) {
        cur.protected = true;
        cur.isOov = false;
        cur.capitalize = false;
      }
    }
  }

  return { segments, trailingWs: pendingWs };
}
