// Zero-dependency RFC 4180 CSV reader & writer for 2-column (mistake, correct) datasets.
import { readFileSync, writeFileSync } from 'node:fs';

export function parseCsv(content) {
  const rows = [];
  let i = 0;
  const n = content.length;
  let cell = '';
  let row = [];
  let inQuotes = false;

  while (i < n) {
    const ch = content[i];
    if (inQuotes) {
      if (ch === '"' && content[i + 1] === '"') {
        cell += '"';
        i += 2;
        continue;
      }
      if (ch === '"') {
        inQuotes = false;
        i++;
        continue;
      }
      cell += ch;
      i++;
    } else {
      if (ch === '"') {
        inQuotes = true;
        i++;
        continue;
      }
      if (ch === ',') {
        row.push(cell);
        cell = '';
        i++;
        continue;
      }
      if (ch === '\r' && content[i + 1] === '\n') {
        row.push(cell);
        rows.push(row);
        cell = '';
        row = [];
        i += 2;
        continue;
      }
      if (ch === '\n') {
        row.push(cell);
        rows.push(row);
        cell = '';
        row = [];
        i++;
        continue;
      }
      cell += ch;
      i++;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }
  return rows;
}

export function loadSpellDatasetCsv(filePath) {
  const raw = readFileSync(filePath, 'utf8');
  const rows = parseCsv(raw);
  if (rows.length === 0) return [];
  const header = rows[0].map((h) => h.trim().toLowerCase());
  const mIdx = header.indexOf('mistake') >= 0 ? header.indexOf('mistake') : 0;
  const cIdx = header.indexOf('correct') >= 0 ? header.indexOf('correct') : 1;
  const startRow = header.includes('mistake') || header.includes('correct') ? 1 : 0;

  const pairs = [];
  for (let r = startRow; r < rows.length; r++) {
    const row = rows[r];
    if (!row || row.length < 2) continue;
    const mistake = row[mIdx];
    const correct = row[cIdx];
    if (mistake === undefined || correct === undefined || (mistake === '' && correct === '')) continue;
    pairs.push({ mistake, correct, isClean: mistake === correct });
  }
  return pairs;
}

export function csvEscape(val) {
  const s = String(val ?? '');
  if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

export function writeSpellDatasetCsv(filePath, pairs) {
  const lines = ['mistake,correct'];
  for (const p of pairs) {
    const m = Array.isArray(p) ? p[0] : p.mistake;
    const c = Array.isArray(p) ? p[1] : p.correct;
    lines.push(`${csvEscape(m)},${csvEscape(c)}`);
  }
  writeFileSync(filePath, lines.join('\n') + '\n', 'utf8');
}
