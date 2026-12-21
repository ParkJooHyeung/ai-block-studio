import { EngineError } from '../core/errors';
import type { Row, TabularDataset } from '../types';

/** CSV 열 정보 (N11 타입 추론 결과). 데이터 표 화면에 그대로 보여줄 수 있다. */
export interface ColumnInfo {
  name: string;
  type: 'number' | 'category';
  missing: number;
  /** category 열의 값 목록 */
  categories?: string[];
  min?: number;
  max?: number;
  mean?: number;
}

/** 파싱된 원본 표. 값은 문자열 그대로, 빈 칸은 null. */
export interface Table {
  columns: ColumnInfo[];
  rows: (string | null)[][];
}

const MISSING = new Set(['', 'na', 'n/a', 'nan', 'null', '-', '?']);

/** RFC4180 수준 CSV 파서 (따옴표, 따옴표 안 쉼표/줄바꿈, BOM, ; 또는 탭 구분 자동 감지). */
export function parseCSV(text: string, opts: { delimiter?: string } = {}): Table {
  if (typeof text !== 'string' || !text.trim())
    throw new EngineError('CSV_PARSE', 'CSV 파일이 비어 있어요.');
  text = text.replace(/^\uFEFF/, '');
  const firstLine = text.split(/\r?\n/, 1)[0];
  const delim =
    opts.delimiter ??
    ([',', ';', '\t'] as const).reduce((best, d) =>
      firstLine.split(d).length > firstLine.split(best).length ? d : best,
    ',' as string);

  const records: string[][] = [];
  let field = '';
  let rec: string[] = [];
  let inQ = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (inQ) {
      if (c === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else inQ = false;
      } else field += c;
    } else if (c === '"' && field === '') inQ = true;
    else if (c === delim) {
      rec.push(field);
      field = '';
    } else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      rec.push(field);
      field = '';
      if (rec.some((f) => f.trim() !== '')) records.push(rec);
      rec = [];
    } else field += c;
  }
  rec.push(field);
  if (rec.some((f) => f.trim() !== '')) records.push(rec);
  if (inQ) throw new EngineError('CSV_PARSE', 'CSV에 닫히지 않은 따옴표(")가 있어요.');
  if (records.length < 2) throw new EngineError('CSV_PARSE', 'CSV에 제목 줄과 데이터 줄이 모두 있어야 해요.');

  const header = records[0].map((h, i) => h.trim() || `열${i + 1}`);
  const width = header.length;
  const rows = records.slice(1).map((r, ri) => {
    if (r.length > width)
      throw new EngineError('CSV_PARSE', `${ri + 2}번째 줄의 칸 수(${r.length})가 제목 줄(${width})보다 많아요.`);
    const out: (string | null)[] = [];
    for (let i = 0; i < width; i++) {
      const v = (r[i] ?? '').trim();
      out.push(MISSING.has(v.toLowerCase()) ? null : v);
    }
    return out;
  });

  const columns: ColumnInfo[] = header.map((name, ci) => {
    const vals = rows.map((r) => r[ci]);
    const present = vals.filter((v): v is string => v !== null);
    const missing = vals.length - present.length;
    const nums = present.map(toNum);
    if (present.length && nums.every((n) => n !== null)) {
      const ns = nums as number[];
      return {
        name,
        type: 'number',
        missing,
        min: Math.min(...ns),
        max: Math.max(...ns),
        mean: ns.reduce((a, b) => a + b, 0) / ns.length,
      };
    }
    return { name, type: 'category', missing, categories: Array.from(new Set(present)).sort() };
  });
  return { columns, rows };
}

function toNum(s: string): number | null {
  const n = Number(s.replace(/,/g, ''));
  return Number.isFinite(n) ? n : null;
}

export interface ToDatasetOptions {
  name?: string;
  /** 레이블 열 이름. 없으면 마지막 열 */
  label?: string;
  /** 특징으로 쓸 열 이름 ("특징 고르기" 블록). 없으면 레이블·집단 열 외 모든 열 */
  features?: string[];
  /** 결측치 처리: 'drop'(행 삭제, 기본) | 'mean'(평균/최빈값으로 채움) */
  missing?: 'drop' | 'mean';
  /** 글자 값 특징을 원-핫으로 펼침 (기본 true) */
  oneHot?: boolean;
  /** 집단 비교용 열 (H11). 각 행의 group 에 들어간다 */
  groupBy?: string;
  task?: 'classification' | 'regression';
}

/** 파싱된 표 → 엔진 데이터셋. 원-핫 인코딩된 특징은 "색=빨강" 식 이름이 붙는다. */
export function tableToDataset(table: Table, opts: ToDatasetOptions = {}): TabularDataset {
  const names = table.columns.map((c) => c.name);
  const colIdx = (n: string) => {
    const i = names.indexOf(n);
    if (i < 0) throw new EngineError('BAD_CONFIG', `'${n}' 열을 찾을 수 없어요. 있는 열: ${names.join(', ')}`);
    return i;
  };
  const label = opts.label ?? names[names.length - 1];
  const li = colIdx(label);
  const featNames = opts.features ?? names.filter((n) => n !== label && n !== opts.groupBy);
  if (!featNames.length) throw new EngineError('BAD_CONFIG', '특징을 하나 이상 골라야 해요.');
  if (featNames.includes(label))
    throw new EngineError('BAD_CONFIG', `정답 열 '${label}'은(는) 특징으로 고를 수 없어요.`);
  const fi = featNames.map(colIdx);
  const gi = opts.groupBy ? colIdx(opts.groupBy) : -1;
  const oneHot = opts.oneHot ?? true;

  let rows = table.rows.filter((r) => r[li] !== null);
  if ((opts.missing ?? 'drop') === 'drop') rows = rows.filter((r) => fi.every((i) => r[i] !== null));
  if (!rows.length) throw new EngineError('NO_DATA', '빈 칸이 있는 줄을 빼고 나니 남은 데이터가 없어요.');
  const fill = fi.map((i) => {
    const vals = rows.map((r) => r[i]).filter((v): v is string => v !== null);
    if (table.columns[i].type === 'number') return String(vals.map(Number).reduce((a, b) => a + b, 0) / (vals.length || 1));
    const counts = new Map<string, number>();
    for (const v of vals) counts.set(v, (counts.get(v) ?? 0) + 1);
    return [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? '';
  });

  const features: string[] = [];
  const encoders = fi.map((ci, k) => {
    const c = table.columns[ci];
    const get = (r: (string | null)[]) => r[ci] ?? fill[k];
    if (c.type === 'number') {
      features.push(c.name);
      return (r: (string | null)[]) => [Number(get(r).replace(/,/g, ''))];
    }
    if (!oneHot) throw new EngineError('BAD_CONFIG', `'${c.name}' 열은 글자 값이라 숫자 특징으로 쓸 수 없어요.`);
    const cats = c.categories!;
    for (const v of cats) features.push(`${c.name}=${v}`);
    return (r: (string | null)[]) => cats.map((v) => (get(r) === v ? 1 : 0));
  });

  const lc = table.columns[li];
  const distinct = new Set(rows.map((r) => r[li])).size;
  // 숫자 정답이고 서로 다른 값이 10개를 넘으면 회귀, 아니면 분류
  const task = opts.task ?? (lc.type === 'number' && distinct > 10 ? 'regression' : 'classification');
  const classNames =
    task === 'classification'
      ? Array.from(new Set(rows.map((r) => r[li]!))).sort((a, b) =>
          lc.type === 'number' ? Number(a) - Number(b) : a.localeCompare(b, 'ko'),
        )
      : undefined;
  const cIdx = new Map(classNames?.map((c, i) => [c, i]));

  const out: Row[] = rows.map((r) => {
    const raw = r[li]!;
    const row: Row = {
      x: encoders.flatMap((e) => e(r)),
      y: task === 'regression' ? Number(raw.replace(/,/g, '')) : cIdx.get(raw)!,
    };
    if (gi >= 0) row.group = r[gi] ?? '(없음)';
    return row;
  });
  return {
    kind: 'table',
    name: opts.name ?? 'CSV 데이터',
    features,
    label,
    task,
    classNames,
    rows: out,
    raw: {
      columns: names,
      records: table.rows.map((r) => r.map((v, i) => (v === null ? '' : table.columns[i].type === 'number' ? Number(v.replace(/,/g, '')) : v))),
    },
  };
}

/** raw 표 → Table (selectFeatures 가 원본에서 다시 만들 때) */
export function rawToTable(raw: NonNullable<TabularDataset['raw']>): Table {
  const csv = [raw.columns, ...raw.records].map((r) => r.map((v) => csvCell(String(v))).join(',')).join('\n');
  return parseCSV(csv, { delimiter: ',' });
}

function csvCell(s: string) {
  return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

export function loadCSV(text: string, opts: ToDatasetOptions & { delimiter?: string } = {}): TabularDataset {
  return tableToDataset(parseCSV(text, opts), opts);
}
