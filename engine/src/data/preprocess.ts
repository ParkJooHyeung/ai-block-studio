import { Rng } from '../core/rng';
import { EngineError } from '../core/errors';
import type { Row, TabularDataset } from '../types';
import { rawToTable, tableToDataset } from './csv';

/** 특징 고르기 블록. raw 가 있으면 원본 CSV에서 다시 만들어 정답 열도 바꿀 수 있다 */
export function selectFeatures(d: TabularDataset, names: string[], label?: string): TabularDataset {
  if (!names?.length) throw new EngineError('BAD_CONFIG', '특징을 하나 이상 골라야 해요.');
  if (d.raw && (label !== undefined || names.some((n) => !d.features.includes(n)))) {
    const out = tableToDataset(rawToTable(d.raw), { name: d.name, features: names, label: label ?? d.label });
    // 원래 집단 정보는 유지
    if (d.rows.some((r) => r.group !== undefined) && out.rows.length === d.rows.length)
      out.rows.forEach((r, i) => (r.group = d.rows[i].group));
    return out;
  }
  if (label !== undefined && label !== d.label)
    throw new EngineError('BAD_CONFIG', `이 데이터는 정답 열을 '${label}'(으)로 바꿀 수 없어요.`);
  const idx = names.map((n) => {
    const i = d.features.indexOf(n);
    if (i < 0) throw new EngineError('BAD_CONFIG', `'${n}' 특징이 없어요. 있는 특징: ${d.features.join(', ')}`);
    return i;
  });
  return { ...d, features: names.slice(), rows: d.rows.map((r) => ({ ...r, x: idx.map((i) => r.x[i]) })) };
}

export interface NormStats {
  mean: number[];
  std: number[];
}

export function computeStats(d: TabularDataset): NormStats {
  const n = d.features.length;
  const mean: number[] = new Array(n).fill(0);
  const std: number[] = new Array(n).fill(0);
  for (const r of d.rows) for (let j = 0; j < n; j++) mean[j] += r.x[j];
  for (let j = 0; j < n; j++) mean[j] /= d.rows.length || 1;
  for (const r of d.rows) for (let j = 0; j < n; j++) std[j] += (r.x[j] - mean[j]) ** 2;
  for (let j = 0; j < n; j++) std[j] = Math.sqrt(std[j] / (d.rows.length || 1)) || 1;
  return { mean, std };
}

/** 특징 크기 맞추기 (표준화). stats 를 주면 그 기준으로 (테스트 데이터는 훈련 기준으로 변환해야 한다) */
export function normalize(d: TabularDataset, stats?: NormStats): { data: TabularDataset; stats: NormStats } {
  const s = stats ?? computeStats(d);
  if (s.mean.length !== d.features.length)
    throw new EngineError('DIM_MISMATCH', '정규화 기준의 특징 수가 데이터와 달라요.');
  return {
    data: { ...d, rows: d.rows.map((r) => ({ ...r, x: r.x.map((v, j) => (v - s.mean[j]) / s.std[j]) })) },
    stats: { mean: s.mean.slice(), std: s.std.slice() },
  };
}

const frac = (v: number) => (v > 1 ? v / 100 : v);

/** "훈련용 [80]% 나누기" 블록. 분류는 클래스 비율을 유지한다 (층화 분할) */
export function split(
  d: TabularDataset,
  trainRatio = 0.8,
  seed = 42,
  opts: { validation?: number; stratify?: boolean } = {},
): { train: TabularDataset; validation?: TabularDataset; test: TabularDataset } {
  const tr = frac(trainRatio);
  const va = frac(opts.validation ?? 0);
  if (!(tr > 0 && tr <= 1) || va < 0 || tr + va > 1 + 1e-9)
    throw new EngineError('BAD_CONFIG', '훈련 비율은 0~100% 사이여야 하고, 검증과 합쳐 100%를 넘을 수 없어요.');
  const rng = new Rng(seed);
  // v0.9.7 초등 apples_*: 행마다 정해 둔 공부·시험 카드가 있으면 비율·시드와 상관없이 그대로 나눈다
  if (d.rows.length && d.rows.every((r) => r.split === 'train' || r.split === 'test')) {
    const mk = (rows: Row[]): TabularDataset => ({ ...d, raw: undefined, rows });
    return { train: mk(d.rows.filter((r) => r.split === 'train')), test: mk(d.rows.filter((r) => r.split === 'test')) };
  }
  const strat = (opts.stratify ?? true) && d.task === 'classification';
  const groups: Row[][] = [];
  if (strat) {
    const m = new Map<number, Row[]>();
    for (const r of d.rows) (m.get(r.y) ?? m.set(r.y, []).get(r.y)!).push(r);
    for (const k of [...m.keys()].sort((a, b) => a - b)) groups.push(m.get(k)!);
  } else groups.push(d.rows);
  const train: Row[] = [];
  const val: Row[] = [];
  const test: Row[] = [];
  for (const g of groups) {
    const s = rng.shuffle(g);
    const nTr = Math.round(s.length * tr);
    const nVa = Math.round(s.length * va);
    train.push(...s.slice(0, nTr));
    val.push(...s.slice(nTr, nTr + nVa));
    test.push(...s.slice(nTr + nVa));
  }
  const mk = (rows: Row[]): TabularDataset => ({ ...d, raw: undefined, rows: rng.shuffle(rows) });
  return { train: mk(train), validation: va > 0 ? mk(val) : undefined, test: mk(test) };
}

/** "훈련 데이터 [30]개만 쓰기" (H7). 분류면 클래스 비율을 최대한 유지한다 */
export function take(d: TabularDataset, n: number, seed = 42): TabularDataset {
  if (!(n >= 1)) throw new EngineError('BAD_CONFIG', '남길 데이터 수는 1개 이상이어야 해요.');
  const k = Math.min(Math.round(n), d.rows.length);
  return subsample(d, k / d.rows.length, seed);
}

/** 데이터 일부 비율만 남기기. ratio 는 0~1 또는 퍼센트 */
export function subsample(d: TabularDataset, ratio: number, seed = 42): TabularDataset {
  const r = frac(ratio);
  if (!(r > 0 && r <= 1)) throw new EngineError('BAD_CONFIG', '남길 비율은 0~100% 사이여야 해요.');
  const target = Math.max(1, Math.round(d.rows.length * r));
  const { train } = split(d, r, seed);
  let rows = train.rows;
  // 층화 반올림으로 생긴 한두 개 차이 보정
  if (rows.length > target) rows = rows.slice(0, target);
  else if (rows.length < target) {
    const used = new Set(rows);
    rows = rows.concat(new Rng(seed + 1).shuffle(d.rows.filter((x) => !used.has(x))).slice(0, target - rows.length));
  }
  return { ...d, raw: undefined, rows };
}

/** 집단별 비율 조정 (H11): { A: 1, B: 0.2 } → 집단 B 행은 20%만 남김 */
export function resampleGroups(d: TabularDataset, ratios: Record<string, number>, seed = 42): TabularDataset {
  const rng = new Rng(seed);
  return {
    ...d,
    raw: undefined,
    rows: d.rows.filter((r) => {
      const p = r.group !== undefined && r.group in ratios ? frac(ratios[r.group]) : 1;
      return rng.next() < p;
    }),
  };
}

export interface MinMaxStats {
  min: number[];
  max: number[];
}

/** 최소-최대 정규화 (H13): 훈련 데이터 기준 0~1. 테스트 데이터는 훈련의 stats 로 (그래서 0~1 밖으로 나갈 수 있다) */
export function minmax(d: TabularDataset, stats?: MinMaxStats): { data: TabularDataset; stats: MinMaxStats } {
  const n = d.features.length;
  let s = stats;
  if (!s) {
    const min = new Array(n).fill(Infinity);
    const max = new Array(n).fill(-Infinity);
    for (const r of d.rows)
      for (let j = 0; j < n; j++) {
        if (r.x[j] < min[j]) min[j] = r.x[j];
        if (r.x[j] > max[j]) max[j] = r.x[j];
      }
    s = { min, max };
  }
  if (s.min.length !== n) throw new EngineError('DIM_MISMATCH', '정규화 기준의 특징 수가 데이터와 달라요.');
  const range = s.min.map((m, j) => s!.max[j] - m || 1);
  return {
    data: { ...d, rows: d.rows.map((r) => ({ ...r, x: r.x.map((v, j) => (v - s!.min[j]) / range[j]) })) },
    stats: { min: s.min.slice(), max: s.max.slice() },
  };
}

/** 특징별 통계 (H13 전후 비교). std 는 모집단 표준편차 (1/n) */
export function featureStats(d: TabularDataset): { name: string; mean: number; std: number; min: number; max: number }[] {
  const { mean, std } = computeStats(d);
  return d.features.map((name, j) => {
    let mn = Infinity;
    let mx = -Infinity;
    for (const r of d.rows) {
      if (r.x[j] < mn) mn = r.x[j];
      if (r.x[j] > mx) mx = r.x[j];
    }
    // computeStats 는 표준편차 0 을 1 로 바꾸므로 여기서는 다시 계산
    const sd = Math.sqrt(d.rows.reduce((s, r) => s + (r.x[j] - mean[j]) ** 2, 0) / (d.rows.length || 1));
    void std;
    return { name, mean: mean[j], std: sd, min: mn, max: mx };
  });
}

export type FeatureOp = 'product' | 'square' | 'sum' | 'difference' | 'ratio';
const OP_SYMBOL: Record<FeatureOp, string> = { product: '×', square: '²', sum: '+', difference: '−', ratio: '÷' };

/** 특징 만들기 (H13). product 의 새 이름은 'a×b'. raw 는 버린다 (원본 CSV 에 없는 열이므로) */
export function makeFeature(d: TabularDataset, op: FeatureOp, a: string, b?: string, name?: string): TabularDataset {
  const ia = d.features.indexOf(a);
  if (ia < 0) throw new EngineError('BAD_CONFIG', `'${a}' 특징이 없어요. 있는 특징: ${d.features.join(', ')}`);
  let ib = -1;
  if (op !== 'square') {
    if (b === undefined) throw new EngineError('BAD_CONFIG', '특징 두 개를 골라야 해요.');
    ib = d.features.indexOf(b);
    if (ib < 0) throw new EngineError('BAD_CONFIG', `'${b}' 특징이 없어요. 있는 특징: ${d.features.join(', ')}`);
  }
  if (!OP_SYMBOL[op]) throw new EngineError('BAD_CONFIG', `'${op}' 계산은 지원하지 않아요.`);
  const newName = name ?? (op === 'square' ? `${a}²` : `${a}${OP_SYMBOL[op]}${b}`);
  if (d.features.includes(newName)) throw new EngineError('BAD_CONFIG', `'${newName}' 특징이 이미 있어요.`);
  const f = (x: number[]) => {
    const u = x[ia];
    const v = ib >= 0 ? x[ib] : 0;
    switch (op) {
      case 'product': return u * v;
      case 'square': return u * u;
      case 'sum': return u + v;
      case 'difference': return u - v;
      case 'ratio':
        if (v === 0) throw new EngineError('BAD_INPUT', `'${b}' 값이 0인 행이 있어 나눌 수 없어요.`);
        return u / v;
    }
  };
  return { ...d, raw: undefined, features: [...d.features, newName], rows: d.rows.map((r) => ({ ...r, x: [...r.x, f(r.x)] })) };
}
