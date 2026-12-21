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
