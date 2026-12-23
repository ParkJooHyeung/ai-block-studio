import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { PixelDataset, TabularDataset } from '../types';

/**
 * v0.9 H11 data_rebalance: 가장 적은 집단(또는 group)을 복사해(복원 추출) 그 집단이 훈련 데이터의 ratio 가 되게.
 * 콘텐츠 기준값과 같은 정의: 나머지 행은 그대로, 적은 집단은 need = ⌊나머지 수 × ratio / (1 − ratio)⌋ 개를 뽑아 바꾼다.
 */
export function rebalanceGroups(d: TabularDataset, opts: { ratio: number; group?: string; seed?: number }): TabularDataset {
  if (!d || d.kind !== 'table') throw new EngineError('BAD_INPUT', '비율 맞추기: 표 데이터가 필요해요.');
  const ratio = opts.ratio > 1 ? opts.ratio / 100 : opts.ratio;
  if (!(ratio > 0 && ratio < 1)) throw new EngineError('BAD_CONFIG', '비율은 1~99% 사이여야 해요.');
  const counts = new Map<string, number>();
  for (const r of d.rows) if (r.group !== undefined) counts.set(r.group, (counts.get(r.group) ?? 0) + 1);
  if (!counts.size) throw new EngineError('BAD_INPUT', '비율 맞추기: 집단 열이 있는 데이터가 필요해요.');
  const g = opts.group ?? [...counts.entries()].sort((a, b) => a[1] - b[1])[0][0];
  if (!counts.has(g)) throw new EngineError('BAD_CONFIG', `'${g}' 집단이 데이터에 없어요.`);
  const rest = d.rows.filter((r) => r.group !== g);
  const mine = d.rows.filter((r) => r.group === g);
  const need = Math.floor((rest.length * ratio) / (1 - ratio));
  const rng = new Rng(opts.seed ?? 11);
  const picked = Array.from({ length: need }, () => mine[rng.int(mine.length)]);
  return { ...d, raw: undefined, name: `${d.name} (${g} ${Math.round(ratio * 100)}%)`, rows: [...rest, ...picked] };
}

/**
 * v0.9 H20 data_watermark: cls 클래스 그림 중 ratio 비율에 왼쪽 위 size×size 점(밝기 1)을 찍는다 (모델이 지름길을 배우는지 보기).
 * 행마다 marked 표시. removeWatermark 는 그 자리를 0 으로 (숫자 그림의 모서리는 원래 비어 있다).
 */
export function watermark(d: PixelDataset, opts: { cls: number | string; ratio?: number; size?: number; seed?: number }): PixelDataset & { rows: (PixelDataset['rows'][number] & { marked?: boolean })[] } {
  if (!d || d.kind !== 'pixels') throw new EngineError('BAD_INPUT', '워터마크: 그림 데이터가 필요해요.');
  const cls = typeof opts.cls === 'number' ? opts.cls : d.classNames.indexOf(String(opts.cls));
  if (!(cls >= 0 && cls < d.classNames.length)) throw new EngineError('BAD_CONFIG', `'${opts.cls}' 클래스가 없어요.`);
  const ratio = (opts.ratio ?? 1) > 1 ? (opts.ratio ?? 100) / 100 : opts.ratio ?? 1;
  const size = Math.max(1, Math.min(8, Math.round(opts.size ?? 3)));
  const rng = new Rng(opts.seed ?? 20);
  const { width, channels } = d;
  return {
    ...d,
    name: `${d.name} + 점(${d.classNames[cls]})`,
    rows: d.rows.map((r) => {
      if (r.y !== cls || rng.next() >= ratio) return { ...r, marked: false };
      const x = Float32Array.from(r.x as ArrayLike<number>);
      for (let yy = 1; yy <= size; yy++) for (let xx = 1; xx <= size; xx++) for (let c = 0; c < channels; c++) x[(yy * width + xx) * channels + c] = 1;
      return { ...r, x, marked: true };
    }),
  };
}

/** 점을 지운 그림 (cls 를 주면 그 클래스만 남김 = H20 cleanAccuracy 용 시험 데이터) */
export function removeWatermark(d: PixelDataset, opts: { cls?: number | string; size?: number } = {}): PixelDataset {
  if (!d || d.kind !== 'pixels') throw new EngineError('BAD_INPUT', '워터마크 지우기: 그림 데이터가 필요해요.');
  const size = Math.max(1, Math.min(8, Math.round(opts.size ?? 3)));
  const cls = opts.cls === undefined ? -1 : typeof opts.cls === 'number' ? opts.cls : d.classNames.indexOf(String(opts.cls));
  const { width, channels } = d;
  return {
    ...d,
    name: `${d.name} (점 없음)`,
    rows: d.rows
      .filter((r) => cls < 0 || r.y === cls)
      .map((r) => {
        const x = Float32Array.from(r.x as ArrayLike<number>);
        for (let yy = 1; yy <= size; yy++) for (let xx = 1; xx <= size; xx++) for (let c = 0; c < channels; c++) x[(yy * width + xx) * channels + c] = 0;
        return { ...r, x, marked: false } as PixelDataset['rows'][number];
      }),
  };
}
