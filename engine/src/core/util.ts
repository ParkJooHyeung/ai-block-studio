import { EngineError } from './errors';
import type { Dataset, ImageDataset, ImageInput, TabularDataset } from '../types';

const KIND_NAME: Record<string, string> = { sequence: '순서(글자) 데이터', pixels: '그림 데이터', image: '사진 데이터' };

export const sleep0 = () => new Promise<void>((r) => setTimeout(r, 0));

export function isImageDataset(d: Dataset): d is ImageDataset {
  return d?.kind === 'image';
}

export function isImageInput(x: unknown): x is ImageInput {
  return !!x && typeof x === 'object' && !Array.isArray(x) && 'data' in (x as object) && 'width' in (x as object);
}

export function requireTable(d: Dataset | undefined, who: string): TabularDataset {
  if (!d) throw new EngineError('NO_DATA', `${who}: 데이터가 없어요. 데이터 블록을 먼저 연결하세요.`);
  if (isImageDataset(d)) throw new EngineError('BAD_INPUT', `${who}: 이 모델은 표 데이터만 받을 수 있어요.`);
  if (d.kind !== 'table')
    throw new EngineError('BAD_INPUT', `${who}: 이 모델은 표 데이터만 받을 수 있어요. (지금 데이터: ${KIND_NAME[(d as { kind: string }).kind] ?? (d as { kind: string }).kind})`);
  if (!d.rows?.length) throw new EngineError('NO_DATA', `${who}: 데이터에 행이 하나도 없어요.`);
  return d;
}

export function checkDim(x: unknown, dim: number, who: string): asserts x is number[] {
  if (!Array.isArray(x) || x.length !== dim)
    throw new EngineError(
      'DIM_MISMATCH',
      `${who}: 입력 특징이 ${dim}개여야 하는데 ${Array.isArray(x) ? x.length : 0}개예요.`,
    );
  for (const v of x)
    if (typeof v !== 'number' || !Number.isFinite(v))
      throw new EngineError('BAD_INPUT', `${who}: 입력에 숫자가 아닌 값이 있어요.`);
}

export function argmax(a: ArrayLike<number>): number {
  let b = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i;
  return b;
}

export function numClasses(d: TabularDataset): number {
  if (d.classNames?.length) return d.classNames.length;
  let m = 0;
  for (const r of d.rows) m = Math.max(m, r.y);
  return m + 1;
}

export function classNamesOf(d: TabularDataset): string[] {
  return d.classNames ?? Array.from({ length: numClasses(d) }, (_, i) => String(i));
}

/** inspect({grid}) 공통: 격자 점 목록. iy=0 이 yMin */
export function gridPoints(g: { xMin: number; xMax: number; yMin: number; yMax: number; resolution: number }) {
  const n = Math.max(2, Math.min(200, Math.round(g.resolution)));
  const pts: number[][] = [];
  for (let iy = 0; iy < n; iy++) {
    const y = g.yMin + ((iy + 0.5) / n) * (g.yMax - g.yMin);
    for (let ix = 0; ix < n; ix++) pts.push([g.xMin + ((ix + 0.5) / n) * (g.xMax - g.xMin), y]);
  }
  return { n, pts };
}

/** 확률 벡터 목록 → grid/gridProb */
export function toGrid(n: number, probs: number[][]) {
  const grid: number[][] = [];
  const gridProb: number[][] = [];
  for (let iy = 0; iy < n; iy++) {
    const gr: number[] = [];
    const gp: number[] = [];
    for (let ix = 0; ix < n; ix++) {
      const p = probs[iy * n + ix];
      const c = argmax(p);
      gr.push(c);
      gp.push(p[c]);
    }
    grid.push(gr);
    gridProb.push(gp);
  }
  return { grid, gridProb };
}
