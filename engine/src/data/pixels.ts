import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { Box, PixelDataset } from '../types';
import type { SequenceDataset } from './sequence';
import { splitPairs } from './v05';

/**
 * 합성 그림 데이터 (T1, T3, T5, T7). 실존 사진이 아니라 라이선스 걱정이 없다.
 * 흑백 1채널, 배경 0 근처, 도형 1 근처, 픽셀 0~1.
 */
export const SHAPE_NAMES = ['동그라미', '네모', '세모'];

export function inside(kind: number, px: number, py: number, cx: number, cy: number, r: number) {
  const dx = px - cx;
  const dy = py - cy;
  if (kind === 0) return dx * dx + dy * dy <= r * r;
  if (kind === 1) return Math.abs(dx) <= r * 0.85 && Math.abs(dy) <= r * 0.85;
  // 위가 뾰족한 세모: 높이 2r, 밑변 2r
  if (dy < -r || dy > r) return false;
  const half = ((dy + r) / (2 * r)) * r;
  return Math.abs(dx) <= half;
}

/** 도형 하나를 그리고 그 상자(정규화)를 돌려준다 */
export function draw(img: Float32Array, size: number, kind: number, cx: number, cy: number, r: number, ink: number): Box {
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) if (inside(kind, x + 0.5, y + 0.5, cx, cy, r)) img[y * size + x] = ink;
  const half = kind === 1 ? r * 0.85 : r;
  return { x: (cx - half) / size, y: (cy - half) / size, w: (2 * half) / size, h: (2 * half) / size, cls: kind };
}

export function addNoise(img: Float32Array, rng: Rng, noise: number) {
  if (noise <= 0) return;
  for (let i = 0; i < img.length; i++) img[i] = Math.min(1, Math.max(0, img[i] + rng.normal() * noise));
}

/** 도형 분류 데이터: 크기·위치가 조금씩 다른 동그라미·네모·세모 (기본 16×16) */
export function generateShapes({ n, size = 16, seed = 1, noise = 0.05 }: { n: number; size?: number; seed?: number; noise?: number }): PixelDataset {
  if (!(n >= 3 && n <= 20000)) throw new EngineError('BAD_CONFIG', '그림 개수는 3~20000 사이여야 해요.');
  const S = Math.max(8, Math.min(64, Math.round(size)));
  const rng = new Rng(seed);
  const rows: PixelDataset['rows'] = [];
  for (let i = 0; i < n; i++) {
    const kind = i % 3;
    const r = S * (0.22 + rng.next() * 0.15);
    const cx = r + rng.next() * (S - 2 * r);
    const cy = r + rng.next() * (S - 2 * r);
    const img = new Float32Array(S * S);
    const box = draw(img, S, kind, cx, cy, r, 0.8 + rng.next() * 0.2);
    addNoise(img, rng, noise);
    rows.push({ x: img, y: kind, boxes: [box] });
  }
  return { kind: 'pixels', name: `도형 ${n}장 (${S}×${S})`, width: S, height: S, channels: 1, classNames: SHAPE_NAMES.slice(), rows: rng.shuffle(rows) };
}

export const PATCH_NAMES = ['배경', ...SHAPE_NAMES];

/**
 * T5 창 분류기용 조각: size×size(기본 20) 조각에 도형이 가운데 근처에 있으면 그 도형, 아니면 '배경'.
 * 배경 조각은 빈 조각 또는 도형이 가장자리에 반쯤 걸친 조각이라, 창이 도형에 잘 맞을 때만 도형이라고 답하게 배운다.
 * 도형 크기는 탐지 장면(generateDetection, 64×64 에서 지름 약 10~20)과 같다.
 */
export function generatePatches({ n, size = 20, seed = 1, noise = 0.05 }: { n: number; size?: number; seed?: number; noise?: number }): PixelDataset {
  if (!(n >= 4 && n <= 20000)) throw new EngineError('BAD_CONFIG', '그림 개수는 4~20000 사이여야 해요.');
  const S = Math.max(12, Math.min(48, Math.round(size)));
  const rng = new Rng(seed);
  const rows: PixelDataset['rows'] = [];
  for (let i = 0; i < n; i++) {
    const y = i % 4;
    const img = new Float32Array(S * S);
    const r = S * (0.25 + rng.next() * 0.25);
    if (y > 0) {
      const j = S * 0.1;
      draw(img, S, y - 1, S / 2 + (rng.next() * 2 - 1) * j, S / 2 + (rng.next() * 2 - 1) * j, r, 0.8 + rng.next() * 0.2);
    } else if (rng.next() < 0.7) {
      // 가장자리에 걸친 도형: 중심이 조각 밖 또는 가장자리 근처
      const ang = rng.next() * Math.PI * 2;
      const dist = S * (0.25 + rng.next() * 0.5);
      draw(img, S, rng.int(3), S / 2 + Math.cos(ang) * dist, S / 2 + Math.sin(ang) * dist, r, 0.8 + rng.next() * 0.2);
    }
    addNoise(img, rng, noise);
    rows.push({ x: img, y });
  }
  return { kind: 'pixels', name: `도형 조각 ${n}장 (${S}×${S})`, width: S, height: S, channels: 1, classNames: PATCH_NAMES.slice(), rows: rng.shuffle(rows) };
}

/** 탐지 데이터: size×size 화면에 겹치지 않는 도형 1~maxObjects 개 + 상자 정답 (기본 64×64, 최대 3개) */
export function generateDetection({ n, size = 64, maxObjects = 3, seed = 1, noise = 0.05 }: { n: number; size?: number; maxObjects?: number; seed?: number; noise?: number }): PixelDataset {
  if (!(n >= 1 && n <= 10000)) throw new EngineError('BAD_CONFIG', '그림 개수는 1~10000 사이여야 해요.');
  const S = Math.max(32, Math.min(128, Math.round(size)));
  const rng = new Rng(seed);
  const rows: PixelDataset['rows'] = [];
  for (let i = 0; i < n; i++) {
    const img = new Float32Array(S * S);
    const k = 1 + rng.int(Math.max(1, maxObjects));
    const boxes: Box[] = [];
    let tries = 0;
    while (boxes.length < k && tries++ < 50) {
      const kind = rng.int(3);
      const r = S * (0.08 + rng.next() * 0.08);
      const cx = r + rng.next() * (S - 2 * r);
      const cy = r + rng.next() * (S - 2 * r);
      const cand = { x: (cx - r) / S, y: (cy - r) / S, w: (2 * r) / S, h: (2 * r) / S, cls: kind };
      // 겹치지 않게 (조금 띄워서)
      if (boxes.some((b) => cand.x < b.x + b.w + 0.03 && b.x < cand.x + cand.w + 0.03 && cand.y < b.y + b.h + 0.03 && b.y < cand.y + cand.h + 0.03)) continue;
      boxes.push(draw(img, S, kind, cx, cy, r, 0.8 + rng.next() * 0.2));
    }
    addNoise(img, rng, noise);
    rows.push({ x: img, y: boxes[0]?.cls ?? 0, boxes });
  }
  return { kind: 'pixels', name: `도형 장면 ${n}장 (${S}×${S})`, width: S, height: S, channels: 1, classNames: SHAPE_NAMES.slice(), rows };
}

/** T1 위치 불변 실험: 그림을 상하좌우 최대 px 만큼 무작위로 민다 (빈 곳은 0, 상자도 같이 이동) */
export function shiftPixels(d: PixelDataset, px: number, seed = 1): PixelDataset {
  const rng = new Rng(seed);
  const { width: W, height: H, channels: C } = d;
  const m = Math.max(0, Math.round(px));
  return {
    ...d,
    name: `${d.name} (최대 ${m}칸 밀기)`,
    rows: d.rows.map((r) => {
      const dx = rng.int(2 * m + 1) - m;
      const dy = rng.int(2 * m + 1) - m;
      const out = new Float32Array(W * H * C);
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++) {
          const sx = x - dx;
          const sy = y - dy;
          if (sx < 0 || sy < 0 || sx >= W || sy >= H) continue;
          for (let c = 0; c < C; c++) out[(y * W + x) * C + c] = r.x[(sy * W + sx) * C + c];
        }
      return { ...r, x: out, boxes: r.boxes?.map((b) => ({ ...b, x: b.x + dx / W, y: b.y + dy / H })) };
    }),
  };
}

/** 콘텐츠 JSON → PixelDataset (rows[].x 가 0~1 배열 또는 0~255 정수 배열) */
export function pixelsFromJSON(obj: any, fallbackName = '그림 데이터'): PixelDataset {
  if (!obj || !Array.isArray(obj.rows) || !obj.width || !obj.height)
    throw new EngineError('BAD_INPUT', '그림 데이터 파일 형식이 맞지 않아요. (width, height, rows 가 필요해요)');
  const C = obj.channels ?? 1;
  const len = obj.width * obj.height * C;
  const scale = obj.rows.some((r: any) => r.x.some((v: number) => v > 1)) ? 1 / 255 : 1;
  const classNames: string[] = (obj.classNames ?? obj.classes ?? []).map(String);
  return {
    kind: 'pixels',
    name: obj.title ?? obj.name ?? obj.id ?? fallbackName,
    width: obj.width,
    height: obj.height,
    channels: C,
    classNames,
    rows: obj.rows.map((r: any, i: number) => {
      if (r.x.length !== len) throw new EngineError('BAD_INPUT', `${i + 1}번째 그림의 픽셀 수가 ${len}개가 아니에요.`);
      const y = typeof r.y === 'number' ? r.y : classNames.indexOf(String(r.y));
      if (y < 0) throw new EngineError('BAD_INPUT', `정답 '${r.y}'이(가) 클래스 목록에 없어요.`);
      return { x: Float32Array.from(r.x, (v: number) => v * scale), y, ...(r.boxes ? { boxes: r.boxes } : {}) };
    }),
  };
}

/** 그림·순서 데이터 나누기 (분류는 클래스 비율 유지) */
type HasRows = { kind: 'pixels' | 'segmentation'; rows: { y: number }[] };
/** 그림·분할·순서·바꾸기 쌍 데이터 나누기 (분류는 클래스 비율 유지) */
export function splitAny<T extends PixelDataset | SequenceDataset | HasRows | { kind: 'seq2seq' } | { kind: 'words' }>(d: T, ratio = 0.8, seed = 42): { train: T; test: T } {
  if (d.kind === 'seq2seq') return splitPairs(d as never, ratio, seed) as never;
  if (d.kind === 'words') {
    const w = d as unknown as { sentences: number[][] };
    const r0 = ratio > 1 ? ratio / 100 : ratio;
    const ix = new Rng(seed).shuffle(w.sentences.map((_, i) => i));
    const cut = Math.round(ix.length * r0);
    return { train: { ...d, sentences: ix.slice(0, cut).map((i) => w.sentences[i]) }, test: { ...d, sentences: ix.slice(cut).map((i) => w.sentences[i]) } } as never;
  }
  const r = ratio > 1 ? ratio / 100 : ratio;
  if (!(r > 0 && r < 1)) throw new EngineError('BAD_CONFIG', '훈련 비율은 0~100% 사이여야 해요.');
  const rng = new Rng(seed);
  const rowsOf = (x: T) => (x as unknown as HasRows).rows;
  const hasRows = d.kind === 'pixels' || d.kind === 'segmentation' || (d.kind as string) === 'captions' || (d.kind as string) === 'video';
  const sq = d as unknown as SequenceDataset;
  const n = hasRows ? rowsOf(d).length : sq.sequences.length;
  const labelOf = (i: number) => (hasRows ? rowsOf(d)[i].y : sq.labels?.[i] ?? 0);
  const groups = new Map<number, number[]>();
  for (let i = 0; i < n; i++) (groups.get(labelOf(i)) ?? groups.set(labelOf(i), []).get(labelOf(i))!).push(i);
  const tr: number[] = [];
  const te: number[] = [];
  for (const k of [...groups.keys()].sort((a, b) => a - b)) {
    const g = rng.shuffle(groups.get(k)!);
    const cut = Math.round(g.length * r);
    tr.push(...g.slice(0, cut));
    te.push(...g.slice(cut));
  }
  const pick = (idx: number[]): T => {
    const ix = rng.shuffle(idx);
    if (hasRows) return { ...d, rows: ix.map((i) => rowsOf(d)[i]) } as T;
    const s = d as SequenceDataset;
    return {
      ...s,
      sequences: ix.map((i) => s.sequences[i]),
      labels: s.labels ? ix.map((i) => s.labels![i]) : undefined,
      distances: s.distances ? ix.map((i) => s.distances![i]) : undefined,
      lossFrom: s.lossFrom ? ix.map((i) => s.lossFrom![i]) : undefined,
      problems: s.problems ? ix.map((i) => s.problems![i]) : undefined,
    } as T;
  };
  return { train: pick(tr), test: pick(te) };
}
