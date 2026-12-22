import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { Box, ImageInput, ModelHandle } from '../types';
import { nms } from './boxes';
import type { PixelImage } from './scan';

/** 그림을 흑백 0~1 [h][w] 로 */
function gray(image: ImageInput | PixelImage): { g: Float32Array; w: number; h: number } {
  if ('data' in image) {
    const g = new Float32Array(image.width * image.height);
    for (let i = 0; i < g.length; i++) g[i] = (0.299 * image.data[i * 4] + 0.587 * image.data[i * 4 + 1] + 0.114 * image.data[i * 4 + 2]) / 255;
    return { g, w: image.width, h: image.height };
  }
  const C = image.channels ?? 1;
  const side = Math.round(Math.sqrt(image.x.length / C));
  const w = image.width ?? side;
  const h = image.height ?? side;
  if (w * h * C !== image.x.length) throw new EngineError('BAD_INPUT', '그림 크기(width, height)를 알 수 없어요.');
  const g = new Float32Array(w * h);
  for (let i = 0; i < g.length; i++) g[i] = C === 1 ? image.x[i] : (image.x[i * 3] + image.x[i * 3 + 1] + image.x[i * 3 + 2]) / 3;
  return { g, w, h };
}

/**
 * T6 R-CNN 1단계: 후보 영역 뽑기. 진짜 R-CNN 의 "선택적 탐색" 대신,
 * 밝은 픽셀 덩어리(연결 요소)의 둘레 상자 + 그 상자를 키우고·줄이고·옮긴 변형 + 무작위 상자를 max 개까지 낸다.
 * 정답 근처 후보와 엉뚱한 후보가 섞여 있어서, 2단계 분류기가 걸러야 한다.
 */
export function proposeRegions(image: ImageInput | PixelImage, { max = 100, seed = 1 }: { max?: number; seed?: number } = {}) {
  const t0 = performance.now();
  const { g, w, h } = gray(image);
  const rng = new Rng(seed);
  const lab = new Int32Array(w * h).fill(-1);
  const blobs: { x0: number; y0: number; x1: number; y1: number; n: number }[] = [];
  for (let p = 0; p < g.length; p++) {
    if (g[p] < 0.3 || lab[p] >= 0) continue;
    const id = blobs.length;
    const b = { x0: w, y0: h, x1: 0, y1: 0, n: 0 };
    const stack = [p];
    lab[p] = id;
    while (stack.length) {
      const q = stack.pop()!;
      const x = q % w;
      const y = (q - x) / w;
      b.n++;
      b.x0 = Math.min(b.x0, x);
      b.y0 = Math.min(b.y0, y);
      b.x1 = Math.max(b.x1, x);
      b.y1 = Math.max(b.y1, y);
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nx = x + dx;
        const ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
        const r = ny * w + nx;
        if (lab[r] < 0 && g[r] >= 0.3) {
          lab[r] = id;
          stack.push(r);
        }
      }
    }
    if (b.n >= 6) blobs.push(b);
  }
  const boxes: Box[] = [];
  const clip = (x: number, y: number, bw: number, bh: number) => {
    const nx = Math.max(0, Math.min(1 - 0.02, x));
    const ny = Math.max(0, Math.min(1 - 0.02, y));
    return { x: nx, y: ny, w: Math.min(1 - nx, bw), h: Math.min(1 - ny, bh), cls: -1 };
  };
  for (const b of blobs) boxes.push(clip((b.x0 - 1) / w, (b.y0 - 1) / h, (b.x1 - b.x0 + 3) / w, (b.y1 - b.y0 + 3) / h));
  const base = boxes.slice();
  while (boxes.length < max) {
    if (base.length && rng.next() < 0.7) {
      const b = base[rng.int(base.length)];
      const s = 0.7 + rng.next() * 0.8;
      const cx = b.x + b.w / 2 + (rng.next() - 0.5) * b.w * 0.6;
      const cy = b.y + b.h / 2 + (rng.next() - 0.5) * b.h * 0.6;
      boxes.push(clip(cx - (b.w * s) / 2, cy - (b.h * s) / 2, b.w * s, b.h * s));
    } else {
      const s = 0.1 + rng.next() * 0.35;
      boxes.push(clip(rng.next() * (1 - s), rng.next() * (1 - s), s, s));
    }
  }
  return { boxes: boxes.slice(0, max), ms: performance.now() - t0 };
}

/** 상자 영역을 잘라 RGBA 그림으로 (정사각형으로 늘려서) */
function cropBox(image: ImageInput | PixelImage, b: Box): ImageInput {
  const { g, w, h } = gray(image);
  const x0 = Math.floor(b.x * w);
  const y0 = Math.floor(b.y * h);
  const bw = Math.max(2, Math.round(b.w * w));
  const bh = Math.max(2, Math.round(b.h * h));
  const data = new Uint8ClampedArray(bw * bh * 4);
  for (let y = 0; y < bh; y++)
    for (let x = 0; x < bw; x++) {
      const sx = Math.min(w - 1, x0 + x);
      const sy = Math.min(h - 1, y0 + y);
      const v = Math.round(g[sy * w + sx] * 255);
      const o = (y * bw + x) * 4;
      data[o] = data[o + 1] = data[o + 2] = v;
      data[o + 3] = 255;
    }
  return { width: bw, height: bh, data };
}

/**
 * T6 R-CNN 2단계: 후보마다 잘라 분류기에 넣는다. background(기본 0번 = shape_classifier 의 '배경')로 분류된 후보는 버리고,
 * 상자 cls 는 (클래스 번호 − 1) 로 맞춘다 (탐지 장면의 정답 번호와 같게). 배경 클래스가 없는 분류기는 background: null.
 * perRegionMs = 후보 하나당 평균 시간 (R-CNN 이 느린 이유).
 */
export async function classifyRegions(
  model: Pick<ModelHandle, 'predict' | 'predictMany'>,
  image: ImageInput | PixelImage,
  boxes: Box[],
  { score = 0.5, nmsIou, background = 0 }: { score?: number; nmsIou?: number; background?: number | null } = {},
) {
  const t0 = performance.now();
  const crops = boxes.map((b) => cropBox(image, b));
  const preds = model.predictMany ? await model.predictMany(crops) : await Promise.all(crops.map((c) => model.predict(c)));
  const out: Box[] = [];
  preds.forEach((p, i) => {
    if (background !== null && p.value === background) return;
    const s = p.probs?.[p.value] ?? 1;
    if (s < score) return;
    out.push({ ...boxes[i], cls: background !== null && p.value > background ? p.value - 1 : p.value, score: s, label: p.label });
  });
  const ms = performance.now() - t0;
  return { boxes: nmsIou !== undefined ? nms(out, { iou: nmsIou }) : out, ms, perRegionMs: ms / Math.max(1, boxes.length) };
}
