import type { Box } from '../types';

/** 상자 유틸 (N17). 좌표는 0~1 정규화, (x, y) = 왼쪽 위 */

export function area(b: Box) {
  return Math.max(0, b.w) * Math.max(0, b.h);
}

/** 두 상자가 겹친 넓이 / 합친 넓이 (0~1) */
export function iou(a: Box, b: Box): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const uni = area(a) + area(b) - inter;
  return uni > 0 ? inter / uni : 0;
}

/** 가운데 좌표 (cx, cy, w, h) → 왼쪽 위 상자 */
export function fromCenter(cx: number, cy: number, w: number, h: number, cls = 0, score?: number): Box {
  const b: Box = { x: cx - w / 2, y: cy - h / 2, w, h, cls };
  if (score !== undefined) b.score = score;
  return b;
}

/** 픽셀 좌표 ↔ 정규화 좌표 */
export function toPixels(b: Box, width: number, height: number): Box {
  return { ...b, x: b.x * width, y: b.y * height, w: b.w * width, h: b.h * height };
}
export function fromPixels(b: Box, width: number, height: number): Box {
  return { ...b, x: b.x / width, y: b.y / height, w: b.w / width, h: b.h / height };
}

/** 상자를 0~1 안으로 자르기 */
export function clip(b: Box): Box {
  const x1 = Math.min(1, Math.max(0, b.x));
  const y1 = Math.min(1, Math.max(0, b.y));
  const x2 = Math.min(1, Math.max(0, b.x + b.w));
  const y2 = Math.min(1, Math.max(0, b.y + b.h));
  return { ...b, x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
}

/**
 * 겹친 상자 정리 (NMS). 점수 높은 순으로 고르고, 이미 고른 상자와 IoU 가 기준을 넘게 겹치면 버린다.
 * score 기준 미만 상자는 먼저 뺀다. perClass(기본 true)면 같은 클래스끼리만 비교한다.
 */
export function nms(boxes: Box[], opts: { iou?: number; score?: number; perClass?: boolean; maxBoxes?: number } = {}): Box[] {
  const thr = opts.iou ?? 0.5;
  const minScore = opts.score ?? 0;
  const perClass = opts.perClass ?? true;
  const sorted = boxes.filter((b) => (b.score ?? 1) >= minScore).sort((a, b) => (b.score ?? 1) - (a.score ?? 1));
  const keep: Box[] = [];
  for (const b of sorted) {
    if (keep.some((k) => (!perClass || k.cls === b.cls) && iou(k, b) > thr)) continue;
    keep.push(b);
    if (opts.maxBoxes && keep.length >= opts.maxBoxes) break;
  }
  return keep;
}

/**
 * 탐지 평가 (IoU 기준 기본 0.5): 점수 높은 예측부터, 같은 클래스의 아직 짝짓지 않은 정답 중 IoU 가 가장 큰 것과 짝짓는다.
 * precision = 맞은 예측 / 전체 예측, recall = 찾은 정답 / 전체 정답, meanIoU = 짝지은 쌍의 평균 IoU.
 */
export function matchDetections(preds: Box[][], truths: Box[][], iouThr = 0.5) {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let iouSum = 0;
  preds.forEach((ps, n) => {
    const ts = truths[n] ?? [];
    const used = new Array(ts.length).fill(false);
    for (const p of ps.slice().sort((a, b) => (b.score ?? 1) - (a.score ?? 1))) {
      let best = -1;
      let bi = 0;
      ts.forEach((t, j) => {
        if (used[j] || t.cls !== p.cls) return;
        const v = iou(p, t);
        if (v > bi) {
          bi = v;
          best = j;
        }
      });
      if (best >= 0 && bi >= iouThr) {
        used[best] = true;
        tp++;
        iouSum += bi;
      } else fp++;
    }
    fn += used.filter((u) => !u).length;
  });
  return {
    tp,
    fp,
    fn,
    precision: tp + fp ? tp / (tp + fp) : 0,
    recall: tp + fn ? tp / (tp + fn) : 0,
    meanIoU: tp ? iouSum / tp : 0,
  };
}
