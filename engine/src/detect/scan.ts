import { EngineError } from '../core/errors';
import type { Box, ImageInput, ModelHandle } from '../types';

/** 0~1 픽셀 배열 그림 (PixelDataset 한 장) */
export interface PixelImage {
  x: Float32Array | number[];
  /** 없으면 정사각 흑백으로 본다 (PixelDataset 의 한 줄을 그대로 넘길 때) */
  width?: number;
  height?: number;
  channels?: 1 | 3;
}

function toRGBA(q: PixelImage): ImageInput {
  const side = Math.round(Math.sqrt(q.x.length));
  const p = { x: q.x, width: q.width ?? side, height: q.height ?? side, channels: q.channels ?? 1 };
  if (p.width * p.height * p.channels !== q.x.length) throw new EngineError('BAD_INPUT', '그림 크기(width, height)를 알 수 없어요.');
  const data = new Uint8ClampedArray(p.width * p.height * 4);
  for (let i = 0; i < p.width * p.height; i++) {
    for (let c = 0; c < 3; c++) data[i * 4 + c] = Math.round((p.channels === 1 ? p.x[i] : p.x[i * 3 + c]) * 255);
    data[i * 4 + 3] = 255;
  }
  return { width: p.width, height: p.height, data };
}

function crop(img: ImageInput, x: number, y: number, w: number, h: number): ImageInput {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let yy = 0; yy < h; yy++) {
    const sy = Math.min(img.height - 1, y + yy);
    for (let xx = 0; xx < w; xx++) {
      const sx = Math.min(img.width - 1, x + xx);
      const s = (sy * img.width + sx) * 4;
      data.set(img.data.subarray(s, s + 4), (yy * w + xx) * 4);
    }
  }
  return { width: w, height: h, data };
}

/**
 * T5 창 훑기: 분류 모델로 window×window 창을 stride 간격으로 옮기며 targetClass 확률을 잰다.
 * 반환: 점수 기준(score, 기본 0.5)을 넘은 창 상자(정리 전), 위치별 점수 지도 heat[행][열], 분류기를 부른 횟수, 걸린 시간.
 */
export async function scanWindows(
  model: Pick<ModelHandle, 'predict' | 'predictMany'>,
  image: ImageInput | PixelImage,
  opts: { window: number; stride: number; targetClass: number; score?: number },
): Promise<{ boxes: Box[]; heat: number[][]; checked: number; ms: number }> {
  const img = 'data' in image ? image : toRGBA(image);
  const win = Math.round(opts.window);
  const stride = Math.round(opts.stride);
  if (!(win >= 2 && win <= Math.min(img.width, img.height))) throw new EngineError('BAD_CONFIG', `창 크기는 2~${Math.min(img.width, img.height)} 사이여야 해요.`);
  if (!(stride >= 1)) throw new EngineError('BAD_CONFIG', '창 간격은 1 이상이어야 해요.');
  const t0 = performance.now();
  const heat: number[][] = [];
  const boxes: Box[] = [];
  const pos: [number, number][] = [];
  for (let y = 0; y + win <= img.height; y += stride) for (let x = 0; x + win <= img.width; x += stride) pos.push([x, y]);
  const crops = pos.map(([x, y]) => crop(img, x, y, win, win));
  // 계산은 창마다 분류기 한 번씩과 같다. 묶어서 보내는 것은 속도를 위해서일 뿐
  const preds = model.predictMany ? await model.predictMany(crops) : await Promise.all(crops.map((c) => model.predict(c)));
  const checked = pos.length;
  pos.forEach(([x, y], i) => {
    const p = preds[i];
    const s = p.probs?.[opts.targetClass] ?? (p.value === opts.targetClass ? 1 : 0);
    if (x === 0) heat.push([]);
    heat[heat.length - 1].push(s);
    if (s >= (opts.score ?? 0.5)) boxes.push({ x: x / img.width, y: y / img.height, w: win / img.width, h: win / img.height, cls: opts.targetClass, score: s });
  });
  return { boxes, heat, checked, ms: performance.now() - t0 };
}
