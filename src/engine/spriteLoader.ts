/** 콘텐츠 담당의 손글씨 숫자 파일(가로 784 × 세로 N 스프라이트 PNG + 라벨 JSON) → PixelDataset (가짜 엔진용) */
import type { PixelDataset } from './types';

const BASE = import.meta.env.BASE_URL;

export async function loadDigitSprite(): Promise<PixelDataset> {
  const meta = await (await fetch(`${BASE}content/high/datasets/history/digits.json`)).json();
  const blob = await (await fetch(`${BASE}content/high/datasets/history/${meta.image?.sprite ?? 'digits_images.png'}`)).blob();
  const bmp = await createImageBitmap(blob);
  const c = new OffscreenCanvas(bmp.width, bmp.height);
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(bmp, 0, 0);
  const px = ctx.getImageData(0, 0, bmp.width, bmp.height).data;
  const W = meta.image?.width ?? 28, H = meta.image?.height ?? 28, P = W * H;
  const labels: number[] = meta.labels;
  const rows = labels.map((y, i) => {
    const x = new Float32Array(P);
    for (let k = 0; k < P; k++) x[k] = px[(i * bmp.width + k) * 4] / 255;
    return { x, y };
  });
  return { kind: 'pixels', name: meta.title ?? '손글씨 숫자', width: W, height: H, channels: 1, classNames: meta.classes ?? [...'0123456789'], rows };
}
