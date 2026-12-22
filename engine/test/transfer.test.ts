import { describe, expect, it } from 'vitest';
import { createModel, registerFeatureExtractor, type ImageDataset, type ImageInput } from '../src';

/** 색깔 사진 흉내: 빨강 계열 vs 파랑 계열 */
function img(r: number, g: number, b: number, noise: () => number): ImageInput {
  const w = 16, h = 16;
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    data[i * 4] = r + noise();
    data[i * 4 + 1] = g + noise();
    data[i * 4 + 2] = b + noise();
    data[i * 4 + 3] = 255;
  }
  return { width: w, height: h, data };
}

let seed = 1;
const noise = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 60;

// 테스트용 추출기: 평균 RGB (MobileNet 대신). 호출 횟수로 캐시 확인
let calls = 0;
registerFeatureExtractor('meanrgb', async () => ({
  name: 'meanrgb',
  embed: async (im) => {
    calls++;
    const s = [0, 0, 0];
    for (let i = 0; i < im.data.length; i += 4) for (let c = 0; c < 3; c++) s[c] += im.data[i + c] / 255;
    return s.map((v) => v / (im.width * im.height));
  },
}));

const ds: ImageDataset = {
  kind: 'image',
  name: '색 분류',
  classes: [
    { name: '빨강', samples: Array.from({ length: 20 }, () => img(200, 40, 40, noise)) },
    { name: '파랑', samples: Array.from({ length: 20 }, () => img(40, 40, 200, noise)) },
  ],
};

describe('N9 이미지 전이학습 (추출기 교체 가능)', () => {
  it('20장×2클래스를 학습하고 예측 막대를 돌려준다', async () => {
    const m = createModel('transfer', { featureExtractor: 'meanrgb', learningRate: 0.05 });
    const t = Date.now();
    const s = await m.fit(ds, { epochs: 50 });
    expect(Date.now() - t).toBeLessThan(3000);
    expect(s.accuracy).toBe(1);
    const p = await m.predict(img(210, 30, 50, noise));
    expect(p.label).toBe('빨강');
    expect(p.probs!.length).toBe(2);
    expect(calls).toBe(41); // 40장은 한 번씩만 추출 + 예측 1장
    const ev = await m.evaluate(ds);
    expect(ev.accuracy).toBe(1);
    expect(ev.classNames).toEqual(['빨강', '파랑']);
  });

  it('pixels 추출기도 동작 (tfjs 없이)', async () => {
    const m = createModel('transfer', { featureExtractor: 'pixels', learningRate: 0.05 });
    const s = await m.fit(ds, { epochs: 100 });
    expect(s.accuracy).toBeGreaterThan(0.85);
  });

  it('사진을 더 넣으면 다시 추출한다', async () => {
    const m = createModel('transfer', { featureExtractor: 'meanrgb' });
    await m.step(ds);
    const c0 = calls;
    ds.classes[0].samples.push(img(200, 40, 40, noise));
    await m.step(ds);
    expect(calls).toBe(c0 + 1);
  });

  it('빈 클래스와 표 데이터는 한국어 오류', async () => {
    const m = createModel('transfer', { featureExtractor: 'meanrgb' });
    await expect(m.fit({ kind: 'image', name: 'x', classes: [{ name: 'a', samples: [] }, { name: 'b', samples: [] }] })).rejects.toThrow(/사진이 없어요/);
    await expect(m.fit({ kind: 'table', name: 'x', features: ['a'], label: 'y', task: 'classification', rows: [{ x: [1], y: 0 }] })).rejects.toThrow(/사진 데이터/);
  });
});
