import { describe, expect, it } from 'vitest';
import { createEngine, KNNModel, normalize, selectFeatures, split } from '../src';
import { ref, sample } from './helpers';

const fruit = sample('fruit');
const R = ref().fruit_knn_accuracy_on_2_features;

describe('N2 KNN', () => {
  for (const [key, exp] of Object.entries<any>(R.results)) {
    it(`과일 2특징 ${key}: 30회 분할 평균이 기준 범위`, async () => {
      const [, k, norm] = key.match(/k=(\d+),norm=(\w+)/)!;
      const d = selectFeatures(fruit, R.features);
      const accs: number[] = [];
      for (let s = 0; s < 30; s++) {
        let { train, test } = split(d, 0.8, s + 1);
        if (norm === 'True') {
          const n = normalize(train);
          train = n.data;
          test = normalize(test, n.stats).data;
        }
        const m = new KNNModel({ k: Number(k) });
        await m.fit(train);
        accs.push((await m.evaluate(test)).accuracy!);
      }
      const mean = accs.reduce((a, b) => a + b, 0) / accs.length;
      // 분할 난수가 달라 평균은 ±0.05 안에서 맞는지만 본다
      expect(Math.abs(mean - exp.mean)).toBeLessThan(0.05);
    });
  }

  it('정규화가 정확도를 올린다 (H2 핵심 관찰)', async () => {
    const d = selectFeatures(fruit, R.features);
    let raw = 0;
    let nrm = 0;
    for (let s = 0; s < 20; s++) {
      const { train, test } = split(d, 0.8, s + 100);
      const m1 = new KNNModel({ k: 5 });
      await m1.fit(train);
      raw += (await m1.evaluate(test)).accuracy!;
      const n = normalize(train);
      const m2 = new KNNModel({ k: 5 });
      await m2.fit(n.data);
      nrm += (await m2.evaluate(normalize(test, n.stats).data)).accuracy!;
    }
    expect(nrm).toBeGreaterThan(raw + 0.05 * 20);
  });

  it('결정 경계 격자와 이웃', async () => {
    const e = createEngine();
    const d = await e.generate('blobs', { n: 100, noise: 0.1 });
    const m = await e.createModel('knn', { k: 3 });
    const s = await m.fit(d);
    expect(s.accuracy).toBeGreaterThan(0.95);
    const ins = await m.inspect({ grid: { xMin: -1, xMax: 1, yMin: -1, yMax: 1, resolution: 20 }, neighborsFor: [0.3, 0.3] });
    expect(ins.grid!.length).toBe(20);
    expect(ins.grid![0].length).toBe(20);
    expect(ins.neighbors!.length).toBe(3);
    expect(ins.neighbors![0].distance).toBeLessThanOrEqual(ins.neighbors![2].distance);
  });

  it('K=1 은 훈련 정확도 100%', async () => {
    const m = new KNNModel({ k: 1 });
    expect((await m.fit(selectFeatures(fruit, R.features))).accuracy).toBe(1);
  });

  it('잘못된 K 는 한국어 오류', () => {
    expect(() => new KNNModel({ k: 0 })).toThrow(/K 값은/);
  });

  it('학습 전 예측은 NOT_TRAINED', async () => {
    await expect(new KNNModel().predict([1, 2])).rejects.toMatchObject({ code: 'NOT_TRAINED' });
  });
});

describe('H2 섞는 순서 45 (QA 2026-12-21 1번)', () => {
  // 화면 순서와 같게: 특징 고르기 → (정규화) → 나누기(시드 45) → KNN
  const run = async (norm: boolean, k: number) => {
    let d = selectFeatures(sample('fruit'), ['무게(g)', '당도(Brix)']);
    if (norm) d = normalize(d).data;
    const { train, test } = split(d, 0.8, 45);
    const m = new KNNModel({ k });
    await m.fit(train);
    return (await m.evaluate(test)).accuracy!;
  };
  it('정규화 전 0.80, 후 K3 1.00 · K5 0.967', async () => {
    expect(await run(false, 3)).toBeCloseTo(0.8, 3);
    expect(await run(false, 5)).toBeCloseTo(0.8, 3);
    expect(await run(true, 3)).toBeCloseTo(1.0, 3);
    expect(await run(true, 5)).toBeCloseTo(0.967, 2);
  });
});
