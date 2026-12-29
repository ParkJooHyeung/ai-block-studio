import { describe, expect, it } from 'vitest';
import { LinearModel } from '../src';
import { ref, sample } from './helpers';

const study = sample('study_score');
const R = ref();

describe('N4 선형회귀 + 경사하강법 (Q1 기준값)', () => {
  it('최소제곱 해가 기준값과 같다', async () => {
    const m = new LinearModel({ learningRate: 0.1 });
    await m.step(study);
    const ins = await m.inspect();
    const ls = R.study_score_least_squares;
    expect(Math.abs(ins.leastSquares!.w - ls.w)).toBeLessThan(ls.tolerance.w);
    expect(Math.abs(ins.leastSquares!.b - ls.b)).toBeLessThan(ls.tolerance.b);
    expect(ins.leastSquares!.loss).toBeCloseTo(ls.mse, 2);
  });

  for (const [key, exp] of Object.entries<any>(R.study_score_gd.runs_from_zero)) {
    it(`경사하강법 ${key}`, async () => {
      const [, lr, steps] = key.match(/lr=([\d.]+),steps=(\d+)/)!;
      const m = new LinearModel({ learningRate: Number(lr) });
      const hist: any[] = [];
      const last = await m.fit(study, { epochs: Number(steps), onStep: (s) => hist.push(s) });
      expect(hist[0].loss).toBeCloseTo(exp.loss_first_step, 0);
      expect(!!last.diverged).toBe(exp.diverged);
      if (!exp.diverged) {
        expect(last.params!.w).toBeCloseTo(exp.w, 2);
        expect(last.params!.b).toBeCloseTo(exp.b, 2);
        expect(last.loss!).toBeCloseTo(exp.loss_after, 0);
      } else {
        // 발산하면 멈추고 값은 유한하게 남는다 (그림이 깨지지 않게)
        expect(Number.isFinite(last.params!.w)).toBe(true);
        expect(hist.length).toBeLessThanOrEqual(Number(steps));
      }
    });
  }

  it('path 와 lossSurface 가 같은 좌표계다', async () => {
    const m = new LinearModel({ learningRate: 0.1 });
    await m.fit(study, { epochs: 10 });
    const ins = await m.inspect({ lossSurface: { data: study, wMin: 0, wMax: 20, bMin: 0, bMax: 40, resolution: 21 } });
    expect(ins.path!.length).toBe(11);
    expect(ins.path![0]).toMatchObject({ w: 0, b: 0 });
    // 격자 (w=0,b=0) 손실 = path[0].loss
    expect(ins.lossSurface![0][0]).toBeCloseTo(ins.path![0].loss, 6);
    // [ib][iw]: w=10 (iw=10), b=20 (ib=10)
    expect(ins.lossSurface![10][10]).toBeCloseTo(m.lossOn(study, [10], 20), 6);
  });

  it('분류 데이터를 넣으면 한국어 오류', async () => {
    const m = new LinearModel();
    await expect(m.step(sample('fruit'))).rejects.toThrow(/회귀/);
  });
});

describe('v0.9.5 중학교: solver exact, 정답 없는 데이터', () => {
  it('키-발 크기 (x 150~180) 를 발산 없이 최소제곱으로 맞춘다', async () => {
    const { readFileSync } = await import('node:fs');
    const { datasetFromJSON, split } = await import('../src');
    const d = datasetFromJSON(JSON.parse(readFileSync(new URL('../../public/content/middle/datasets/foot_height.json', import.meta.url), 'utf8')));
    const { train } = split(d, 0.8, 42) as any;
    const m = new LinearModel({ solver: 'exact' });
    const s = await m.fit(train, { epochs: 50 });
    expect(s.diverged).toBeFalsy();
    expect(s.epoch).toBe(1);
    expect(s.params!.w).toBeCloseTo(1.461, 2);
    expect(s.params!.b).toBeCloseTo(10.001, 1);
  });
  it('sleep_habits (task clustering, y 없음) 를 한 클래스로 읽는다', async () => {
    const { readFileSync } = await import('node:fs');
    const { datasetFromJSON } = await import('../src');
    const d = datasetFromJSON(JSON.parse(readFileSync(new URL('../../public/content/middle/datasets/sleep_habits.json', import.meta.url), 'utf8')));
    expect(d.rows.length).toBe(120);
    expect(d.rows.every((r) => r.y === 0)).toBe(true);
    expect(d.features.length).toBe(3);
  });
});

describe('v0.9.7 초등 데이터: 정해 둔 나누기, 카드 글', () => {
  it('apples_red_only: split 칸을 따르고 card 를 남긴다', async () => {
    const { readFileSync } = await import('node:fs');
    const { datasetFromJSON, split } = await import('../src');
    const raw = JSON.parse(readFileSync(new URL('../../public/content/elementary/datasets/apples_red_only.json', import.meta.url), 'utf8'));
    const d = datasetFromJSON(raw);
    const { train, test } = split(d, 0.5, 7);
    expect(test.rows.length).toBe(raw.rows.filter((r: any) => r.split === 'test').length);
    expect(train.rows.length + test.rows.length).toBe(raw.rows.length);
    expect(test.rows.every((r) => r.split === 'test')).toBe(true);
    expect(typeof d.rows[0].card).toBe('string');
  });
});
