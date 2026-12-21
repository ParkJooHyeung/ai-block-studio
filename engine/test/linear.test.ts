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
