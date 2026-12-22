import { describe, expect, it } from 'vitest';
import { MLPModel, Network, split, take, xor } from '../src';
import { sample } from './helpers';

describe('N7 소형 MLP', () => {
  it('역전파 기울기가 수치 미분과 같다', () => {
    const net = new Network([2, 3, 2], ['tanh'], 'softmax', 7);
    const X = [[0.3, -0.5], [0.9, 0.1], [-0.4, 0.7]];
    const Y = [0, 1, 1];
    const w0 = Float64Array.from(net.W[0]);
    // SGD 한 번 lr=1 → 변화량 = -평균 기울기
    const before = net.W.map((w) => Float64Array.from(w));
    net.trainEpoch(X, Y, { learningRate: 1, batchSize: 3, optimizer: 'sgd', l2: 0 });
    const analytic = Array.from(net.W[0]).map((v, i) => before[0][i] - v);
    net.W[0].set(w0);
    net.W[1].set(before[1]);
    net.B[0].fill(0);
    net.B[1].fill(0);
    const h = 1e-6;
    for (let i = 0; i < w0.length; i++) {
      net.W[0][i] = w0[i] + h;
      const lp = net.loss(X, Y).loss;
      net.W[0][i] = w0[i] - h;
      const lm = net.loss(X, Y).loss;
      net.W[0][i] = w0[i];
      expect(analytic[i]).toBeCloseTo((lp - lm) / (2 * h), 5);
    }
  });

  it('XOR 을 은닉층으로 푼다 (퍼셉트론 한계 넘기)', async () => {
    const m = new MLPModel({ layers: [{ units: 8, activation: 'tanh' }] });
    const s = await m.fit(xor({ n: 200, noise: 0.05 }), { epochs: 100 });
    expect(s.accuracy).toBeGreaterThan(0.95);
  });

  it('은닉층 없으면 XOR 을 못 푼다', async () => {
    const m = new MLPModel({ layers: [] });
    const s = await m.fit(xor({ n: 200, noise: 0.05 }), { epochs: 100 });
    expect(s.accuracy).toBeLessThan(0.75);
  });

  it('H6 나선 300점, 2-16-16-2 ReLU, Adam 0.03, 200에폭 → 90% 이상, 3초 안', async () => {
    const t = Date.now();
    const m = new MLPModel({ layers: [{ units: 16, activation: 'relu' }, { units: 16, activation: 'relu' }], learningRate: 0.03 });
    const s = await m.fit(sample('spiral_300'), { epochs: 200 });
    expect(s.accuracy).toBeGreaterThan(0.9);
    expect(Date.now() - t).toBeLessThan(3000);
  });

  it('H6 나선 2-8-8-2 Adam 0.03 은 SGD 보다 잘 배운다 (콘텐츠 기준)', async () => {
    const L = [{ units: 8, activation: 'relu' as const }, { units: 8, activation: 'relu' as const }];
    const adam = await new MLPModel({ layers: L }).fit(sample('spiral_300'), { epochs: 200 });
    const sgd = await new MLPModel({ layers: L, optimizer: 'sgd' }).fit(sample('spiral_300'), { epochs: 200 });
    expect(adam.accuracy!).toBeGreaterThan(sgd.accuracy!);
    expect(adam.accuracy!).toBeGreaterThan(0.8);
  });

  it('H7 과적합: 적은 데이터 + 큰 망은 검증 손실이 벌어지고, L2 가 그 차이를 줄인다', async () => {
    const moons = sample('moons_noisy_400');
    const { train, test } = split(moons, 0.5, 3);
    const small = take(train, 30, 1);
    const L = [{ units: 64, activation: 'relu' as const }, { units: 64, activation: 'relu' as const }];
    const a = await new MLPModel({ layers: L }).fit(small, { epochs: 300, validation: test });
    const b = await new MLPModel({ layers: L, l2: 0.01 }).fit(small, { epochs: 300, validation: test });
    const gapA = a.valLoss! - a.loss!;
    const gapB = b.valLoss! - b.loss!;
    expect(a.accuracy).toBeGreaterThan(0.95);
    expect(gapA).toBeGreaterThan(0.3);
    expect(gapB).toBeLessThan(gapA);
  });

  it('inspect: 구조, 가중치, 뉴런 출력, 결정 경계', async () => {
    const m = new MLPModel({ layers: [{ units: 4, activation: 'relu' }] });
    expect((await m.inspect()).architecture).toEqual([0, 4, 0]);
    await m.fit(xor({ n: 50, noise: 0 }), { epochs: 2 });
    const ins = await m.inspect({ activationsFor: [0.5, 0.5], grid: { xMin: -1, xMax: 1, yMin: -1, yMax: 1, resolution: 10 } });
    expect(ins.architecture).toEqual([2, 4, 2]);
    expect(ins.weights![0].length).toBe(4);
    expect(ins.weights![0][0].length).toBe(2);
    expect(ins.activations!.map((a) => a.length)).toEqual([2, 4, 2]);
    expect(ins.grid!.length).toBe(10);
    expect(ins.gridProb![0][0]).toBeGreaterThanOrEqual(0.5);
  });

  it('층 구성을 바꾸면 처음부터, 학습률만 바꾸면 이어서', async () => {
    const m = new MLPModel({ layers: [{ units: 4, activation: 'relu' }] });
    const d = xor({ n: 50, noise: 0 });
    await m.fit(d, { epochs: 3 });
    m.configure({ learningRate: 0.01 });
    expect((await m.step(d)).epoch).toBe(4);
    m.configure({ layers: [{ units: 6, activation: 'relu' }] });
    expect((await m.step(d)).epoch).toBe(1);
  });

  it('멈춤 신호로 중간에 멈춘다', async () => {
    const ac = new AbortController();
    const m = new MLPModel({ layers: [{ units: 4, activation: 'relu' }] });
    let n = 0;
    await m.fit(xor({ n: 50, noise: 0 }), { epochs: 100, signal: ac.signal, onStep: () => ++n === 5 && ac.abort() });
    expect(n).toBe(5);
  });

  it('회귀도 된다', async () => {
    const m = new MLPModel({ layers: [{ units: 8, activation: 'tanh' }], learningRate: 0.05 });
    const s = await m.fit(sample('study_score'), { epochs: 300 });
    expect(s.loss!).toBeLessThan(80);
  });
});
