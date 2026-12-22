import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  collectMetrics, createEngine, gradeChallenge, KMeansModel, KNNModel, logicGate, LogisticModel, makeFeature, minmax,
  normalize, PerceptronModel, selectFeatures, split, TreeModel, xor, featureStats, type TabularDataset,
} from '../src';
import { loadJSON, sample } from './helpers';

const here = dirname(fileURLToPath(import.meta.url));
const R = loadJSON(join(here, 'fixtures/priority1-reference-values.json'));
const fruit2 = () => selectFeatures(sample('fruit'), ['무게(g)', '당도(Brix)']);
const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;

describe('N3 결정트리 (H3)', () => {
  for (const [key, exp] of Object.entries<any>(R.H3_tree_fruit.results)) {
    it(`과일 ${key}: 30회 분할 평균이 기준 ±0.05`, async () => {
      const depth = Number(key.split('=')[1]);
      const tr: number[] = [];
      const te: number[] = [];
      for (let s = 0; s < 30; s++) {
        const { train, test } = split(fruit2(), 0.8, s + 1);
        const m = new TreeModel({ maxDepth: depth });
        tr.push((await m.fit(train)).accuracy!);
        te.push((await m.evaluate(test)).accuracy!);
      }
      expect(Math.abs(mean(tr) - exp.train_mean)).toBeLessThan(0.05);
      expect(Math.abs(mean(te) - exp.test_mean)).toBeLessThan(0.05);
    });
  }

  it('전체 데이터 깊이 2 트리의 뿌리 = 무게 <= 165.5', async () => {
    const m = new TreeModel({ maxDepth: 2 });
    await m.fit(fruit2());
    const ins = await m.inspect();
    expect(ins.tree!.featureName).toBe('무게(g)');
    expect(ins.tree!.threshold).toBeCloseTo(165.5, 6);
    expect(ins.tree!.samples).toBe(150);
    expect(ins.tree!.left!.depth).toBe(1);
    expect(ins.featureImportance!.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
  });

  it('깊이 0 은 잎 하나, 순수 노드는 나누지 않음, 결정 경계', async () => {
    const m = new TreeModel({ maxDepth: 0 });
    await m.fit(fruit2());
    expect((await m.inspect()).tree!.left).toBeUndefined();
    const g = new TreeModel({ maxDepth: 5 });
    await g.fit(logicGate('and'));
    const ins = await g.inspect({ grid: { xMin: 0, xMax: 1, yMin: 0, yMax: 1, resolution: 4 } });
    expect(ins.grid![3][3]).toBe(1);
    expect(ins.grid![0][0]).toBe(0);
  });

  it('회귀 데이터는 한국어 오류', async () => {
    await expect(new TreeModel().fit(sample('study_score'))).rejects.toThrow(/분류/);
  });
});

describe('N6 퍼셉트론 (H5)', () => {
  for (const [op, exp] of Object.entries<any>(R.H5_perceptron.results)) {
    it(`${op} 학습: 바퀴별 오류 수, 최종 가중치`, async () => {
      const m = new PerceptronModel();
      const d = logicGate(op as any);
      const steps = [];
      for (let i = 0; i < exp.errors_per_epoch.length; i++) steps.push(await m.step(d));
      const ins = await m.inspect();
      ins.linearModel!.weights.forEach((w, i) => expect(w).toBeCloseTo(exp.w[i], 9));
      expect(ins.linearModel!.bias).toBeCloseTo(exp.b, 9);
      expect(steps[steps.length - 1].accuracy).toBe(exp.accuracy);
      const firstConv = steps.findIndex((s) => s.converged);
      expect(firstConv === -1 ? null : firstConv + 1).toBe(exp.epochs_until_no_error);
    });
  }

  it('손으로 정한 가중치로 진리표 (학습 없이)', async () => {
    for (const [op, wb] of Object.entries<any>(R.H5_perceptron.manual_examples)) {
      const m = new PerceptronModel({ weights: wb.w, bias: wb.b });
      const ev = await m.evaluate(logicGate(op as any));
      expect(ev.accuracy).toBe(1);
      const tt = (await m.inspect()).truthTable!;
      expect(tt.map((r) => r.out)).toEqual(tt.map((r) => r.y));
    }
  });

  it('configure 로 가중치 덮어쓰기, fit 은 오류 0이면 멈춤', async () => {
    const m = new PerceptronModel();
    const s = await m.fit(logicGate('and'), { epochs: 50 });
    expect(s.epoch).toBe(4);
    m.configure({ weights: [1, 1], bias: -0.5 });
    expect((await m.evaluate(logicGate('or'))).accuracy).toBe(1);
  });

  it('3클래스 데이터는 한국어 오류', async () => {
    await expect(new PerceptronModel().fit(fruit2())).rejects.toThrow(/0과 1/);
  });
});

describe('N5 k-평균 (H10)', () => {
  for (const [key, exp] of Object.entries<any>(R.H10_kmeans_fruit.results)) {
    it(`과일 ${key}: 20개 시드 평균 순도·관성이 기준 범위`, async () => {
      const [, k, norm] = key.match(/k=(\d+),norm=(\w+)/)!;
      let d: TabularDataset = fruit2();
      if (norm === 'True') d = normalize(d).data;
      const pur: number[] = [];
      const ine: number[] = [];
      for (let s = 0; s < 20; s++) {
        const m = new KMeansModel({ clusters: Number(k), seed: s + 1 });
        const last = await m.fit(d, { epochs: 100 });
        expect(last.converged).toBe(true);
        const ev = await m.evaluate(d);
        pur.push(ev.accuracy!);
        ine.push(last.loss!);
        expect(ev.inertia).toBeCloseTo(last.loss!, 6);
      }
      // 초기 중심 난수가 기준값 생성기와 달라 평균 순도는 ±0.06,
      // 관성은 기준 평균보다 10% 넘게 나쁘지 않은지만 본다 (k=3 비정규화는 엔진이 더 낮은 관성 약 11.9만을 찾는다)
      expect(Math.abs(mean(pur) - exp.purity_mean)).toBeLessThan(0.06);
      expect(mean(ine)).toBeLessThan(exp.inertia_mean * 1.1);
    });
  }

  it('한 단계씩: 관성은 늘지 않고, centroidPath 는 반복마다 쌓인다', async () => {
    const m = new KMeansModel({ clusters: 3, seed: 3 });
    const d = normalize(fruit2()).data;
    let prev = Infinity;
    for (let i = 0; i < 5; i++) {
      const s = await m.step(d);
      expect(s.loss!).toBeLessThanOrEqual(prev + 1e-9);
      prev = s.loss!;
    }
    const ins = await m.inspect({ grid: { xMin: -2, xMax: 2, yMin: -2, yMax: 2, resolution: 8 } });
    expect(ins.centroidPath!.length).toBe(6);
    expect(ins.assignments!.length).toBe(150);
    expect(ins.grid!.length).toBe(8);
  });

  it('halfStep: 할당과 이동을 번갈아', async () => {
    const m = new KMeansModel({ clusters: 2, halfStep: true });
    const d = normalize(fruit2()).data;
    expect((await m.step(d)).phase).toBe('assign');
    expect((await m.step(d)).phase).toBe('update');
    expect((await m.inspect()).centroidPath!.length).toBe(2);
  });

  it('kmeans++ 와 점보다 많은 군집 오류', async () => {
    const m = new KMeansModel({ clusters: 3, init: 'kmeans++' });
    expect((await m.fit(normalize(fruit2()).data, { epochs: 50 })).converged).toBe(true);
    await expect(new KMeansModel({ clusters: 5 }).step(logicGate('and'))).rejects.toThrow(/나눌 수 없어요/);
  });
});

describe('N11 정규화·특징 만들기 (H13)', () => {
  for (const [key, exp] of Object.entries<any>(R.H13_scaling.results)) {
    it(`${key}: KNN5·트리3 테스트 평균 ±0.05`, async () => {
      const [ds, norm] = key.split(',');
      const base = selectFeatures(sample(ds), ['무게(g)', '당도(Brix)']);
      const knn: number[] = [];
      const tree: number[] = [];
      for (let s = 0; s < 30; s++) {
        let { train, test } = split(base, 0.8, s + 1);
        if (norm === 'standard') {
          const n = normalize(train);
          [train, test] = [n.data, normalize(test, n.stats).data];
        } else if (norm === 'minmax') {
          const n = minmax(train);
          [train, test] = [n.data, minmax(test, n.stats).data];
        }
        const a = new KNNModel({ k: 5 });
        await a.fit(train);
        knn.push((await a.evaluate(test)).accuracy!);
        const t = new TreeModel({ maxDepth: 3 });
        await t.fit(train);
        tree.push((await t.evaluate(test)).accuracy!);
      }
      expect(Math.abs(mean(knn) - exp.knn5_test_mean)).toBeLessThan(0.05);
      expect(Math.abs(mean(tree) - exp.tree3_test_mean)).toBeLessThan(0.05);
    });
  }

  it('XOR 에 x1×x2 를 더하면 깊이 1 트리가 풀린다', async () => {
    const exp = R.H13_feature_product_xor.results;
    const run = async (f: (d: TabularDataset) => TabularDataset) => {
      const acc: number[] = [];
      for (let s = 0; s < 10; s++) {
        const d = f(xor({ n: 300, noise: 0.05, seed: s + 1 }));
        const { train, test } = split(d, 0.8, s + 1);
        const t = new TreeModel({ maxDepth: 1 });
        await t.fit(train);
        acc.push((await t.evaluate(test)).accuracy!);
      }
      return mean(acc);
    };
    expect(await run((d) => d)).toBeLessThan(0.7);
    expect(Math.abs((await run((d) => selectFeatures(makeFeature(d, 'product', 'x1', 'x2'), ['x1×x2']))) - exp['x1*x2'].tree_depth1_test_mean)).toBeLessThan(0.05);
  });

  it('minmax 는 훈련 기준 0~1, 엔진 함수 이름', async () => {
    const e = createEngine();
    const d = fruit2();
    const { data, stats } = await e.minmax(d);
    const fs = featureStats(data);
    expect(fs[0].min).toBe(0);
    expect(fs[0].max).toBe(1);
    expect(stats.min[0]).toBe(featureStats(d)[0].min);
    const p = await e.addProductFeature(d, '무게(g)', '당도(Brix)');
    expect(p.features[2]).toBe('무게(g)×당도(Brix)');
    expect(p.rows[0].x[2]).toBeCloseTo(p.rows[0].x[0] * p.rows[0].x[1], 9);
    const st = await e.featureStats!(normalize(d).data);
    expect(st[0].mean).toBeCloseTo(0, 9);
    expect(st[0].std).toBeCloseTo(1, 9);
  });

  it('없는 특징·0으로 나누기는 한국어 오류', () => {
    expect(() => makeFeature(fruit2(), 'product', '색', '무게(g)')).toThrow(/특징이 없어요/);
    const z = { ...fruit2(), rows: [{ x: [1, 0], y: 0 }] };
    expect(() => makeFeature(z, 'ratio', '무게(g)', '당도(Brix)')).toThrow(/0인 행/);
  });
});

describe('N13 로지스틱 회귀 (H15)', () => {
  const H = R.H15_logistic_study_pass;
  const pass = sample('study_pass');

  for (const [key, exp] of Object.entries<any>(H.runs_from_zero)) {
    it(`study_pass ${key}`, async () => {
      const [, lr, steps] = key.match(/lr=([\d.]+),steps=(\d+)/)!;
      const m = new LogisticModel({ learningRate: Number(lr) });
      const s = await m.fit(pass, { epochs: Number(steps) });
      expect(s.params!.w).toBeCloseTo(exp.w, 2);
      expect(s.params!.b).toBeCloseTo(exp.b, 2);
      expect(s.loss!).toBeCloseTo(exp.loss, 3);
    });
  }

  it('최적점 근처, 판정 기준별 정밀도·재현율', async () => {
    const m = new LogisticModel({ learningRate: 3 });
    await m.fit(pass, { epochs: 1000 });
    for (const [t, exp] of Object.entries<any>(H.threshold_on_all_rows_at_optimum)) {
      m.configure({ threshold: Number(t) });
      const ev = await m.evaluate(pass);
      expect(ev.accuracy!).toBeCloseTo(exp.accuracy, 2);
      expect(ev.precision!).toBeCloseTo(exp.precision, 2);
      expect(ev.recall!).toBeCloseTo(exp.recall, 2);
    }
  });

  it('inspect: 경로, 시그모이드 곡선, 손실 곡면 (linear 과 같은 규칙)', async () => {
    const m = new LogisticModel({ learningRate: 1 });
    await m.fit(pass, { epochs: 20 });
    const ins = await m.inspect({ lossSurface: { data: pass, wMin: 0, wMax: 4, bMin: -8, bMax: 0, resolution: 9 } });
    expect(ins.path!.length).toBe(21);
    expect(ins.path![0]).toMatchObject({ w: 0, b: 0 });
    expect(ins.path![0].loss).toBeCloseTo(Math.log(2), 9);
    expect(ins.sigmoidCurve!.length).toBe(101);
    expect(ins.lossSurface![8][0]).toBeCloseTo(Math.log(2), 9); // w=0, b=0
    expect(ins.lossSurface![0][0]).toBeCloseTo(m.lossOn(pass, [0], -8), 9);
  });

  it('MSE 손실 선택, 3클래스 오류', async () => {
    const m = new LogisticModel({ loss: 'mse', learningRate: 1 });
    const s = await m.fit(pass, { epochs: 200 });
    expect(s.loss!).toBeLessThan(0.25);
    await expect(new LogisticModel().fit(fruit2())).rejects.toThrow(/두 가지/);
  });
});

describe('F11 도전 채점기', () => {
  it('H4 "30걸음 안에 손실 40 아래", 학습률에 따라 통과/실패', async () => {
    const card = { id: 'H4-c1', goals: [{ metric: 'stepsToLoss' as const, threshold: 40, op: '<=' as const, value: 30 }] };
    const e = createEngine({ sampleLoader: async () => loadJSON(join(here, '../../public/content/high/datasets/study_score.json')) });
    const study = await e.loadSample('study');
    const run = async (lr: number) => {
      const m = await e.createModel('linear', { learningRate: lr });
      const history: any[] = [];
      await m.fit(study, { epochs: 30, onStep: (s) => history.push(s) });
      return gradeChallenge(card, collectMetrics({ history }));
    };
    expect((await run(0.13)).passed).toBe(true);
    const fail = await run(0.05);
    expect(fail.passed).toBe(false);
    expect(fail.results[0].message).toMatch(/✘/);
  });

  it('여러 목표, 검증 손실 재상승, 없는 지표', () => {
    const history = [
      { epoch: 1, loss: 1, valLoss: 1.2, accuracy: 0.6 },
      { epoch: 2, loss: 0.5, valLoss: 0.8, accuracy: 0.8 },
      { epoch: 3, loss: 0.2, valLoss: 0.9, accuracy: 0.95 },
    ];
    const m = collectMetrics({ history, test: { count: 10, accuracy: 0.9 }, blocks: 6 });
    expect(m.valLossRise).toBeCloseTo(0.1, 9);
    expect(m.trainAccuracy).toBe(0.95);
    const r = gradeChallenge(
      {
        id: 'x',
        goals: [
          { metric: 'testAccuracy', op: '>=', value: 0.9 },
          { metric: 'blocks', op: '<=', value: 6 },
          { metric: 'valLossRise', op: '<=', value: 0.05 },
          { metric: 'valAccuracy', op: '>=', value: 0.8 },
        ],
      },
      m,
    );
    expect(r.results.map((x) => x.passed)).toEqual([true, true, false, false]);
    expect(r.results[0].message).toBe('✔ 테스트 정확도 90% 이상으로 (지금 90%)');
    expect(r.results[3].actual).toBeNull();
    expect(r.results[3].message).toMatch(/검증 데이터/);
    expect(r.passed).toBe(false);
  });
});

describe('Worker 로도 새 기능이 간다', () => {
  it('generate gate, tree inspect', async () => {
    const { exposeEngine, createWorkerEngine } = await import('../src/worker');
    const ch = new MessageChannel();
    exposeEngine({}, ch.port1 as any);
    ch.port1.start();
    ch.port2.start();
    const e = createWorkerEngine(ch.port2 as any);
    const d = await e.generate('gate_xor', { n: 0, noise: 0 });
    expect(d.rows.length).toBe(4);
    const p = await e.addProductFeature(d, '입력1', '입력2');
    // 깊이 2면 탐욕적 분할이 한 점을 놓친다 (75%). 깊이 3이면 모두 맞힌다
    const t = await e.createModel('tree', { maxDepth: 3 });
    expect((await t.fit(p)).accuracy).toBe(1);
    expect((await t.inspect()).tree!.samples).toBe(4);
    ch.port1.close();
    ch.port2.close();
  });
});
