import { describe, expect, it } from 'vitest';
import {
  CNNModel,
  MLPModel,
  approxEpsilon,
  federatedTrain,
  generateClassRecords,
  generateGroupData,
  generateShapes,
  normalize,
  permutationImportance,
  privacySweep,
  resampleGroups,
  split,
  splitAny,
  splitClients,
  trainPrivate,
  createEngine,
  rebalanceGroups,
  watermark,
  removeWatermark,
} from '../src';

describe('v0.9 4단원: 공격과 설명', () => {
  it('cnn FGSM: eps 가 커질수록 정확도가 떨어지고, 노이즈는 ±eps, 강조 지도는 그림 크기', async () => {
    const d = generateShapes({ n: 240, size: 12, seed: 1 });
    const { train, test } = splitAny(d, 0.75);
    const m = new CNNModel({ blocks: [{ kind: 'conv', filters: 4, kernel: 3 }, { kind: 'pool', size: 2 }, { kind: 'flatten' }, { kind: 'dense', units: 16, activation: 'relu' }], learningRate: 0.005 });
    for (let e = 0; e < 8; e++) await m.step(train);
    const curve = await m.attackCurve(test, { eps: [0, 0.1, 0.3] });
    expect(curve[0].accuracy).toBeGreaterThan(0.6);
    expect(curve[2].accuracy).toBeLessThan(curve[0].accuracy - 0.3);
    const a = await m.attack(test.rows[0].x as number[], { eps: 0.1, label: test.rows[0].y });
    expect(a.width).toBe(12);
    expect(a.adversarial.length).toBe(144);
    expect(Math.max(...a.noise.map(Math.abs))).toBeLessThanOrEqual(0.1 + 1e-9);
    expect(Math.min(...a.adversarial)).toBeGreaterThanOrEqual(0);
    expect(a.after.probs!.length).toBe(3);
    const s = await m.saliency(test.rows[0].x as number[]);
    expect(s.map.length).toBe(144);
    expect(Math.max(...s.map)).toBeCloseTo(1);
    const adv = await m.attackData(train, { eps: 0.1, include: true });
    expect(adv.rows.length).toBe(train.rows.length * 2);
  }, 120000);

  it('mlp: 표 데이터 공격·강조, 순열 중요도, 집단별 재현율', async () => {
    const g = generateGroupData({ n: 400 });
    const { train, test } = split(g, 0.7);
    const { data: tr, stats } = normalize(train);
    const { data: te } = normalize(test, stats);
    const m = new MLPModel({ layers: [{ units: 16, activation: 'relu' }] });
    for (let e = 0; e < 30; e++) await m.step(tr);
    const ev = await m.evaluate(te);
    expect(ev.groups!.map((x) => x.name)).toEqual(['A', 'B']);
    expect(ev.groups![0].recall).toBeDefined();
    expect(ev.groups![0].share! + ev.groups![1].share!).toBeCloseTo(1);
    const imp = await permutationImportance(m, te, { repeats: 2 });
    expect(imp.features.map((f) => f.name)).toEqual(['공부 시간', '모의고사 점수']);
    expect(imp.features[0].importance).toBeGreaterThan(0.05);
    const curve = await m.attackCurve(te, { eps: [0, 0.5] });
    expect(curve[1].accuracy).toBeLessThan(curve[0].accuracy);
    const s = await m.saliency(te.rows[0].x);
    expect(s.features).toEqual(tr.features);
    const less = resampleGroups(train, { A: 0.25 });
    expect(less.rows.filter((r) => r.group === 'A').length).toBeLessThan(train.rows.filter((r) => r.group === 'A').length / 2);
    expect(generateGroupData({ includeGroup: true }).features).toEqual(['공부 시간', '모의고사 점수', '집단 B']);
  });
});

describe('v0.9 4단원: 개인정보 보호', () => {
  const d = generateClassRecords({});
  const { train, test } = split(d, 0.7);

  it('DP-SGD: 노이즈가 크면 ε 가 작아진다, 노이즈 0 은 ε 없음', async () => {
    const sw = await privacySweep(train, test, [0, 1, 8], { epochs: 10 });
    expect(sw[0].epsilon).toBeNull();
    expect(sw[1].epsilon!).toBeGreaterThan(sw[2].epsilon!);
    expect(sw[0].accuracy).toBeGreaterThan(0.6);
    const r = await trainPrivate(train, test, { noise: 1, epochs: 3 });
    expect(r.history.length).toBe(3);
    expect(approxEpsilon({ noise: 1, sampleRate: 0.1, steps: 100, delta: 1e-3 })).toBeGreaterThan(0);
  });

  it('연합학습: 반 4개, 평균 모델이 혼자 배운 반 대부분보다 낫다', async () => {
    expect(splitClients(train).map((c) => c.name)).toEqual(['1반', '2반', '3반', '4반']);
    const f = await federatedTrain(train, test, { rounds: 10 });
    expect(f.history.length).toBe(10);
    expect(f.history[0].clients.length).toBe(4);
    const worse = f.localOnly.filter((c) => c.accuracy < f.accuracy).length;
    expect(worse).toBeGreaterThanOrEqual(3);
    expect(f.central).toBeGreaterThan(0.7);
  });

  it('엔진 함수로도 부른다', async () => {
    const e = createEngine();
    const g = await e.generateClassRecords({ classes: 3, perClass: 20 });
    expect(new Set(g.rows.map((r) => r.group)).size).toBe(3);
  });
});

describe('v0.9 4단원: 콘텐츠 블록 맞춤', () => {
  it('비율 맞추기: 적은 집단을 복사해 30%', () => {
    const g = generateGroupData({ n: 300 });
    const r = rebalanceGroups(g, { ratio: 30 });
    const b = r.rows.filter((x) => x.group === 'B').length;
    expect(b / r.rows.length).toBeCloseTo(0.3, 1);
    expect(r.rows.filter((x) => x.group === 'A').length).toBe(g.rows.filter((x) => x.group === 'A').length);
  });

  it('워터마크: 한 클래스에만 점, 지우면 그 클래스만 남고 점이 없다', () => {
    const d = generateShapes({ n: 60, size: 12, seed: 2 });
    const w = watermark(d, { cls: d.classNames[1] });
    const marked = w.rows.filter((r) => r.marked);
    expect(marked.length).toBe(d.rows.filter((r) => r.y === 1).length);
    expect(marked[0].x[13]).toBe(1);
    const c = removeWatermark(w, { cls: 1 });
    expect(c.rows.every((r) => r.y === 1 && r.x[13] === 0)).toBe(true);
  });

  it('반 나누기 byclass, 연합학습 + DP, 집단 차이 지표, 적대적 학습 설정', async () => {
    const d = generateClassRecords({ skew: 0 });
    const parts = splitClients(d, { n: 3, mode: 'byclass' });
    expect(parts.length).toBe(3);
    expect(new Set(parts[0].data.rows.map((r) => r.y)).size).toBeLessThanOrEqual(2);
    const { train, test } = split(d, 0.7);
    const f = await federatedTrain(train, test, { clients: 3, mode: 'iid', rounds: 3, dp: { noise: 1, clip: 1 }, compare: false });
    expect(f.epsilon).toBeGreaterThan(0);
    expect(f.localOnly).toBeUndefined();
    expect(f.clients[0].classes.length).toBe(3);
    const g = generateGroupData({ n: 300 });
    const s = split(g, 0.7);
    const m = new MLPModel({ layers: [{ units: 8, activation: 'relu' }], adversarial: 0.1 });
    for (let e = 0; e < 3; e++) await m.step(s.train);
    const ev = await m.evaluate(s.test);
    expect(ev.groupGap).toBeGreaterThanOrEqual(0);
    expect(ev.groupAccuracyMin).toBeLessThanOrEqual(ev.accuracy!);
  });
});
