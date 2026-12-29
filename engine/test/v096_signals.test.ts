import { describe, expect, it } from 'vitest';
import { LinearModel, MLPModel, KNNModel, CNNModel, TreeModel, SignalTracker, biasSignal, overfitSignal, divergeSignal, SIGNAL_THRESHOLDS, xor, spiral, split } from '../src';
import { sample } from './helpers';

describe('v0.9.6 감지 이벤트', () => {
  it('발산: 학습률이 크면 fit 의 onStep 에 diverged strong 이 한 번 온다', async () => {
    const got: any[] = [];
    await new LinearModel({ learningRate: 5 }).fit(sample('study_score'), { epochs: 30, onStep: (s) => s.signals && got.push(...s.signals) });
    expect(got.filter((g) => g.kind === 'diverged')).toHaveLength(1);
    expect(got[0].level).toBe('strong');
  });
  it('발산 없음: 보통 학습률에서는 아무 이벤트도 없다', async () => {
    const got: any[] = [];
    await new LinearModel({ learningRate: 0.05 }).fit(sample('study_score'), { epochs: 50, onStep: (s) => s.signals && got.push(...s.signals) });
    expect(got).toHaveLength(0);
  });
  it('발산: NaN 과 10배 점프', () => {
    expect(divergeSignal(NaN, 1, 5)?.level).toBe('strong');
    expect(divergeSignal(11, 1, 5)?.kind).toBe('diverged');
    expect(divergeSignal(9, 1, 5)).toBeUndefined();
    expect(divergeSignal(100, 1, 1)).toBeUndefined();
  });
  it('과적합: 틈 0.1 mild, 0.2 strong, 회귀는 손실 비', () => {
    expect(overfitSignal({ train: 1, test: 0.95 })).toBeUndefined();
    expect(overfitSignal({ train: 1, test: 0.88 })?.level).toBe('mild');
    expect(overfitSignal({ train: 1, test: 0.7 })?.level).toBe('strong');
    expect(overfitSignal({ lossTrain: 1, lossTest: 5 })?.level).toBe('strong');
  });
  it('과적합: 작은 데이터에 큰 망을 오래 돌리면 학습 중에 감지된다', async () => {
    const d = spiral({ n: 300, noise: 0.15, seed: 3 });
    const { train, test } = split(d, 0.2, 42) as any;
    const got: any[] = [];
    await new MLPModel({ layers: [{ units: 64, activation: 'relu' }, { units: 64, activation: 'relu' }], learningRate: 0.02, seed: 1 }).fit(train, { epochs: 300, validation: test, onStep: (s) => s.signals && got.push(...s.signals) });
    expect(got.some((g) => g.kind === 'overfit')).toBe(true);
  }, 30000);
  it('과적합: 트래커는 3번 연속 넘어야 알리고, mild→strong 으로만 다시 알린다', () => {
    const t = new SignalTracker();
    const n = (e: number, a: number, v: number) => t.push({ epoch: e, loss: 0.1, accuracy: a, valAccuracy: v }).length;
    expect(n(3, 1, 0.85) + n(4, 1, 0.85)).toBe(0);
    expect(n(5, 1, 0.85)).toBe(1);
    expect(n(6, 1, 0.85)).toBe(0);
    expect(n(7, 1, 0.7)).toBe(1);
    expect(n(8, 1, 0.85)).toBe(0);
  });
  it('편향: 집단 정확도 차이 (M13 값: 0.115 mild, 0.297 strong), 작은 집단은 뺀다', () => {
    expect(biasSignal({ '1학년': 0.84, '3학년': 0.727 })?.level).toBe('mild');
    const s = biasSignal({ '1학년': 0.84, '3학년': 0.545 })!;
    expect([s.level, s.group]).toEqual(['strong', '3학년']);
    expect(biasSignal({ groups: [{ name: 'A', accuracy: 0.9, count: 40 }, { name: 'B', accuracy: 0, count: 2 }] })).toBeUndefined();
    expect(SIGNAL_THRESHOLDS.bias.gapStrong).toBe(0.2);
  });
});

describe('v0.9.6 구조 요약', () => {
  it('모든 모델이 같은 모양으로 준다', async () => {
    const m = new MLPModel({ layers: [{ units: 8, activation: 'relu' }, { units: 4, activation: 'tanh' }] });
    await m.fit(xor({ n: 40, noise: 0.05 }), { epochs: 1 });
    const s = (await m.inspect()).structure!;
    expect(s).toMatchObject({ type: 'mlp', layers: 2, neurons: [8, 4], activations: ['relu', 'tanh'], filters: [], dropout: [], k: null, depth: null });
    const k = new KNNModel({ k: 7 });
    await k.fit(xor({ n: 40, noise: 0.05 }));
    expect((await k.inspect()).structure!.k).toBe(7);
    const t = new TreeModel({});
    await t.fit(xor({ n: 40, noise: 0.05 }));
    expect((await t.inspect()).structure!.depth).toBe(3);
  });
  it('CNN: 설정이 없으면 기본 층에서 필터·드롭아웃을 읽는다', async () => {
    const c = new CNNModel({ blocks: [{ kind: 'conv', filters: 6, kernel: 5 }, { kind: 'pool', size: 2 }, { kind: 'dropout', rate: 0.3 }, { kind: 'flatten' }, { kind: 'dense', units: 32 }] });
    const s = (await c.inspect()).structure;
    expect(s).toMatchObject({ layers: 2, filters: [6], dropout: [0.3], neurons: [32] });
  });
});

describe('v0.9.6 대상 활동 값', () => {
  it('M3 깊이 8 (훈련 1.0, 테스트 0.9) 은 과적합 mild', () => {
    expect(overfitSignal({ train: 1, test: 0.9 })?.level).toBe('mild');
  });
});
