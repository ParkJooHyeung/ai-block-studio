import { readdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  collectMetrics, gradeChallenge, KMeansModel, LinearModel, LogisticModel, MLPModel, normalize, selectFeatures, split, take,
  type ChallengeCard, type StepInfo,
} from '../src';
import { loadJSON, sample } from './helpers';

const here = dirname(fileURLToPath(import.meta.url));
const dir = join(here, 'fixtures/activities');
const cards: ChallengeCard[] = readdirSync(dir).flatMap((f) => loadJSON(join(dir, f)).challenges ?? []);
const card = (id: string) => cards.find((c) => c.id === id)!;
const KNOWN = ['testAccuracy', 'trainAccuracy', 'valAccuracy', 'testMse', 'loss', 'valLoss', 'minValLoss', 'valLossRise', 'steps', 'stepsToLoss', 'blocks', 'diverged', 'inertia'];

async function train(model: { step: (d: any, o?: any) => Promise<StepInfo> }, d: any, n: number, validation?: any) {
  const history: StepInfo[] = [];
  for (let i = 0; i < n; i++) history.push(await model.step(d, { validation }));
  return history;
}

describe('콘텐츠 도전 카드 (content/high/activities 사본)', () => {
  it('모든 카드의 지표를 채점기가 안다', () => {
    expect(cards.length).toBe(20);
    for (const c of cards) for (const g of c.goals) {
      expect(KNOWN, `${c.id} ${g.metric}`).toContain(g.metric);
      if (g.metric === 'stepsToLoss') expect(g.threshold).toBeTypeOf('number');
    }
  });

  it('H4-c1: lr 0.14·0.15 통과, 0.1·0.12 실패, 0.17 발산 실패', async () => {
    const study = sample('study_score');
    const run = async (lr: number) => gradeChallenge(card('H4-c1'), collectMetrics({ history: await train(new LinearModel({ learningRate: lr }), study, 30) })).passed;
    expect(await run(0.14)).toBe(true);
    expect(await run(0.15)).toBe(true);
    expect(await run(0.1)).toBe(false);
    expect(await run(0.12)).toBe(false);
    expect(await run(0.17)).toBe(false);
  });

  it('H15-c1: 80% 분할 30회 중 lr 2.0 은 26회 근처, 0.5 는 거의 0회', async () => {
    const pass = sample('study_pass');
    const count = async (lr: number) => {
      let ok = 0;
      for (let s = 0; s < 30; s++) {
        const { train: tr } = split(pass, 0.8, s + 1);
        const h = await train(new LogisticModel({ learningRate: lr }), tr, 30);
        if (gradeChallenge(card('H15-c1'), collectMetrics({ history: h })).passed) ok++;
      }
      return ok;
    };
    expect(await count(0.5)).toBeLessThanOrEqual(2);
    // 분할 난수가 콘텐츠 생성기와 달라 ±5회
    expect(Math.abs((await count(2)) - 26)).toBeLessThanOrEqual(5);
  });

  it('H7-c1: L2 없으면 실패, 32-32 + L2 0.03 이면 통과', async () => {
    const { train: tr, test } = split(sample('moons_noisy_400'), 0.5, 3);
    const small = take(tr, 30, 1);
    const L = [{ units: 32, activation: 'relu' as const }, { units: 32, activation: 'relu' as const }];
    const g = async (l2: number) =>
      gradeChallenge(card('H7-c1'), collectMetrics({ history: await train(new MLPModel({ layers: L, l2 }), small, 200, test) }));
    expect((await g(0)).passed).toBe(false);
    expect((await g(0.03)).passed).toBe(true);
  });

  it('H10-c1: 정규화한 k=3 은 관성 95 이하·10단계 안, 정규화 없으면 실패', async () => {
    const f = selectFeatures(sample('fruit'), ['무게(g)', '당도(Brix)']);
    const g = async (d: any) => {
      const m = new KMeansModel({ clusters: 3, seed: 7 });
      const last = await m.fit(d, { epochs: 10 });
      const history = [last];
      history.length = last.epoch;
      history.fill(last);
      return gradeChallenge(card('H10-c1'), collectMetrics({ history, modelType: 'kmeans' }));
    };
    expect((await g(normalize(f).data)).passed).toBe(true);
    expect((await g(f)).passed).toBe(false);
  });

  it('블록 조건: 필수·금지 블록', () => {
    const r = gradeChallenge(card('H2-c2'), { testAccuracy: 0.93, blockTypes: ['data_sample', 'data_normalize', 'model_knn'] });
    expect(r.results[0].passed).toBe(true);
    expect(r.blocks[0]).toMatchObject({ rule: 'forbid', passed: false });
    expect(r.passed).toBe(false);
    // blockTypes 를 안 넘기면 블록 조건은 화면 몫
    expect(gradeChallenge(card('H2-c2'), { testAccuracy: 0.93 }).passed).toBe(true);
  });
});
