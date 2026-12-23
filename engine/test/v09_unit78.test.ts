import { describe, expect, it } from 'vitest';
import { readFileSync } from 'fs';
import { join } from 'path';
import {
  activeLearning, cleanDuplicates, cleaningEval, cleanLabels, cleanMissing, cleanUnits, createEngine, dataIssues, datasetFromJSON, dirtyTableFromJSON,
  labelAgreement, labelNoise, labelsFromJSON, labelVote, ratingsFromJSON, ratingsNewItems, ratingsSplit, recContent, recEval, recMF, recNeighbors,
  recPopular, recProfile, recRecommend, recUserCF, useLabels,
} from '../src';

const J = (n: string) => JSON.parse(readFileSync(join(__dirname, 'fixtures', `${n}.json`), 'utf8'));

describe('v0.9 7단원 추천 (콘텐츠 시험 칸 test 표시 = 기준값과 같음)', () => {
  const books = ratingsFromJSON(J('books'));
  const { train, test } = ratingsSplit(books, 80);
  it('기준 추천·이웃·콘텐츠 기반 (H34, H35)', () => {
    expect(test.ratings.length).toBe(214);
    expect(recEval(recPopular(train, { kind: 'mean' }), train, test).rmse).toBeCloseTo(1.095, 2);
    const pop = recEval(recPopular(train), train, test);
    expect(pop.rmse).toBeCloseTo(1.044, 2);
    expect(pop.hitAt5).toBeCloseTo(0.459, 2);
    const cf = recEval(recUserCF(train, { k: 10 }), train, test);
    expect(cf.rmse).toBeCloseTo(0.946, 2);
    expect(cf.hitAt5).toBeCloseTo(0.639, 2);
    const ct = recEval(recContent(train), train, test);
    expect(ct.rmse).toBeCloseTo(0.891, 2);
    const ni = ratingsNewItems(train, test, { n: 6 });
    expect(ni.newItems).toEqual([0, 7, 14, 21, 28, 35]);
    expect(recEval(recContent(ni.train), ni.train, ni.test).rmse).toBeCloseTo(0.811, 2);
    expect(recNeighbors(train, { user: 0, k: 3 }).length).toBe(3);
    expect(recProfile(train, { user: 0 }).length).toBe(6);
  });
  it('행렬 분해·다양성 재정렬 (H36, H37)', () => {
    const m = recMF(train, { dim: 4, epochs: 30, seed: 0 });
    const e0 = recEval(m, train, test);
    expect(e0.rmse).toBeLessThan(0.97);
    expect(m.itemMap!.length).toBe(42);
    expect(m.genrePurity!).toBeGreaterThan(0.4);
    const e1 = recEval(m, train, test, { lambda: 1 });
    expect(e1.genreDiversity).toBeGreaterThan(e0.genreDiversity + 1);
    const r = recRecommend(m, train, { user: 3, n: 5, lambda: 2 });
    expect(new Set(r.map((x) => x.genre)).size).toBe(5);
  });
});

describe('v0.9 8단원 라벨링·정제·능동 학습', () => {
  const L = labelsFromJSON(J('fruit_labels'));
  const fruit = datasetFromJSON(J('fruit'));
  it('라벨 일치도·다수결 (H38 기준값과 같음)', () => {
    expect(labelAgreement(L, '가', '나').kappa).toBeCloseTo(0.73, 2);
    expect(labelAgreement(L, '가', '다').kappa).toBeCloseTo(0.512, 2);
    expect(labelAgreement(L, '다', 'truth').agreement).toBeCloseTo(0.72, 2);
    expect(labelVote(L).accuracy).toBeCloseTo(0.98, 2);
    const d = useLabels(fruit, L, '다');
    expect(d.rows.filter((r, i) => r.y !== fruit.rows[i].y).length).toBe(42);
  });
  it('라벨 잡음 (H41)', () => {
    const n = labelNoise(fruit, { rate: 0.2 });
    expect(n.flipped.length).toBe(30);
    expect(n.rows.filter((r, i) => r.y !== fruit.rows[i].y).length).toBe(30);
  });
  it('지저분한 데이터 고치기 (H40)', () => {
    const dirty = dirtyTableFromJSON(J('fruit_dirty'));
    const is = dataIssues(dirty);
    expect(is.duplicates).toBe(15);
    expect(is.unknownLabels.map((u) => u.label).sort()).toEqual(['귤 ', '베', '사괴'].sort());
    let d = cleanDuplicates(dirty);
    d = cleanUnits(d, { feature: 0, below: 5, times: 1000 });
    const fixed = cleanLabels(d);
    expect(fixed.fixes.map((f) => f.to).sort()).toEqual(['귤', '배', '사과'].sort());
    expect(fixed.classNames).toEqual(['사과', '귤', '배']);
    d = cleanMissing(fixed, 'mean');
    expect(d.rows.length).toBe(150);
    expect(d.rows.some((r) => r.x.some(Number.isNaN))).toBe(false);
    expect(cleanMissing(fixed, 'drop').rows.length).toBe(135);
    const ev = cleaningEval(d, fruit, { seeds: 3 });
    expect(ev.accuracy).toBeGreaterThan(0.9);
  });
  it('능동 학습 (H39): 곡선과 질문한 점', () => {
    const moons = datasetFromJSON(J('moons_noisy_400'));
    const r = activeLearning(moons, { strategy: 'uncertain', budget: 30, seed: 1 });
    expect(r.labels).toBe(30);
    expect(r.curve[0].labels).toBe(6);
    expect(r.curve.length).toBe(7);
    expect(r.queries[0].length).toBe(4);
    expect(r.test.length).toBe(100);
  });
  it('엔진 함수', async () => {
    const e = createEngine();
    expect((await e.labelVote(L)).accuracy).toBeCloseTo(0.98, 2);
  });
});
