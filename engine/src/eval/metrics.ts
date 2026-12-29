import type { EvalResult, Prediction, TabularDataset } from '../types';
import { classNamesOf } from '../core/util';

export function accuracy(actual: number[], predicted: number[]): number {
  if (!actual.length) return 0;
  let c = 0;
  for (let i = 0; i < actual.length; i++) if (actual[i] === predicted[i]) c++;
  return c / actual.length;
}

/** confusion[실제][예측] */
export function confusionMatrix(actual: number[], predicted: number[], k: number): number[][] {
  const m = Array.from({ length: k }, () => new Array(k).fill(0));
  for (let i = 0; i < actual.length; i++) if (actual[i] < k && predicted[i] < k) m[actual[i]][predicted[i]]++;
  return m;
}

export function mse(actual: number[], predicted: number[]) {
  let s = 0;
  for (let i = 0; i < actual.length; i++) s += (actual[i] - predicted[i]) ** 2;
  return s / (actual.length || 1);
}

export function r2(actual: number[], predicted: number[]) {
  const m = actual.reduce((s, a) => s + a, 0) / (actual.length || 1);
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < actual.length; i++) {
    ssTot += (actual[i] - m) ** 2;
    ssRes += (actual[i] - predicted[i]) ** 2;
  }
  return ssTot === 0 ? 0 : 1 - ssRes / ssTot;
}

/** 모든 모델의 evaluate() 가 쓰는 공통 계산 */
export function buildEval(d: TabularDataset, preds: Prediction[], task: 'classification' | 'regression'): EvalResult {
  const actual = d.rows.map((r) => r.y);
  const predicted = preds.map((p) => p.value);
  if (task === 'regression') return { count: actual.length, mse: mse(actual, predicted), r2: r2(actual, predicted) };
  const classNames = classNamesOf(d);
  const res: EvalResult = {
    count: actual.length,
    accuracy: accuracy(actual, predicted),
    confusion: confusionMatrix(actual, predicted, classNames.length),
    classNames,
    mistakes: [],
  };
  res.items = actual.slice(0, 200).map((y, i) => ({ index: i, label: y, predicted: predicted[i], correct: y === predicted[i], ...(preds[i].probs ? { confidence: Math.round(Math.max(...preds[i].probs!) * 1000) / 1000 } : {}) }));
  for (let i = 0; i < actual.length && res.mistakes!.length < 50; i++)
    if (actual[i] !== predicted[i]) res.mistakes!.push({ x: d.rows[i].x, y: actual[i], predicted: predicted[i], index: i });
  if (classNames.length === 2) {
    const [[, fp], [fn, tp]] = res.confusion!;
    res.precision = tp + fp ? tp / (tp + fp) : 0;
    res.recall = tp + fn ? tp / (tp + fn) : 0;
  }
  if (d.rows.some((r) => r.group !== undefined)) {
    const g = new Map<string, { count: number; correct: number; pos: number; tp: number; predPos: number }>();
    d.rows.forEach((r, i) => {
      const k = r.group ?? '(없음)';
      const e = g.get(k) ?? { count: 0, correct: 0, pos: 0, tp: 0, predPos: 0 };
      e.count++;
      if (actual[i] === predicted[i]) e.correct++;
      if (actual[i] === 1) e.pos++;
      if (predicted[i] === 1) e.predPos++;
      if (actual[i] === 1 && predicted[i] === 1) e.tp++;
      g.set(k, e);
    });
    const binary = classNames.length === 2;
    res.groups = [...g.entries()]
      .sort((a, b) => a[0].localeCompare(b[0], 'ko'))
      .map(([name, v]) => ({
        name,
        count: v.count,
        share: v.count / actual.length,
        accuracy: v.correct / v.count,
        // v0.9 H11: 두 클래스일 때 집단별 재현율(진짜 양성 중 맞힌 비율)과 양성으로 고른 비율
        ...(binary ? { recall: v.pos ? v.tp / v.pos : 0, positiveRate: v.predPos / v.count } : {}),
      }));
    const accs = res.groups.map((x) => x.accuracy);
    res.groupGap = Math.max(...accs) - Math.min(...accs);
    res.groupAccuracyMin = Math.min(...accs);
  }
  return res;
}
