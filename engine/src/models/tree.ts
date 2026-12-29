import { EngineError } from '../core/errors';
import { checkDim, classNamesOf, gridPoints, imageToVector, isImageInput, numClasses, requireTable, toGrid } from '../core/util';
import { buildEval } from '../eval/metrics';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, Row, StepInfo, TabularDataset, TreeNode } from '../types';
import { BaseModel, needNumber } from './base';

export function gini(counts: number[], n: number) {
  if (!n) return 0;
  let s = 1;
  for (const c of counts) s -= (c / n) ** 2;
  return s;
}

const countsOf = (rows: Row[], K: number) => {
  const c = new Array(K).fill(0);
  for (const r of rows) c[r.y]++;
  return c;
};

const argmaxFirst = (a: number[]) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);

/**
 * N3 결정트리 (CART, 분류). 지니 불순도가 가장 많이 줄어드는 (특징, 임계값)으로 나눈다.
 * 임계값 후보 = 정렬된 서로 다른 값의 중간점. x[feature] <= threshold 이면 왼쪽.
 * 동점이면 앞 특징, 작은 임계값. 나누지 않는 경우: 최대 깊이, minSamples 미만, 순수 노드, 개선 없음.
 */
export class TreeModel extends BaseModel {
  readonly type = 'tree' as const;
  readonly task = 'classification' as const;
  private root?: TreeNode;
  private data?: TabularDataset;
  private importance: number[] = [];

  protected validate(c: ModelConfig) {
    needNumber(c.maxDepth, '최대 깊이', 0, 12, true);
    needNumber(c.minSamples, '나눌 최소 샘플 수', 2, 10000, true);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.maxDepth !== b.maxDepth || a.minSamples !== b.minSamples;
  }

  reset() {
    this.root = undefined;
    this.epoch = 0;
  }

  async fit(data: Dataset, opts: { onStep?: (s: StepInfo) => void } = {}): Promise<StepInfo> {
    const s = await this.step(data);
    opts.onStep?.(s);
    return s;
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const d = requireTable(data, '결정트리');
    if (d.task !== 'classification') throw new EngineError('BAD_INPUT', '결정트리는 종류를 나누는(분류) 데이터에 써요.');
    this.data = d;
    const K = numClasses(d);
    this.importance = new Array(d.features.length).fill(0);
    this.root = this.grow(d.rows, 0, K, d);
    const tot = this.importance.reduce((a, b) => a + b, 0);
    this.importance = this.importance.map((v) => (tot > 0 ? v / tot : 0));
    this.epoch = 1;
    const info: StepInfo = { epoch: 1, accuracy: buildEval(d, d.rows.map((r) => this.predictRow(r.x)), 'classification').accuracy };
    if (opts.validation) {
      const v = requireTable(opts.validation, '검증');
      info.valAccuracy = buildEval(v, v.rows.map((r) => this.predictRow(r.x)), 'classification').accuracy;
    }
    return info;
  }

  private grow(rows: Row[], depth: number, K: number, d: TabularDataset): TreeNode {
    const counts = countsOf(rows, K);
    const n = rows.length;
    const g = gini(counts, n);
    const node: TreeNode = { gini: g, samples: n, counts, prediction: argmaxFirst(counts), depth };
    const maxDepth = this.config.maxDepth ?? 3;
    if (depth >= maxDepth || n < (this.config.minSamples ?? 2) || g === 0) return node;

    let best: { f: number; t: number; score: number } | undefined;
    for (let f = 0; f < d.features.length; f++) {
      const sorted = rows.slice().sort((a, b) => a.x[f] - b.x[f]);
      const left = new Array(K).fill(0);
      const right = counts.slice();
      for (let i = 0; i < n - 1; i++) {
        const y = sorted[i].y;
        left[y]++;
        right[y]--;
        const a = sorted[i].x[f];
        const b = sorted[i + 1].x[f];
        if (a === b) continue;
        const nl = i + 1;
        const score = (nl * gini(left, nl) + (n - nl) * gini(right, n - nl)) / n;
        if (!best || score < best.score - 1e-12) best = { f, t: (a + b) / 2, score };
      }
    }
    if (!best || best.score >= g - 1e-12) return node;
    const L = rows.filter((r) => r.x[best!.f] <= best!.t);
    const R = rows.filter((r) => r.x[best!.f] > best!.t);
    this.importance[best.f] += n * g - L.length * gini(countsOf(L, K), L.length) - R.length * gini(countsOf(R, K), R.length);
    node.feature = best.f;
    node.featureName = d.features[best.f];
    node.threshold = best.t;
    node.left = this.grow(L, depth + 1, K, d);
    node.right = this.grow(R, depth + 1, K, d);
    return node;
  }

  private leaf(x: number[]): TreeNode {
    let n = this.root!;
    while (n.left && n.right) n = x[n.feature!] <= n.threshold! ? n.left : n.right;
    return n;
  }

  private predictRow(x: number[]): Prediction {
    const l = this.leaf(x);
    return { value: l.prediction, probs: l.counts.map((c) => c / l.samples), label: classNamesOf(this.data!)[l.prediction] };
  }

  private trained() {
    if (!this.root || !this.data) throw new EngineError('NOT_TRAINED', '결정트리를 먼저 학습시키세요. ("학습하기" 블록)');
    return this.data;
  }

  async predict(x: number[] | ImageInput): Promise<Prediction> {
    const d = this.trained();
    if (isImageInput(x)) {
      // v0.9.7 그림으로 배운 모델이면 그림을 같은 방법으로 바꿔 받는다
      if (!d.imageSize) throw new EngineError('BAD_INPUT', '결정트리는 사진을 직접 받을 수 없어요.');
      x = imageToVector(x, d.imageSize);
    }
    checkDim(x, d.features.length, '예측');
    return this.predictRow(x);
  }

  async evaluate(data: Dataset): Promise<EvalResult> {
    const d = this.trained();
    const t = requireTable(data, '평가');
    if (t.features.length !== d.features.length) throw new EngineError('DIM_MISMATCH', '평가 데이터의 특징 수가 학습 데이터와 달라요.');
    return buildEval(t, t.rows.map((r) => this.predictRow(r.x)), 'classification');
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'tree', epoch: this.epoch };
    if (!this.root || !this.data) return out;
    out.tree = this.root;
    out.featureImportance = this.importance.slice();
    out.classNames = this.data.classNames;
    if (req.grid) {
      if (this.data.features.length !== 2)
        throw new EngineError('DIM_MISMATCH', `결정 경계는 특징이 2개일 때만 그릴 수 있어요. 지금은 ${this.data.features.length}개예요.`);
      const { n, pts } = gridPoints(req.grid);
      Object.assign(out, toGrid(n, pts.map((p) => this.predictRow(p).probs!)));
    }
    return out;
  }
}
