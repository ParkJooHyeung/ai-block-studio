import { EngineError } from '../core/errors';
import { checkDim, classNamesOf, gridPoints, imageToVector, isImageInput, numClasses, requireTable, toGrid } from '../core/util';
import { buildEval } from '../eval/metrics';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, Row, StepInfo, TabularDataset } from '../types';
import { BaseModel, needNumber } from './base';

/**
 * N2 K-최근접 이웃. "학습" = 훈련 데이터를 외우기.
 * 특징 정규화는 하지 않는다 (H2 "특징 크기 맞추기" 블록의 효과가 보여야 하므로).
 * 동점 투표는 더 가까운 이웃의 클래스를 고른다.
 */
export class KNNModel extends BaseModel {
  readonly type = 'knn' as const;
  private rows: Row[] = [];
  private data?: TabularDataset;

  protected validate(c: ModelConfig) {
    needNumber(c.k, 'K', 1, 500, true);
    if (c.distance && c.distance !== 'euclidean' && c.distance !== 'manhattan')
      throw new EngineError('BAD_CONFIG', `거리 방식 '${c.distance}'은(는) 지원하지 않아요.`);
  }

  get k() {
    return this.config.k ?? 3;
  }

  get task() {
    return this.data?.task ?? 'classification';
  }

  reset() {
    this.rows = [];
    this.data = undefined;
    this.epoch = 0;
  }

  async fit(data: Dataset, opts: { onStep?: (s: StepInfo) => void } = {}): Promise<StepInfo> {
    const s = await this.step(data);
    opts.onStep?.(s);
    return s;
  }

  async step(data: Dataset): Promise<StepInfo> {
    this.alive();
    const d = requireTable(data, '이웃 찾기 모델');
    this.data = d;
    this.rows = d.rows;
    this.epoch = 1;
    const info: StepInfo = { epoch: 1 };
    // 훈련 정확도 (자기 자신도 이웃에 포함되므로 K=1이면 100%: 수업에서 "외우기"를 보여줄 수 있다)
    if (d.rows.length <= 2000) {
      const ev = buildEval(d, d.rows.map((r) => this.predictRow(r.x)), d.task);
      if (d.task === 'classification') info.accuracy = ev.accuracy;
      else info.loss = ev.mse;
    }
    return info;
  }

  private dist(a: number[], b: number[]) {
    let s = 0;
    if (this.config.distance === 'manhattan') for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
    else {
      for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
      s = Math.sqrt(s);
    }
    return s;
  }

  private nearest(x: number[], k: number) {
    const ds = this.rows.map((r, index) => ({ index, distance: this.dist(x, r.x) }));
    ds.sort((a, b) => a.distance - b.distance || a.index - b.index);
    return ds.slice(0, Math.min(k, ds.length));
  }

  private predictRow(x: number[]): Prediction {
    const nb = this.nearest(x, this.k);
    const d = this.data!;
    if (d.task === 'regression') return { value: nb.reduce((s, n) => s + this.rows[n.index].y, 0) / nb.length };
    const K = numClasses(d);
    const votes = new Array(K).fill(0);
    const firstSeen = new Array(K).fill(Infinity);
    nb.forEach((n, rank) => {
      const y = this.rows[n.index].y;
      votes[y]++;
      firstSeen[y] = Math.min(firstSeen[y], rank);
    });
    let best = 0;
    for (let c = 1; c < K; c++)
      if (votes[c] > votes[best] || (votes[c] === votes[best] && firstSeen[c] < firstSeen[best])) best = c;
    return { value: best, probs: votes.map((v) => v / nb.length), label: classNamesOf(d)[best] };
  }

  private trained(): TabularDataset {
    if (!this.data) throw new EngineError('NOT_TRAINED', '이웃 찾기 모델을 먼저 학습시키세요. ("학습하기" 블록)');
    return this.data;
  }

  async predict(x: number[] | ImageInput): Promise<Prediction> {
    const d = this.trained();
    if (isImageInput(x)) {
      // v0.9.7 그림으로 배운 모델이면 그림을 같은 방법으로 바꿔 받는다
      if (!d.imageSize) throw new EngineError('BAD_INPUT', '이웃 찾기 모델은 사진을 직접 받을 수 없어요.');
      x = imageToVector(x, d.imageSize);
    }
    checkDim(x, d.features.length, '예측');
    return this.predictRow(x);
  }

  async predictBatch(xs: number[][]) {
    this.trained();
    return xs.map((x) => this.predictRow(x));
  }

  async evaluate(data: Dataset): Promise<EvalResult> {
    const d = this.trained();
    const t = requireTable(data, '평가');
    if (t.features.length !== d.features.length)
      throw new EngineError('DIM_MISMATCH', '평가 데이터의 특징 수가 학습 데이터와 달라요.');
    return buildEval(t, t.rows.map((r) => this.predictRow(r.x)), d.task);
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'knn', k: this.k, epoch: this.epoch };
    if (!this.data) return out;
    out.classNames = this.data.classNames;
    if (req.grid) {
      if (this.data.features.length !== 2)
        throw new EngineError('DIM_MISMATCH', `결정 경계는 특징이 2개일 때만 그릴 수 있어요. 지금은 ${this.data.features.length}개예요.`);
      const { n, pts } = gridPoints(req.grid);
      Object.assign(out, toGrid(n, pts.map((p) => this.predictRow(p).probs!)));
    }
    if (req.neighborsFor) {
      checkDim(req.neighborsFor, this.data.features.length, '이웃 보기');
      out.neighbors = this.nearest(req.neighborsFor, this.k).map((n) => ({
        x: this.rows[n.index].x,
        y: this.rows[n.index].y,
        distance: n.distance,
        index: n.index,
      }));
    }
    return out;
  }
}
