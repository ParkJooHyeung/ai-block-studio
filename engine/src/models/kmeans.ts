import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { checkDim, gridPoints, isImageInput, numClasses, requireTable, toGrid } from '../core/util';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo, TabularDataset } from '../types';
import { BaseModel, needNumber } from './base';

const sq = (a: number[], b: number[]) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return s;
};

/**
 * N5 k-평균 (H10). 정답(y) 없이 x 만 쓴다.
 * step() 한 번 = 할당(가장 가까운 중심) + 중심 이동(군집 평균). halfStep 이면 둘을 반 걸음씩 번갈아.
 * 첫 step 에서 중심을 고른다: 'random' = 시드 고정 무작위 점 k개, 'kmeans++'.
 * StepInfo.loss = 관성 = 군집 내 제곱합 (합계). 할당과 중심이 더 바뀌지 않으면 converged.
 * 빈 군집의 중심은 그 자리에 둔다.
 */
export class KMeansModel extends BaseModel {
  readonly type = 'kmeans' as const;
  readonly task = 'classification' as const;
  private centroids?: number[][];
  private assignments: number[] = [];
  private path: number[][][] = [];
  private phase: 'assign' | 'update' = 'assign';
  private data?: TabularDataset;
  private dim = 0;

  protected validate(c: ModelConfig) {
    needNumber(c.clusters, '군집 개수', 1, 50, true);
    if (c.init && c.init !== 'random' && c.init !== 'kmeans++') throw new EngineError('BAD_CONFIG', `첫 중심 고르기 '${c.init}'은(는) 지원하지 않아요.`);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.clusters !== b.clusters || a.init !== b.init || a.seed !== b.seed;
  }

  get k() {
    return this.config.clusters ?? 3;
  }

  reset() {
    this.centroids = undefined;
    this.assignments = [];
    this.path = [];
    this.phase = 'assign';
    this.epoch = 0;
    this.dim = 0;
  }

  private initCentroids(d: TabularDataset) {
    const X = d.rows.map((r) => r.x);
    if (X.length < this.k) throw new EngineError('BAD_CONFIG', `점이 ${X.length}개라 군집을 ${this.k}개로 나눌 수 없어요.`);
    const rng = new Rng(this.config.seed ?? 42);
    if ((this.config.init ?? 'random') === 'random') return rng.shuffle(X.map((_, i) => i)).slice(0, this.k).map((i) => X[i].slice());
    const C = [X[rng.int(X.length)].slice()];
    while (C.length < this.k) {
      const dist = X.map((x) => Math.min(...C.map((c) => sq(x, c))));
      const tot = dist.reduce((a, b) => a + b, 0);
      let r = rng.next() * tot;
      let i = 0;
      while (i < X.length - 1 && (r -= dist[i]) > 0) i++;
      C.push(X[i].slice());
    }
    return C;
  }

  private nearest(x: number[]) {
    let b = 0;
    let bd = Infinity;
    this.centroids!.forEach((c, i) => {
      const v = sq(x, c);
      if (v < bd) {
        bd = v;
        b = i;
      }
    });
    return b;
  }

  private inertia(d: TabularDataset) {
    let s = 0;
    d.rows.forEach((r, i) => (s += sq(r.x, this.centroids![this.assignments[i] ?? this.nearest(r.x)])));
    return s;
  }

  private assign(d: TabularDataset) {
    const next = d.rows.map((r) => this.nearest(r.x));
    const changed = next.length !== this.assignments.length || next.some((v, i) => v !== this.assignments[i]);
    this.assignments = next;
    return changed;
  }

  private update(d: TabularDataset) {
    const sums = this.centroids!.map(() => new Array(this.dim).fill(0));
    const cnt = new Array(this.k).fill(0);
    d.rows.forEach((r, i) => {
      const c = this.assignments[i];
      cnt[c]++;
      for (let j = 0; j < this.dim; j++) sums[c][j] += r.x[j];
    });
    let moved = false;
    this.centroids = this.centroids!.map((c, i) => {
      if (!cnt[i]) return c;
      const n = sums[i].map((v) => v / cnt[i]);
      if (n.some((v, j) => Math.abs(v - c[j]) > 1e-12)) moved = true;
      return n;
    });
    this.path.push(this.centroids.map((c) => c.slice()));
    return moved;
  }

  async step(data: Dataset): Promise<StepInfo> {
    this.alive();
    const d = requireTable(data, 'k-평균');
    if (this.dim && d.features.length !== this.dim) throw new EngineError('DIM_MISMATCH', `이 모델은 특징 ${this.dim}개로 군집 중이에요. 처음부터 다시 실행하세요.`);
    if (this.data && this.data !== d && this.data.rows.length !== d.rows.length) this.assignments = [];
    this.data = d;
    if (!this.centroids) {
      this.dim = d.features.length;
      this.centroids = this.initCentroids(d);
      this.path = [this.centroids.map((c) => c.slice())];
    }
    let converged = false;
    let phase: 'assign' | 'update' | undefined;
    if (this.config.halfStep) {
      phase = this.phase;
      if (phase === 'assign') {
        const changed = this.assign(d);
        converged = !changed && this.epoch > 0;
        this.phase = 'update';
      } else {
        this.update(d);
        this.phase = 'assign';
      }
    } else {
      const changed = this.assign(d);
      const moved = this.update(d);
      converged = !changed && !moved;
    }
    this.epoch++;
    const info: StepInfo = { epoch: this.epoch, loss: this.inertia(d), converged };
    if (phase) info.phase = phase;
    return info;
  }

  private ready() {
    if (!this.centroids) throw new EngineError('NOT_TRAINED', 'k-평균을 먼저 한 단계 이상 실행하세요.');
    return this.centroids;
  }

  async predict(x: number[] | ImageInput): Promise<Prediction> {
    this.ready();
    if (isImageInput(x)) throw new EngineError('BAD_INPUT', 'k-평균은 사진을 받을 수 없어요.');
    checkDim(x, this.dim, '군집 찾기');
    const c = this.nearest(x);
    return { value: c, label: `군집 ${c + 1}` };
  }

  /** 정답이 있는 데이터면 순도(군집마다 가장 많은 클래스를 맞힌 것으로 본 정확도)도 계산 */
  async evaluate(data: Dataset): Promise<EvalResult & { clusterSizes: number[]; inertia: number }> {
    this.ready();
    const d = requireTable(data, '평가');
    checkDim(d.rows[0].x, this.dim, '평가');
    const a = d.rows.map((r) => this.nearest(r.x));
    const sizes = new Array(this.k).fill(0);
    a.forEach((c) => sizes[c]++);
    let inertia = 0;
    d.rows.forEach((r, i) => (inertia += sq(r.x, this.centroids![a[i]])));
    const res: EvalResult & { clusterSizes: number[]; inertia: number } = { count: d.rows.length, clusterSizes: sizes, inertia, mse: inertia / d.rows.length };
    if (d.task === 'classification') {
      const K = numClasses(d);
      const tab = Array.from({ length: this.k }, () => new Array(K).fill(0));
      d.rows.forEach((r, i) => tab[a[i]][r.y]++);
      res.accuracy = tab.reduce((s, row) => s + Math.max(...row), 0) / d.rows.length;
      // confusion[클래스][군집]
      res.confusion = Array.from({ length: K }, (_, y) => tab.map((row) => row[y]));
      res.classNames = d.classNames;
    }
    return res;
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'kmeans', epoch: this.epoch, phase: this.phase };
    if (!this.centroids) return out;
    out.centroids = this.centroids.map((c) => c.slice());
    out.assignments = this.assignments.slice();
    out.centroidPath = this.path.map((p) => p.map((c) => c.slice()));
    if (req.grid) {
      if (this.dim !== 2) throw new EngineError('DIM_MISMATCH', '군집 지도는 특징이 2개일 때만 그릴 수 있어요.');
      const { n, pts } = gridPoints(req.grid);
      Object.assign(out, toGrid(n, pts.map((p) => {
        const c = this.nearest(p);
        return this.centroids!.map((_, i) => (i === c ? 1 : 0));
      })));
    }
    return out;
  }
}
