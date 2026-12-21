import { EngineError } from '../core/errors';
import { checkDim, gridPoints, isImageInput, numClasses, requireTable, toGrid } from '../core/util';
import { buildEval } from '../eval/metrics';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo, TabularDataset } from '../types';
import { BaseModel, needNumber } from './base';
import { DIVERGE_LOSS } from './linear';

export const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));

/**
 * N13 로지스틱 회귀 (H15, "확률 예측 모델"). 이진 분류: p = σ(w·x + b), p >= threshold(기본 0.5) 이면 클래스 1.
 * 손실 기본 = 평균 이진 교차엔트로피 −mean(y·ln p + (1−y)·ln(1−p)), 비교용 'mse' = mean((p − y)²).
 * 초기값 0, 전체 배치 경사하강, step() 한 번 = 1회, 기본 학습률 0.1. 특징 정규화 없음.
 */
export class LogisticModel extends BaseModel {
  readonly type = 'logistic' as const;
  readonly task = 'classification' as const;
  private w: number[] = [];
  private b = 0;
  private dim = 0;
  private data?: TabularDataset;
  private path: { w: number; b: number; loss: number }[] = [];
  private diverged = false;

  protected validate(c: ModelConfig) {
    needNumber(c.learningRate, '학습률', 0, 100);
    needNumber(c.threshold, '판정 기준 확률', 0, 1);
    if (c.loss && c.loss !== 'crossentropy' && c.loss !== 'mse') throw new EngineError('BAD_CONFIG', `손실 '${c.loss}'은(는) 지원하지 않아요.`);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    // 손실 함수를 바꾸면 경로 비교가 섞이지 않게 처음부터
    return (a.loss ?? 'crossentropy') !== (b.loss ?? 'crossentropy');
  }

  reset() {
    this.w = this.dim ? new Array(this.dim).fill(0) : [];
    this.b = 0;
    this.path = [];
    this.epoch = 0;
    this.diverged = false;
  }

  private bind(data: Dataset, who: string) {
    const d = requireTable(data, who);
    if (d.task !== 'classification' || numClasses(d) > 2 || d.rows.some((r) => r.y !== 0 && r.y !== 1))
      throw new EngineError('BAD_INPUT', '확률 예측 모델(로지스틱 회귀)은 두 가지로 나누는 데이터에 써요.');
    if (this.dim && d.features.length !== this.dim)
      throw new EngineError('DIM_MISMATCH', `이 모델은 특징 ${this.dim}개로 학습 중이에요. 처음부터 다시 실행하세요.`);
    if (!this.dim) {
      this.dim = d.features.length;
      this.w = new Array(this.dim).fill(0);
    }
    return d;
  }

  private p(x: number[], w = this.w, b = this.b) {
    let z = b;
    for (let j = 0; j < x.length; j++) z += w[j] * x[j];
    return sigmoid(z);
  }

  lossOn(d: TabularDataset, w = this.w, b = this.b) {
    const mse = this.config.loss === 'mse';
    let s = 0;
    for (const r of d.rows) {
      const p = this.p(r.x, w, b);
      s += mse ? (p - r.y) ** 2 : -(r.y ? Math.log(Math.max(p, 1e-15)) : Math.log(Math.max(1 - p, 1e-15)));
    }
    return s / d.rows.length;
  }

  private acc(d: TabularDataset) {
    return d.rows.filter((r) => (this.p(r.x) >= this.thr ? 1 : 0) === r.y).length / d.rows.length;
  }

  private get thr() {
    return this.config.threshold ?? 0.5;
  }

  private params() {
    return this.dim === 1 ? { w: this.w[0], b: this.b } : undefined;
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const d = this.bind(data, '확률 예측 모델');
    this.data = d;
    if (!this.diverged) {
      if (!this.path.length) this.path.push({ w: this.w[0] ?? 0, b: this.b, loss: this.lossOn(d) });
      const n = d.rows.length;
      const mse = this.config.loss === 'mse';
      const gw = new Array(this.dim).fill(0);
      let gb = 0;
      for (const r of d.rows) {
        const p = this.p(r.x);
        const g = mse ? 2 * (p - r.y) * p * (1 - p) : p - r.y;
        for (let j = 0; j < this.dim; j++) gw[j] += (g * r.x[j]) / n;
        gb += g / n;
      }
      const lr = this.config.learningRate ?? 0.1;
      const nw = this.w.map((v, j) => v - lr * gw[j]);
      const nb = this.b - lr * gb;
      this.epoch++;
      if (nw.some((v) => !Number.isFinite(v) || Math.abs(v) > DIVERGE_LOSS) || !Number.isFinite(nb)) this.diverged = true;
      else {
        this.w = nw;
        this.b = nb;
        this.path.push({ w: this.w[0], b: this.b, loss: this.lossOn(d) });
      }
    }
    const info: StepInfo = { epoch: this.epoch, loss: this.lossOn(d), accuracy: this.acc(d), params: this.params() };
    if (this.diverged) info.diverged = true;
    if (opts.validation) {
      const v = this.bind(opts.validation, '검증');
      info.valLoss = this.lossOn(v);
      info.valAccuracy = this.acc(v);
    }
    return info;
  }

  private predictRow(x: number[]): Prediction {
    const p = this.p(x);
    const v = p >= this.thr ? 1 : 0;
    return { value: v, probs: [1 - p, p], label: this.data?.classNames?.[v] ?? String(v) };
  }

  async predict(x: number[] | ImageInput): Promise<Prediction> {
    if (!this.dim) throw new EngineError('NOT_TRAINED', '확률 예측 모델을 먼저 학습시키세요.');
    if (isImageInput(x)) throw new EngineError('BAD_INPUT', '확률 예측 모델은 사진을 받을 수 없어요.');
    checkDim(x, this.dim, '예측');
    return this.predictRow(x);
  }

  async evaluate(data: Dataset): Promise<EvalResult> {
    if (!this.dim) throw new EngineError('NOT_TRAINED', '확률 예측 모델을 먼저 학습시키세요.');
    const d = this.bind(data, '평가');
    return { ...buildEval(d, d.rows.map((r) => this.predictRow(r.x)), 'classification'), mse: undefined };
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'logistic', epoch: this.epoch, path: this.path.slice() };
    if (!this.dim) return out;
    out.linearModel = { weights: this.w.slice(), bias: this.b };
    out.params = this.params();
    out.classNames = this.data?.classNames;
    if (this.dim === 1 && this.data) {
      const xs = this.data.rows.map((r) => r.x[0]);
      const lo = Math.min(...xs);
      const hi = Math.max(...xs);
      const pad = (hi - lo || 1) * 0.1;
      out.sigmoidCurve = Array.from({ length: 101 }, (_, i) => {
        const x = lo - pad + ((hi - lo + 2 * pad) * i) / 100;
        return { x, p: this.p([x]) };
      });
    }
    if (req.lossSurface) {
      const { data, wMin, wMax, bMin, bMax } = req.lossSurface;
      const d = this.bind(data, '손실 곡면');
      if (d.features.length !== 1) throw new EngineError('DIM_MISMATCH', '손실 등고선은 특징이 1개일 때만 그릴 수 있어요.');
      const n = Math.max(2, Math.min(120, Math.round(req.lossSurface.resolution)));
      out.lossSurface = [];
      for (let ib = 0; ib < n; ib++) {
        const b = bMin + (ib / (n - 1)) * (bMax - bMin);
        const row: number[] = [];
        for (let iw = 0; iw < n; iw++) row.push(this.lossOn(d, [wMin + (iw / (n - 1)) * (wMax - wMin)], b));
        out.lossSurface.push(row);
      }
    }
    if (req.grid) {
      if (this.dim !== 2) throw new EngineError('DIM_MISMATCH', '결정 경계는 특징이 2개일 때만 그릴 수 있어요.');
      const { n, pts } = gridPoints(req.grid);
      Object.assign(out, toGrid(n, pts.map((p) => this.predictRow(p).probs!)));
    }
    return out;
  }
}
