import { EngineError } from '../core/errors';
import { checkDim, isImageInput, requireTable } from '../core/util';
import { buildEval } from '../eval/metrics';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo, TabularDataset } from '../types';
import { BaseModel, needNumber } from './base';

/** 손실이 이 값을 넘거나 숫자가 아니면 발산으로 본다 (콘텐츠 기준값과 같은 1e6) */
export const DIVERGE_LOSS = 1e6;

/**
 * N4 선형회귀 + 경사하강법 ("직선 예측 모델").
 * 손실 = MSE = (1/n) Σ (ŷ - y)²  (1/2 없음). 초기값 w = 0, b = 0. 특징 정규화 없음.
 * step() 한 번 = 전체 배치 경사하강 1회. 이 정의로 study_score 데이터의 안정 학습률 한계는 약 0.163.
 */
export class LinearModel extends BaseModel {
  readonly type = 'linear' as const;
  readonly task = 'regression' as const;
  private w: number[] = [];
  private b = 0;
  private dim = 0;
  private data?: TabularDataset;
  private path: { w: number; b: number; loss: number }[] = [];
  private diverged = false;

  protected validate(c: ModelConfig) {
    needNumber(c.learningRate, '학습률', 0, 10);
    if (c.loss && c.loss !== 'mse') throw new EngineError('BAD_CONFIG', '직선 예측 모델의 손실은 평균제곱오차(mse)만 쓸 수 있어요.');
  }

  get learningRate() {
    return this.config.learningRate ?? 0.01;
  }

  reset() {
    this.w = this.dim ? new Array(this.dim).fill(0) : [];
    this.b = 0;
    this.path = [];
    this.epoch = 0;
    this.diverged = false;
  }

  private bind(data: Dataset): TabularDataset {
    const d = requireTable(data, '직선 예측 모델');
    if (d.task !== 'regression')
      throw new EngineError('BAD_INPUT', '직선 예측 모델은 숫자를 맞히는(회귀) 데이터에 써요. 분류 데이터에는 다른 모델을 고르세요.');
    if (this.dim && d.features.length !== this.dim)
      throw new EngineError('DIM_MISMATCH', `이 모델은 특징 ${this.dim}개로 학습 중이에요. 처음부터 다시 실행하세요.`);
    if (!this.dim) {
      this.dim = d.features.length;
      this.w = new Array(this.dim).fill(0);
    }
    this.data = d;
    return d;
  }

  private f(x: number[], w = this.w, b = this.b) {
    let s = b;
    for (let j = 0; j < x.length; j++) s += w[j] * x[j];
    return s;
  }

  lossOn(d: TabularDataset, w = this.w, b = this.b) {
    let s = 0;
    for (const r of d.rows) s += (this.f(r.x, w, b) - r.y) ** 2;
    return s / d.rows.length;
  }

  private params() {
    return this.dim === 1 ? { w: this.w[0], b: this.b } : undefined;
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const d = this.bind(data);
    if (this.diverged) return this.info(d, opts.validation);
    if (!this.path.length) this.path.push({ w: this.w[0] ?? 0, b: this.b, loss: this.lossOn(d) });
    if (this.config.solver === 'exact') {
      // v0.9.5 중학교 M5·M8 '학습하기': 경사하강 대신 최소제곱 정답으로 한 번에 맞춘다 (키 160cm 같은 큰 값에서도 발산 없음)
      const ls = this.leastSquares(d);
      this.w = ls.w;
      this.b = ls.b;
      this.epoch++;
      const loss = this.lossOn(d);
      this.path.push({ w: this.w[0], b: this.b, loss });
      return { ...this.info(d, opts.validation, loss), converged: true };
    }
    const n = d.rows.length;
    const gw = new Array(this.dim).fill(0);
    let gb = 0;
    for (const r of d.rows) {
      const e = this.f(r.x) - r.y;
      for (let j = 0; j < this.dim; j++) gw[j] += (2 / n) * e * r.x[j];
      gb += (2 / n) * e;
    }
    const lr = this.learningRate;
    const nw = this.w.map((v, j) => v - lr * gw[j]);
    const nb = this.b - lr * gb;
    const loss = this.lossOn(d, nw, nb);
    this.epoch++;
    if (!Number.isFinite(loss) || loss > DIVERGE_LOSS || nw.some((v) => !Number.isFinite(v))) {
      // 발산: 값은 마지막으로 유한했던 곳에 멈춰 두고 표시만 한다 (그림이 깨지지 않게)
      this.diverged = true;
      return { ...this.info(d, opts.validation), loss: Number.isFinite(loss) ? loss : Infinity, diverged: true };
    }
    this.w = nw;
    this.b = nb;
    this.path.push({ w: this.w[0], b: this.b, loss });
    return this.info(d, opts.validation, loss);
  }

  private info(d: TabularDataset, validation?: Dataset, loss = this.lossOn(d)): StepInfo {
    const s: StepInfo = { epoch: this.epoch, loss, params: this.params() };
    if (this.diverged) s.diverged = true;
    if (validation) s.valLoss = this.lossOn(requireTable(validation, '검증'));
    return s;
  }

  /** 최소제곱 정답 (정규방정식). 특징 1개면 공식, 여러 개면 가우스 소거 */
  leastSquares(d: TabularDataset): { w: number[]; b: number } {
    const p = d.features.length + 1;
    const A = Array.from({ length: p }, () => new Array(p + 1).fill(0));
    for (const r of d.rows) {
      const z = [...r.x, 1];
      for (let i = 0; i < p; i++) {
        for (let j = 0; j < p; j++) A[i][j] += z[i] * z[j];
        A[i][p] += z[i] * r.y;
      }
    }
    for (let i = 0; i < p; i++) A[i][i] += 1e-12;
    for (let c = 0; c < p; c++) {
      let piv = c;
      for (let r = c + 1; r < p; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
      [A[c], A[piv]] = [A[piv], A[c]];
      if (Math.abs(A[c][c]) < 1e-12) throw new EngineError('BAD_INPUT', '특징 값이 모두 같아서 직선을 하나로 정할 수 없어요.');
      for (let r = 0; r < p; r++) {
        if (r === c) continue;
        const f = A[r][c] / A[c][c];
        for (let k = c; k <= p; k++) A[r][k] -= f * A[c][k];
      }
    }
    const sol = A.map((row, i) => row[p] / row[i]);
    return { w: sol.slice(0, p - 1), b: sol[p - 1] };
  }

  async predict(x: number[] | ImageInput): Promise<Prediction> {
    if (isImageInput(x)) throw new EngineError('BAD_INPUT', '직선 예측 모델은 사진을 받을 수 없어요.');
    if (!this.dim) throw new EngineError('NOT_TRAINED', '직선 예측 모델을 먼저 학습시키세요.');
    checkDim(x, this.dim, '예측');
    return { value: this.f(x) };
  }

  async evaluate(data: Dataset): Promise<EvalResult> {
    const d = requireTable(data, '평가');
    if (!this.dim) throw new EngineError('NOT_TRAINED', '직선 예측 모델을 먼저 학습시키세요.');
    if (d.features.length !== this.dim) throw new EngineError('DIM_MISMATCH', '평가 데이터의 특징 수가 학습 데이터와 달라요.');
    return buildEval(d, d.rows.map((r) => ({ value: this.f(r.x) })), 'regression');
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'linear', params: this.params(), path: this.path.slice(), epoch: this.epoch };
    if (this.dim > 1) out.weights = [[[...this.w, this.b]]];
    if (this.data) {
      const ls = this.leastSquares(this.data);
      if (this.dim === 1) out.leastSquares = { w: ls.w[0], b: ls.b, loss: this.lossOn(this.data, ls.w, ls.b) };
    }
    if (req.lossSurface) {
      const { data, wMin, wMax, bMin, bMax } = req.lossSurface;
      const d = requireTable(data, '손실 곡면');
      if (d.features.length !== 1) throw new EngineError('DIM_MISMATCH', '손실 등고선은 특징이 1개일 때만 그릴 수 있어요.');
      const n = Math.max(2, Math.min(200, Math.round(req.lossSurface.resolution)));
      // 행 = b (bMin→bMax), 열 = w (wMin→wMax), 격자 칸의 가운데가 아니라 끝점 포함 (등고선 계산용)
      // 빠른 계산: L(w,b) = mean((wx+b-y)²) = w²Sxx + 2wbSx + b² - 2wSxy - 2bSy + Syy
      let Sx = 0, Sxx = 0, Sy = 0, Syy = 0, Sxy = 0;
      for (const r of d.rows) {
        const x = r.x[0];
        Sx += x; Sxx += x * x; Sy += r.y; Syy += r.y * r.y; Sxy += x * r.y;
      }
      const m = d.rows.length;
      Sx /= m; Sxx /= m; Sy /= m; Syy /= m; Sxy /= m;
      out.lossSurface = [];
      for (let ib = 0; ib < n; ib++) {
        const b = bMin + (ib / (n - 1)) * (bMax - bMin);
        const row: number[] = [];
        for (let iw = 0; iw < n; iw++) {
          const w = wMin + (iw / (n - 1)) * (wMax - wMin);
          row.push(w * w * Sxx + 2 * w * b * Sx + b * b - 2 * w * Sxy - 2 * b * Sy + Syy);
        }
        out.lossSurface.push(row);
      }
    }
    return out;
  }
}
