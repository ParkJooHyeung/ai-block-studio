import { EngineError } from '../core/errors';
import { checkDim, gridPoints, isImageInput, numClasses, requireTable, toGrid } from '../core/util';
import { buildEval } from '../eval/metrics';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo, TabularDataset } from '../types';
import { BaseModel, needNumber } from './base';

/**
 * N6 퍼셉트론 (H5). 출력 = (z = w·x + b >= 0) ? 1 : 0.
 * 학습 규칙: 데이터 순서대로 한 행씩 w += lr·(y − 출력)·x, b += lr·(y − 출력). step() 한 번 = 한 바퀴.
 * weights·bias 를 config 로 주면 그 값에서 시작하고, configure 로 바꾸면 지금 값을 덮어쓴다 (손으로 맞추기).
 * 학습 없이도 weights 만 있으면 예측·진리표가 된다.
 */
export class PerceptronModel extends BaseModel {
  readonly type = 'perceptron' as const;
  readonly task = 'classification' as const;
  private w?: number[];
  private b = 0;
  private data?: TabularDataset;

  constructor(config: ModelConfig = {}) {
    super(config);
    this.reset();
  }

  protected validate(c: ModelConfig) {
    needNumber(c.learningRate, '학습률', 0, 10);
    needNumber(c.bias, '편향', -1e6, 1e6);
    if (c.weights !== undefined) {
      if (!Array.isArray(c.weights) || !c.weights.length) throw new EngineError('BAD_CONFIG', '가중치는 숫자 목록이어야 해요.');
      c.weights.forEach((v, i) => needNumber(v, `가중치 ${i + 1}`, -1e6, 1e6));
    }
  }

  configure(patch: Partial<ModelConfig>) {
    super.configure(patch);
    if (patch.weights !== undefined) this.w = patch.weights.slice();
    if (patch.bias !== undefined) this.b = patch.bias;
  }

  reset() {
    this.w = this.config.weights?.slice();
    this.b = this.config.bias ?? 0;
    this.epoch = 0;
  }

  private z(x: number[]) {
    let s = this.b;
    for (let j = 0; j < x.length; j++) s += this.w![j] * x[j];
    return s;
  }

  private out(x: number[]) {
    return this.z(x) >= 0 ? 1 : 0;
  }

  private bind(data: Dataset, who: string) {
    const d = requireTable(data, who);
    if (d.task !== 'classification' || numClasses(d) > 2 || d.rows.some((r) => r.y !== 0 && r.y !== 1))
      throw new EngineError('BAD_INPUT', '퍼셉트론은 두 가지(0과 1)로 나누는 데이터에만 쓸 수 있어요.');
    if (!this.w) this.w = new Array(d.features.length).fill(0);
    if (this.w.length !== d.features.length)
      throw new EngineError('DIM_MISMATCH', `가중치는 ${this.w.length}개인데 데이터 특징은 ${d.features.length}개예요.`);
    this.data = d;
    return d;
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const d = this.bind(data, '퍼셉트론');
    const lr = this.config.learningRate ?? 0.1;
    let mistakes = 0;
    for (const r of d.rows) {
      const e = r.y - this.out(r.x);
      if (e !== 0) {
        mistakes++;
        for (let j = 0; j < this.w!.length; j++) this.w![j] += lr * e * r.x[j];
        this.b += lr * e;
      }
    }
    this.epoch++;
    const acc = d.rows.filter((r) => this.out(r.x) === r.y).length / d.rows.length;
    const info: StepInfo = { epoch: this.epoch, loss: 1 - acc, accuracy: acc, converged: mistakes === 0 };
    if (this.w!.length === 1) info.params = { w: this.w![0], b: this.b };
    if (opts.validation) {
      const v = requireTable(opts.validation, '검증');
      info.valAccuracy = v.rows.filter((r) => this.out(r.x) === r.y).length / v.rows.length;
      info.valLoss = 1 - info.valAccuracy;
    }
    return info;
  }

  private ready() {
    if (!this.w) throw new EngineError('NOT_TRAINED', '퍼셉트론의 가중치를 정하거나 먼저 학습시키세요.');
    return this.w;
  }

  private predictRow(x: number[]): Prediction {
    const o = this.out(x);
    return { value: o, probs: o ? [0, 1] : [1, 0], label: this.data?.classNames?.[o] ?? String(o) };
  }

  async predict(x: number[] | ImageInput): Promise<Prediction> {
    const w = this.ready();
    if (isImageInput(x)) throw new EngineError('BAD_INPUT', '퍼셉트론은 사진을 받을 수 없어요.');
    checkDim(x, w.length, '예측');
    return this.predictRow(x);
  }

  async evaluate(data: Dataset): Promise<EvalResult> {
    const d = this.bind(data, '평가');
    return buildEval(d, d.rows.map((r) => this.predictRow(r.x)), 'classification');
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'perceptron', epoch: this.epoch };
    if (!this.w) return out;
    out.linearModel = { weights: this.w.slice(), bias: this.b };
    if (this.w.length === 1) out.params = { w: this.w[0], b: this.b };
    if (this.data) {
      out.classNames = this.data.classNames;
      out.truthTable = this.data.rows.map((r) => ({ x: r.x.slice(), y: r.y, z: this.z(r.x), out: this.out(r.x) }));
    }
    if (req.grid) {
      if (this.w.length !== 2) throw new EngineError('DIM_MISMATCH', '결정 경계는 입력이 2개일 때만 그릴 수 있어요.');
      const { n, pts } = gridPoints(req.grid);
      Object.assign(out, toGrid(n, pts.map((p) => this.predictRow(p).probs!)));
    }
    return out;
  }
}
