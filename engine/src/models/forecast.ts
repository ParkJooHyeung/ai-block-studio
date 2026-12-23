import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { requireSeries, type ForecastResult, type TimeSeries } from '../ts/timeseries';
import type { Dataset, EvalResult, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo } from '../types';
import { BaseModel, needNumber } from './base';
import { getTf } from './cnn';

/**
 * v0.9 H32 model_forecast_rnn: 지난 lags 일 (판매량 ÷ 훈련 최댓값, 요일 원핫, 방학) → 앞으로 horizon 일.
 * LSTM 또는 GRU 한 층 + 완전연결 출력. step() 한 번 = 1에폭.
 */
export class ForecastRNNModel extends BaseModel {
  readonly type = 'forecast_rnn' as const;
  private tf?: typeof TF;
  private model?: TF.LayersModel;
  private opt?: TF.Optimizer;
  private scale = 1;
  private train?: TimeSeries;
  private rng: Rng;
  private lossHistory: number[] = [];

  constructor(config: ModelConfig = {}) {
    super(config);
    this.rng = new Rng(config.seed ?? 42);
  }

  protected validate(c: ModelConfig) {
    needNumber(c.hidden, '은닉 크기', 1, 256, true);
    needNumber(c.lags, '지난 날 수', 1, 120, true);
    needNumber(c.horizon, '예측할 날 수', 1, 30, true);
    needNumber(c.learningRate, '학습률', 0, 1);
    if (c.cell && c.cell !== 'lstm' && c.cell !== 'gru' && c.cell !== 'rnn') throw new EngineError('BAD_CONFIG', `'${c.cell}' 셀은 없어요. (lstm, gru, rnn)`);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.cell !== b.cell || a.hidden !== b.hidden || a.lags !== b.lags || a.horizon !== b.horizon || a.seed !== b.seed;
  }

  reset() {
    this.model?.dispose();
    this.model = undefined;
    this.opt = undefined;
    this.epoch = 0;
    this.lossHistory = [];
  }

  private get lags() {
    return this.config.lags ?? 28;
  }
  private get horizon() {
    return this.config.horizon ?? 1;
  }

  private feats(rows: TimeSeries['rows'], t: number): number[] {
    const r = rows[t];
    const f = [r.y / this.scale];
    if (r.dow !== undefined) for (let d = 0; d < 7; d++) f.push(r.dow === d ? 1 : 0);
    if (r.vacation !== undefined) f.push(r.vacation ? 1 : 0);
    return f;
  }

  /** t 시점부터 horizon 개를 맞히는 입력 (t−lags … t−1) */
  private window(rows: TimeSeries['rows'], t: number) {
    const out: number[][] = [];
    for (let u = t - this.lags; u < t; u++) out.push(this.feats(rows, u));
    return out;
  }

  private async build(s: TimeSeries) {
    if (this.model) return this.model;
    const tf = (this.tf = await getTf());
    this.scale = Math.max(...s.rows.map((r) => r.y), 1e-6);
    const F = this.feats(s.rows, 0).length;
    const H = this.config.hidden ?? 16;
    const seed = this.config.seed ?? 42;
    const cellOpts = { units: H, kernelInitializer: tf.initializers.glorotUniform({ seed }), recurrentInitializer: tf.initializers.orthogonal({ seed: seed + 1 }) };
    const input = tf.input({ shape: [this.lags, F] });
    const cell = this.config.cell ?? 'lstm';
    const rnn = cell === 'gru' ? tf.layers.gru(cellOpts) : cell === 'rnn' ? tf.layers.simpleRNN(cellOpts) : tf.layers.lstm(cellOpts);
    const h = rnn.apply(input) as TF.SymbolicTensor;
    const out = tf.layers.dense({ units: this.horizon, kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 2 }) }).apply(h) as TF.SymbolicTensor;
    this.model = tf.model({ inputs: input, outputs: out });
    this.opt = tf.train.adam(this.config.learningRate ?? 0.01);
    return this.model;
  }

  async step(data: Dataset, _o: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const s = requireSeries(data, '시계열 예측 모델');
    if (s.history) throw new EngineError('BAD_INPUT', '시계열 예측 모델은 훈련 쪽 데이터로 학습해요.');
    if (s.rows.length < this.lags + this.horizon + 2) throw new EngineError('NO_DATA', `훈련 구간이 너무 짧아요. 지난 날 수(${this.lags})보다 길어야 해요.`);
    const model = await this.build(s);
    this.train = s;
    const tf = this.tf!;
    const t0 = performance.now();
    const idx: number[] = [];
    for (let t = this.lags; t + this.horizon <= s.rows.length; t++) idx.push(t);
    const order = this.rng.shuffle(idx);
    const bs = this.config.batchSize ?? 32;
    let total = 0;
    for (let b = 0; b < order.length; b += bs) {
      const ts = order.slice(b, b + bs);
      const xb = tf.tensor3d(ts.map((t) => this.window(s.rows, t)));
      const yb = tf.tensor2d(ts.map((t) => s.rows.slice(t, t + this.horizon).map((r) => r.y / this.scale)));
      const l = this.opt!.minimize(() => tf.losses.meanSquaredError(yb, model.apply(xb) as TF.Tensor) as TF.Scalar, true) as TF.Scalar;
      total += (await l.data())[0] * ts.length;
      tf.dispose([xb, yb, l]);
    }
    this.epoch++;
    const loss = total / order.length;
    this.lossHistory.push(loss);
    return { epoch: this.epoch, loss, ms: performance.now() - t0, backend: tf.getBackend() };
  }

  /** 시험 시점마다 앞으로 horizon 일 예측. predicted = 1일 뒤 예측 (그림용), maeByHorizon[k] = k+1 일 뒤 MAE */
  async forecast(data: Dataset): Promise<ForecastResult> {
    if (!this.model || !this.train) throw new EngineError('NOT_TRAINED', '시계열 예측 모델을 먼저 학습시키세요.');
    const tf = this.tf!;
    const s = requireSeries(data, '예측');
    const rows = s.history ? [...(s.historyRows ?? []), ...s.rows] : s.rows;
    const start = s.history ? s.historyRows!.length : this.lags;
    const ts: number[] = [];
    for (let t = Math.max(start, this.lags); t < rows.length; t++) ts.push(t);
    const xb = tf.tensor3d(ts.map((t) => this.window(rows, t)));
    const p = this.model.predict(xb) as TF.Tensor;
    const arr = (await p.array()) as number[][];
    tf.dispose([xb, p]);
    const H = this.horizon;
    const err = new Array(H).fill(0);
    const cnt = new Array(H).fill(0);
    arr.forEach((row, i) =>
      row.forEach((v, k) => {
        const t = ts[i] + k;
        if (t < rows.length) {
          err[k] += Math.abs(v * this.scale - rows[t].y);
          cnt[k]++;
        }
      }),
    );
    const maeByHorizon = err.map((e, k) => e / Math.max(1, cnt[k]));
    const predicted = arr.map((r) => r[0] * this.scale);
    const actual = ts.map((t) => rows[t].y);
    const rmse = Math.sqrt(predicted.reduce((a, v, i) => a + (v - actual[i]) ** 2, 0) / (actual.length || 1));
    return { t: ts.map((t) => rows[t].t), predicted, actual, mae: maeByHorizon.reduce((a, b) => a + b, 0) / H, rmse, horizon: H, maeByHorizon };
  }

  async predict(): Promise<Prediction> {
    throw new EngineError('BAD_INPUT', '시계열 예측 모델은 evaluate 나 forecast 를 써요.');
  }

  /** mae = horizon 개 평균 (horizon 1 이면 1일 뒤 MAE) */
  async evaluate(data: Dataset): Promise<EvalResult> {
    const f = await this.forecast(data);
    return { count: f.actual.length, mae: f.mae, maeByHorizon: f.maeByHorizon, forecast: f } as EvalResult;
  }

  async inspect(_r: InspectRequest = {}): Promise<Inspection> {
    return { type: 'forecast_rnn', epoch: this.epoch, totalParams: this.model?.countParams(), architecture: [this.lags, this.config.hidden ?? 16, this.horizon] } as Inspection;
  }

  dispose() {
    super.dispose();
    this.model?.dispose();
  }
}
