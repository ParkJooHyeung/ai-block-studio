import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, ModelType, PixelDataset, Prediction, StepInfo, TabularDataset } from '../types';
import { needNumber } from './base';
import { requirePixels } from './cnn';
import { TfModel } from './tfbase';
import { buildUNet } from './unet';

/**
 * N21·N22 생성 모델 (현대 트랙). 모두 그림 데이터(PixelDataset)로 학습하고 sample() 로 새 그림을 만든다.
 * - gan: 생성기 vs 판별기 (2014)
 * - vae: 인코더 → 잠재 공간(평균·분산) → 디코더, 재구성 + KL (2013)
 * - contrastive: 같은 그림의 두 변형은 가깝게, 다른 그림은 멀게 (SimCLR, 2020). 정답 없이 학습
 * - diffusion: 노이즈를 조금씩 더하는 과정을 거꾸로 배우는 DDPM (2020), 초소형 U-Net, 조건 안내(CFG)
 */

export interface SampleResult {
  /** 0~1 픽셀 배열 (그림 데이터와 같은 모양) */
  images: number[][];
  labels?: number[];
  /** diffusion: 몇 걸음마다 찍은 중간 그림 trajectory[걸음][그림] */
  trajectory?: number[][][];
  ms: number;
}

abstract class PixelGenModel extends TfModel {
  abstract readonly type: ModelType;
  protected shape?: [number, number, number];
  /** 2D 점(표) 데이터로 학습 중인가 (T17·T18) */
  protected tabular = false;
  protected source?: TabularDataset;
  protected classNames: string[] = [];
  protected fixedNoise?: TF.Tensor;

  protected get P() {
    const [h, w, c] = this.shape!;
    return h * w * c;
  }

  protected resetState() {
    this.shape = undefined;
    this.fixedNoise?.dispose();
    this.fixedNoise = undefined;
  }

  protected abstract build(d: PixelDataset): void;
  protected abstract trainBatch(x: TF.Tensor2D, rows: PixelDataset['rows']): Promise<Record<string, number>>;
  abstract sample(n: number, opts?: { seed?: number; label?: number; guidance?: number; steps?: number }): Promise<SampleResult>;

  protected async bind(data: Dataset | undefined, who: string) {
    const raw = data as TabularDataset;
    let d: PixelDataset;
    if (raw?.kind === 'table') {
      if (!raw.rows.length) throw new EngineError('NO_DATA', `${who}: 점이 하나도 없어요.`);
      if (this.type === 'vae' || this.type === 'contrastive') throw new EngineError('BAD_INPUT', `${who}: 이 모델은 그림 데이터가 필요해요.`);
      d = { kind: 'pixels', name: raw.name, width: raw.features.length, height: 1, channels: 1, classNames: raw.classNames ?? ['점'], rows: raw.rows.map((r) => ({ x: r.x, y: raw.task === 'classification' ? r.y : 0 })) };
      if (this.shape && !this.tabular) throw new EngineError('DIM_MISMATCH', '그림으로 학습하던 모델이에요. 처음부터 다시 실행하세요.');
      this.tabular = true;
      this.source = raw;
    } else d = requirePixels(data, who);
    await this.ensureTf();
    const shape: [number, number, number] = [d.height, d.width, d.channels];
    if (this.shape) {
      if (shape.join() !== this.shape.join()) throw new EngineError('DIM_MISMATCH', '학습 중에 그림 크기가 바뀌었어요. 처음부터 다시 실행하세요.');
      return d;
    }
    this.shape = shape;
    this.classNames = d.classNames.slice();
    this.build(d);
    return d;
  }

  protected flat(rows: { x: ArrayLike<number> }[]) {
    const P = this.P;
    const buf = new Float32Array(rows.length * P);
    rows.forEach((r, i) => buf.set(r.x, i * P));
    return this.tf!.tensor2d(buf, [rows.length, P]);
  }

  protected noise(shape: number[], seed?: number) {
    const rng = seed === undefined ? this.rng : new Rng(seed);
    const size = shape.reduce((a, b) => a * b, 1);
    const buf = new Float32Array(size);
    for (let i = 0; i < size; i++) buf[i] = rng.normal();
    return this.tf!.tensor(buf, shape);
  }

  async step(data: Dataset): Promise<StepInfo> {
    this.alive();
    const d = await this.bind(data, this.type);
    const t0 = performance.now();
    const order = this.rng.shuffle(d.rows.map((_, i) => i));
    const bs = this.config.batchSize ?? 64;
    const sums: Record<string, number> = {};
    let n = 0;
    for (let s = 0; s < order.length; s += bs) {
      const rows = order.slice(s, s + bs).map((i) => d.rows[i]);
      if (rows.length < 2) continue;
      const x = this.flat(rows);
      const r = await this.trainBatch(x, rows);
      x.dispose();
      for (const [k, v] of Object.entries(r)) sums[k] = (sums[k] ?? 0) + v * rows.length;
      n += rows.length;
      await new Promise((res) => setTimeout(res, 0));
    }
    this.epoch++;
    const info: StepInfo & Record<string, number | string | boolean | undefined> = { epoch: this.epoch, ...this.timeInfo(t0) };
    for (const [k, v] of Object.entries(sums)) info[k] = v / Math.max(1, n);
    if (!Number.isFinite(info.loss as number)) info.diverged = true;
    return info;
  }

  protected ready() {
    if (!this.shape) throw new EngineError('NOT_TRAINED', '생성 모델을 먼저 학습시키세요.');
  }

  async predict(_x: number[] | ImageInput): Promise<Prediction> {
    throw new EngineError('BAD_CONFIG', '생성 모델은 예측 대신 "그림 만들기(sample)"를 써요.');
  }

  /** 2D 점 데이터: 점 1000개를 만들어 sampleError(가장 가까운 데이터 점까지 평균 거리), modesCovered(ring8 덩어리 수) */
  async evaluate(data: Dataset): Promise<EvalResult> {
    const t = data as TabularDataset;
    if (t?.kind !== 'table') throw new EngineError('BAD_CONFIG', '생성 모델은 평가 대신 만든 그림을 눈으로 봐요. (2D 점 데이터만 채점)');
    const pts = (await this.sample(1000, { seed: 99 })).images;
    return { count: pts.length, ...pointMetrics(pts, t) };
  }

  async inspect(_req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: this.type, epoch: this.epoch };
    if (!this.shape) return out;
    out.totalParams = this.totalParams();
    out.classNames = this.classNames.slice();
    out.samples = (await this.sample(16, { seed: 123 })).images;
    return out;
  }
}

export function pointMetrics(pts: number[][], data: TabularDataset) {
  let err = 0;
  for (const p of pts) {
    let best = Infinity;
    for (const r of data.rows) best = Math.min(best, Math.hypot(p[0] - r.x[0], p[1] - r.x[1]));
    err += best;
  }
  const out: { sampleError: number; modesCovered?: number } = { sampleError: err / pts.length };
  if (data.modes) {
    const s3 = 3 * (data.modeSigma ?? 0.05);
    out.modesCovered = data.modes.filter((m) => pts.filter((p) => Math.hypot(p[0] - m[0], p[1] - m[1]) <= s3).length >= 20).length;
  }
  return out;
}

function mlp(tf: typeof TF, sizes: number[], acts: string[], name: string) {
  const m = tf.sequential({ name });
  sizes.slice(1).forEach((u, i) =>
    m.add(tf.layers.dense({ units: u, activation: acts[i] as 'relu', inputShape: i === 0 ? [sizes[0]] : undefined, name: `${name}_${i + 1}` })),
  );
  return m;
}

// ===================== GAN =====================

export class GANModel extends PixelGenModel {
  readonly type = 'gan' as const;
  private G?: TF.Sequential;
  private D?: TF.Sequential;
  private optD?: TF.Optimizer;

  protected defaultLr() {
    return 0.001;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.dim, '잠재 차원', 1, 128, true);
    needNumber(c.hidden, '은닉 크기', 4, 1024, true);
    needNumber(c.learningRate, '학습률', 0, 1);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.dim !== b.dim || a.hidden !== b.hidden || a.seed !== b.seed;
  }

  protected layerModels() {
    return [this.G, this.D].filter(Boolean) as TF.LayersModel[];
  }

  protected resetState() {
    super.resetState();
    this.G = this.D = undefined;
    this.optD?.dispose();
    this.optD = undefined;
  }

  private get Z() {
    return this.config.dim ?? 16;
  }

  protected build() {
    const tf = this.tf!;
    const H = this.config.hidden ?? (this.tabular ? 64 : 128);
    this.G = mlp(tf, [this.Z, H, H, this.P], ['relu', 'relu', this.tabular ? 'linear' : 'sigmoid'], 'gen');
    this.D = mlp(tf, [this.P, H, H / 2, 1], ['relu', 'relu', 'linear'], 'disc');
    this.optD = tf.train.adam(this.config.learningRate ?? this.defaultLr(), 0.5);
    this.opt = tf.train.adam(this.config.learningRate ?? this.defaultLr(), 0.5);
  }

  protected async trainBatch(x: TF.Tensor2D) {
    const tf = this.tf!;
    const B = x.shape[0];
    const z1 = this.noise([B, this.Z]);
    const sce = (logit: TF.Tensor, label: number) => tf.losses.sigmoidCrossEntropy(tf.fill(logit.shape, label), logit) as TF.Scalar;
    const dLoss = await this.trainOn(
      () => {
        const fake = this.G!.apply(z1) as TF.Tensor;
        return tf.add(sce(this.D!.apply(x) as TF.Tensor, 0.9), sce(this.D!.apply(fake) as TF.Tensor, 0)) as TF.Scalar;
      },
      this.weightsOf(this.D!),
      this.optD,
    );
    const z2 = this.noise([B, this.Z]);
    const gLoss = await this.trainOn(() => sce(this.D!.apply(this.G!.apply(z2) as TF.Tensor) as TF.Tensor, 1), this.weightsOf(this.G!));
    tf.dispose([z1, z2]);
    return { loss: gLoss, gLoss, dLoss };
  }

  async sample(n: number, opts: { seed?: number } = {}): Promise<SampleResult> {
    this.ready();
    const t0 = performance.now();
    const tf = this.tf!;
    const z = this.noise([n, this.Z], opts.seed ?? 1);
    const g = this.G!.predict(z) as TF.Tensor;
    const images = (await g.array()) as number[][];
    tf.dispose([z, g]);
    return { images, ms: performance.now() - t0 };
  }
}

// ===================== VAE =====================

export class VAEModel extends PixelGenModel {
  readonly type = 'vae' as const;
  private E?: TF.Sequential;
  private Dec?: TF.Sequential;

  protected defaultLr() {
    return 0.002;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.dim, '잠재 차원', 1, 64, true);
    needNumber(c.hidden, '은닉 크기', 4, 1024, true);
    needNumber(c.learningRate, '학습률', 0, 1);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.dim !== b.dim || a.hidden !== b.hidden || a.seed !== b.seed;
  }

  protected layerModels() {
    return [this.E, this.Dec].filter(Boolean) as TF.LayersModel[];
  }

  protected resetState() {
    super.resetState();
    this.E = this.Dec = undefined;
  }

  /** 잠재 차원 (기본 2: 2D 지도로 바로 볼 수 있게) */
  private get Z() {
    return this.config.dim ?? 2;
  }

  protected build() {
    const tf = this.tf!;
    const H = this.config.hidden ?? 128;
    this.E = mlp(tf, [this.P, H, 2 * this.Z], ['relu', 'linear'], 'enc');
    this.Dec = mlp(tf, [this.Z, H, this.P], ['relu', 'sigmoid'], 'dec');
  }

  private encode(x: TF.Tensor2D) {
    const tf = this.tf!;
    const h = this.E!.apply(x) as TF.Tensor2D;
    const [mu, logvar] = tf.split(h, 2, 1);
    return { mu, logvar: tf.clipByValue(logvar, -8, 8) };
  }

  protected async trainBatch(x: TF.Tensor2D) {
    const tf = this.tf!;
    const B = x.shape[0];
    const eps = this.noise([B, this.Z]);
    const beta = this.config.l2 ?? 1;
    let rec = 0;
    let kl = 0;
    const loss = await this.trainOn(() => {
      const { mu, logvar } = this.encode(x);
      const z = tf.add(mu, tf.mul(tf.exp(tf.mul(logvar, 0.5)), eps));
      const p = tf.clipByValue(this.Dec!.apply(z) as TF.Tensor, 1e-6, 1 - 1e-6);
      const r = tf.mean(tf.neg(tf.sum(tf.add(tf.mul(x, tf.log(p)), tf.mul(tf.sub(1, x), tf.log(tf.sub(1, p)))), 1)));
      const k = tf.mean(tf.mul(-0.5, tf.sum(tf.sub(tf.sub(tf.add(1, logvar), tf.square(mu)), tf.exp(logvar)), 1)));
      rec = (r.dataSync() as Float32Array)[0];
      kl = (k.dataSync() as Float32Array)[0];
      return tf.add(r, tf.mul(beta, k)) as TF.Scalar;
    }, [...this.weightsOf(this.E!), ...this.weightsOf(this.Dec!)]);
    eps.dispose();
    return { loss, reconstruction: rec, kl };
  }

  async sample(n: number, opts: { seed?: number } = {}): Promise<SampleResult> {
    this.ready();
    const t0 = performance.now();
    const z = this.noise([n, this.Z], opts.seed ?? 1);
    const g = this.Dec!.predict(z) as TF.Tensor;
    const images = (await g.array()) as number[][];
    this.tf!.dispose([z, g]);
    return { images, ms: performance.now() - t0 };
  }

  /** 그림 → 잠재 평균 → 다시 그림 */
  async reconstruct(x: number[] | Float32Array) {
    this.ready();
    const tf = this.tf!;
    const t = this.flat([{ x }]);
    const r = tf.tidy(() => this.Dec!.apply(this.encode(t).mu) as TF.Tensor);
    const out = ((await r.array()) as number[][])[0];
    tf.dispose([t, r]);
    return out;
  }

  /** 그림들의 잠재 평균 (앞 두 차원) */
  async latent(data: PixelDataset | PixelDataset['rows']) {
    this.ready();
    const rows = Array.isArray(data) ? data : requirePixels(data, '잠재 지도').rows;
    const tf = this.tf!;
    const t = this.flat(rows);
    const mu = tf.tidy(() => this.encode(t).mu);
    const a = (await mu.array()) as number[][];
    tf.dispose([t, mu]);
    return a.map((v, i) => ({ x: v[0], y: v[1] ?? 0, label: rows[i].y }));
  }

  /** 잠재 공간 격자를 디코더로 그린 그림 grid[행][열] (앞 두 차원, −range~range) */
  async latentGrid(n = 8, range = 2.5) {
    this.ready();
    const tf = this.tf!;
    const zs: number[][] = [];
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const z = new Array(this.Z).fill(0);
        z[0] = -range + (2 * range * j) / (n - 1);
        if (this.Z > 1) z[1] = range - (2 * range * i) / (n - 1);
        zs.push(z);
      }
    const zt = tf.tensor2d(zs);
    const g = this.Dec!.predict(zt) as TF.Tensor;
    const flat = (await g.array()) as number[][];
    tf.dispose([zt, g]);
    return Array.from({ length: n }, (_, i) => flat.slice(i * n, (i + 1) * n));
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out = await super.inspect(req);
    if (!this.shape) return out;
    out.latentGrid = await this.latentGrid();
    return out;
  }
}

// ===================== 대조 학습 =====================

export class ContrastiveModel extends PixelGenModel {
  readonly type = 'contrastive' as const;
  private Enc?: TF.Sequential;

  protected defaultLr() {
    return 0.002;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.dim, '임베딩 차원', 2, 256, true);
    needNumber(c.hidden, '은닉 크기', 4, 1024, true);
    needNumber(c.learningRate, '학습률', 0, 1);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.dim !== b.dim || a.hidden !== b.hidden || a.seed !== b.seed;
  }

  protected layerModels() {
    return this.Enc ? [this.Enc] : [];
  }

  protected resetState() {
    super.resetState();
    this.Enc = undefined;
  }

  protected build() {
    const tf = this.tf!;
    const H = this.config.hidden ?? 128;
    this.Enc = mlp(tf, [this.P, H, H, this.config.dim ?? 16], ['relu', 'relu', 'linear'], 'enc');
  }

  /** 변형: 상하좌우 ±2칸 밀기 + 밝기 0.7~1.3배 + 노이즈 */
  private augment(rows: PixelDataset['rows']) {
    const [h, w, c] = this.shape!;
    return rows.map((r) => {
      const dx = this.rng.int(5) - 2;
      const dy = this.rng.int(5) - 2;
      const b = 0.7 + this.rng.next() * 0.6;
      const out = new Float32Array(h * w * c);
      for (let y = 0; y < h; y++)
        for (let x = 0; x < w; x++) {
          const sx = x - dx;
          const sy = y - dy;
          if (sx < 0 || sy < 0 || sx >= w || sy >= h) continue;
          for (let k = 0; k < c; k++) out[(y * w + x) * c + k] = Math.min(1, Math.max(0, r.x[(sy * w + sx) * c + k] * b + this.rng.normal() * 0.05));
        }
      return { x: out };
    });
  }

  private embed(x: TF.Tensor2D) {
    const tf = this.tf!;
    const e = this.Enc!.apply(x) as TF.Tensor2D;
    return tf.div(e, tf.add(tf.norm(e, 'euclidean', 1, true), 1e-8)) as TF.Tensor2D;
  }

  protected async trainBatch(_x: TF.Tensor2D, rows: PixelDataset['rows']) {
    const tf = this.tf!;
    const a = this.flat(this.augment(rows));
    const b = this.flat(this.augment(rows));
    const B = rows.length;
    const temp = 0.2;
    const loss = await this.trainOn(() => {
      const z = tf.concat([this.embed(a), this.embed(b)], 0);
      const sim = tf.div(tf.matMul(z, z, false, true), temp);
      const masked = tf.sub(sim, tf.mul(tf.eye(2 * B), 1e9));
      const pos = tf.concat([tf.range(B, 2 * B, 1, 'int32'), tf.range(0, B, 1, 'int32')]);
      return tf.losses.softmaxCrossEntropy(tf.oneHot(pos, 2 * B), masked) as TF.Scalar;
    }, this.weightsOf(this.Enc!));
    tf.dispose([a, b]);
    return { loss };
  }

  async sample(): Promise<SampleResult> {
    throw new EngineError('BAD_CONFIG', '대조 학습 모델은 그림을 만들지 않아요. 임베딩 지도를 보세요.');
  }

  /** 정답 없이 배운 임베딩 */
  async embeddings(data: PixelDataset | PixelDataset['rows']) {
    this.ready();
    const rows = Array.isArray(data) ? data : requirePixels(data, '임베딩').rows;
    const tf = this.tf!;
    const t = this.flat(rows);
    const e = tf.tidy(() => this.embed(t));
    const out = (await e.array()) as number[][];
    tf.dispose([t, e]);
    return out;
  }

  /** 임베딩 1-최근접 이웃 정확도 (자기 자신 제외). 정답을 한 번도 안 보고 배운 특징이 얼마나 쓸모 있는지 */
  async evaluate(data: Dataset): Promise<EvalResult> {
    const d = requirePixels(data, '평가');
    const e = await this.embeddings(d.rows);
    let ok = 0;
    e.forEach((v, i) => {
      let best = -Infinity;
      let bi = -1;
      e.forEach((u, j) => {
        if (i === j) return;
        const s = v.reduce((a, x, k) => a + x * u[k], 0);
        if (s > best) (best = s), (bi = j);
      });
      if (d.rows[bi].y === d.rows[i].y) ok++;
    });
    return { count: e.length, accuracy: ok / e.length };
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: this.type, epoch: this.epoch };
    if (!this.shape) return out;
    out.totalParams = this.totalParams();
    void req;
    return out;
  }
}

// ===================== 디퓨전 =====================

/**
 * DDPM: x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε. U-Net 이 (x_t, t, 조건) 에서 ε 을 맞히도록 학습한다 (MSE).
 * 만들 때는 순수한 노이즈에서 T 걸음 거꾸로. steps 를 주면 그만큼 건너뛴다 (DDIM 결정적 샘플링).
 * 조건: 학습 중 10% 는 조건을 비워 두어(classifier-free guidance), guidance w 로 (1+w)·ε(조건) − w·ε(빈 조건).
 * 그림 픽셀은 [-1, 1] 로 바꿔 쓴다. 그림 크기는 4 의 배수여야 한다 (U-Net 2단계).
 */
export class DiffusionModel extends PixelGenModel {
  readonly type = 'diffusion' as const;
  private net?: TF.LayersModel;
  private K = 0;
  private abar: number[] = [];
  private beta: number[] = [];

  protected defaultLr() {
    return 0.002;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.filters, '필터 수', 2, 64, true);
    needNumber(c.levels, '단계 수', 1, 3, true);
    needNumber(c.timesteps, '노이즈 걸음 수', 10, 1000, true);
    needNumber(c.learningRate, '학습률', 0, 1);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.filters !== b.filters || a.levels !== b.levels || a.timesteps !== b.timesteps || a.hidden !== b.hidden || a.seed !== b.seed;
  }

  protected layerModels() {
    return this.net ? [this.net] : [];
  }

  protected resetState() {
    super.resetState();
    this.net = undefined;
  }

  /** 노이즈 걸음 수 T (config.timesteps, 기본 100) */
  get T() {
    return this.config.timesteps ?? 100;
  }

  protected build(d: PixelDataset) {
    const tf = this.tf!;
    const [h, w, c] = this.shape!;
    this.K = this.tabular ? 0 : d.classNames.length;
    this.beta = Array.from({ length: this.T }, (_, i) => 1e-4 + ((0.02 - 1e-4) * i) / (this.T - 1));
    let a0 = 1;
    this.abar = this.beta.map((b) => (a0 *= 1 - b));
    if (this.tabular) {
      // 2D 점: MLP 가 (x_t, t) 에서 노이즈를 맞힌다
      const H = this.config.hidden ?? 128;
      this.net = mlp(tf, [this.P + 1, H, H, H, this.P], ['relu', 'relu', 'relu', 'linear'], 'denoise');
      return;
    }
    if (h !== w) throw new EngineError('BAD_INPUT', '디퓨전 모델은 정사각형 그림만 받아요.');
    // 입력 채널: 그림 c + 시간 1 + 조건 K (원-핫, 빈 조건은 모두 0)
    this.net = buildUNet(tf, { size: h, inChannels: c + 1 + this.K, outChannels: c, levels: this.config.levels ?? 2, filters: this.config.filters ?? 16, skip: true, outActivation: 'linear', name: 'denoise' });
  }

  /** 모양: 그림이면 [B, h, w, c], 점이면 [B, P] */
  private xShape(B: number) {
    const [h, w, c] = this.shape!;
    return this.tabular ? [B, this.P] : [B, h, w, c];
  }

  /** x [B, P] (0~1) → 4D, 조건 채널 붙이기 */
  private netIn(xt: TF.Tensor, t: number[], labels: (number | null)[]) {
    const tf = this.tf!;
    if (this.tabular) return tf.concat([xt, tf.reshape(tf.tensor1d(t.map((v) => v / this.T)), [-1, 1])], 1);
    const [B, h, w] = xt.shape as [number, number, number, number];
    const tch = tf.mul(tf.ones([B, h, w, 1]), tf.reshape(tf.tensor1d(t.map((v) => v / this.T)), [B, 1, 1, 1]));
    const parts: TF.Tensor[] = [xt, tch];
    if (this.K) {
      const oh = tf.tensor2d(labels.map((l) => Array.from({ length: this.K }, (_, k) => (l === k ? 1 : 0))), [B, this.K]);
      parts.push(tf.mul(tf.ones([B, h, w, this.K]), tf.reshape(oh, [B, 1, 1, this.K])));
    }
    return tf.concat(parts, 3) as TF.Tensor4D;
  }

  protected async trainBatch(x: TF.Tensor2D, rows: PixelDataset['rows']) {
    const tf = this.tf!;
    const B = rows.length;
    const shp = this.xShape(B);
    const bshape = this.tabular ? [B, 1] : [B, 1, 1, 1];
    const t = rows.map(() => this.rng.int(this.T));
    const labels = rows.map((r) => (this.rng.next() < 0.1 ? null : r.y));
    const eps = this.noise(shp);
    const loss = await this.trainOn(() => {
      const x0 = this.tabular ? x : tf.sub(tf.mul(tf.reshape(x, shp), 2), 1);
      const sa = tf.reshape(tf.tensor1d(t.map((i) => Math.sqrt(this.abar[i]))), bshape);
      const sb = tf.reshape(tf.tensor1d(t.map((i) => Math.sqrt(1 - this.abar[i]))), bshape);
      const xt = tf.add(tf.mul(x0, sa), tf.mul(eps, sb));
      const pred = this.net!.apply(this.netIn(xt, t, labels), { training: true }) as TF.Tensor;
      return tf.mean(tf.square(tf.sub(pred, eps))) as TF.Scalar;
    }, this.weightsOf(this.net!));
    eps.dispose();
    return { loss };
  }

  /**
   * 순수한 노이즈에서 그림 만들기. steps(기본 20) 걸음 DDIM. label 을 주면 그 클래스로 안내(guidance, 기본 2).
   * trajectory: 걸음마다 첫 4장의 중간 그림.
   */
  async sample(n: number, opts: { seed?: number; label?: number; guidance?: number; steps?: number } = {}): Promise<SampleResult> {
    this.ready();
    const tf = this.tf!;
    const t0 = performance.now();
    const steps = Math.max(1, Math.min(this.T, Math.round(opts.steps ?? (this.tabular ? this.T : 20))));
    const ts = Array.from({ length: steps }, (_, i) => Math.round(((this.T - 1) * (steps - 1 - i)) / Math.max(1, steps - 1)));
    const g = opts.label === undefined ? 0 : opts.guidance ?? 2;
    const shp = this.xShape(n);
    let x = this.noise(shp, opts.seed ?? 1);
    const lo = this.tabular ? -1e9 : -1;
    const hi = this.tabular ? 1e9 : 1;
    const trajectory: number[][][] = [];
    for (let k = 0; k < ts.length; k++) {
      const t = ts[k];
      const prev = k + 1 < ts.length ? ts[k + 1] : -1;
      const nx = tf.tidy(() => {
        const tt = new Array(n).fill(t);
        let eps = this.net!.predict(this.netIn(x, tt, new Array(n).fill(opts.label ?? null))) as TF.Tensor;
        if (g) {
          const e0 = this.net!.predict(this.netIn(x, tt, new Array(n).fill(null))) as TF.Tensor;
          eps = tf.sub(tf.mul(eps, 1 + g), tf.mul(e0, g));
        }
        const a = this.abar[t];
        const ap = prev >= 0 ? this.abar[prev] : 1;
        const x0 = tf.clipByValue(tf.div(tf.sub(x, tf.mul(eps, Math.sqrt(1 - a))), Math.sqrt(a)), lo, hi);
        return tf.add(tf.mul(x0, Math.sqrt(ap)), tf.mul(eps, Math.sqrt(1 - ap)));
      });
      x.dispose();
      x = nx;
      const keep = this.tabular ? n : Math.min(4, n);
      const snap = tf.tidy(() => {
        const part = tf.slice(x, new Array(shp.length).fill(0), [keep, ...shp.slice(1)]);
        return tf.reshape(this.tabular ? part : tf.div(tf.add(tf.clipByValue(part, -1, 1), 1), 2), [keep, -1]);
      });
      trajectory.push((await snap.array()) as number[][]);
      snap.dispose();
      await new Promise((r) => setTimeout(r, 0));
    }
    const img = tf.tidy(() => tf.reshape(this.tabular ? x : tf.div(tf.add(tf.clipByValue(x, -1, 1), 1), 2), [n, -1]));
    const images = (await img.array()) as number[][];
    tf.dispose([x, img]);
    return { images, labels: opts.label !== undefined ? new Array(n).fill(opts.label) : undefined, trajectory, ms: performance.now() - t0 };
  }

  /** 노이즈 일정: t 걸음에서 원래 그림이 남은 비율 √ᾱ_t */
  schedule() {
    return this.abar.map((a, t) => ({ t, signal: Math.sqrt(a), noise: Math.sqrt(1 - a) }));
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: this.type, epoch: this.epoch };
    if (!this.shape) return out;
    out.totalParams = this.totalParams();
    out.classNames = this.classNames.slice();
    out.schedule = this.schedule();
    void req;
    return out;
  }
}
