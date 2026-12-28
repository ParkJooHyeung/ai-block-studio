import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { matchDetections, nms as runNms } from '../detect/boxes';
import { buildEval } from '../eval/metrics';
import type { Box, Dataset, EvalResult, ImageInput, InspectRequest, Inspection, LayerBlock, ModelConfig, PixelDataset, Prediction, StepInfo, TabularDataset } from '../types';
import { BaseModel, needNumber } from './base';
import { validateTraining } from './mlp';
import { fgsmAttack, fgsmCurve, fgsmDataset, saliency, type GradSource } from '../eval/trust';

let tfp: Promise<typeof TF> | undefined;
/** TF.js 는 그림 모델을 처음 만들 때만 불러온다 */
export function getTf(): Promise<typeof TF> {
  tfp ??= import('@tensorflow/tfjs').then(async (tf) => {
    await tf.ready();
    return tf;
  });
  return tfp;
}

export const CNN_DEFAULTS = { learningRate: 0.001, batchSize: 32, seed: 42 };
const ACTS = ['relu', 'tanh', 'sigmoid', 'linear'];

export function validateBlocks(blocks: LayerBlock[] | undefined) {
  if (blocks === undefined) return;
  if (!Array.isArray(blocks) || blocks.length > 40) throw new EngineError('BAD_CONFIG', '층 블록은 40개까지 쌓을 수 있어요.');
  blocks.forEach((b, i) => {
    const at = `${i + 1}번째 층`;
    switch (b?.kind) {
      case 'conv':
        needNumber(b.filters, `${at} 필터 수`, 1, 128, true);
        needNumber(b.kernel, `${at} 필터 크기`, 1, 9, true);
        needNumber(b.stride, `${at} 보폭`, 1, 4, true);
        if (b.activation && !ACTS.includes(b.activation)) throw new EngineError('BAD_CONFIG', `${at}: 활성화 '${b.activation}'은(는) 지원하지 않아요.`);
        break;
      case 'pool':
        needNumber(b.size, `${at} 풀링 크기`, 2, 8, true);
        break;
      case 'dense':
        needNumber(b.units, `${at} 뉴런 수`, 1, 512, true);
        if (b.activation && !ACTS.includes(b.activation)) throw new EngineError('BAD_CONFIG', `${at}: 활성화 '${b.activation}'은(는) 지원하지 않아요.`);
        break;
      case 'dropout':
        needNumber(b.rate, `${at} 드롭아웃 비율`, 0, 0.95);
        break;
      case 'residual':
        needNumber(b.filters, `${at} 필터 수`, 1, 128, true);
        needNumber(b.kernel, `${at} 필터 크기`, 1, 7, true);
        needNumber(b.repeat, `${at} 반복 수`, 1, 30, true);
        break;
      case 'flatten':
        break;
      default:
        throw new EngineError('BAD_CONFIG', `${at}: '${(b as { kind?: string })?.kind}' 층은 없어요.`);
    }
  });
}

export function requirePixels(data: Dataset | undefined, who: string): PixelDataset {
  const d = data as PixelDataset;
  if (!d || d.kind !== 'pixels') throw new EngineError('BAD_INPUT', `${who}: 그림 데이터가 필요해요. ("그림 데이터 불러오기" 블록)`);
  if (!d.rows?.length) throw new EngineError('NO_DATA', `${who}: 그림이 한 장도 없어요.`);
  return d;
}

/** 층 이름(영문, TF.js 규칙) → 화면용 한국어 이름 */
const KIND_LABEL: Record<string, string> = { conv: '합성곱', pool: '풀링', flatten: '펼치기', dense: '완전연결', dropout: '드롭아웃', res: '잔차', out: '출력', grid: '격자' };
export function koreanLayerName(name: string) {
  return name
    .replace(/^(conv|pool|flatten|dense|dropout|res|out|grid)/, (k) => KIND_LABEL[k] ?? k)
    .replace(/_a$/, ' 첫 합성곱')
    .replace(/_b$/, ' 둘째 합성곱')
    .replace(/_proj$/, ' 지름길 맞춤')
    .replace(/_add$/, ' 더하기')
    .replace(/_out$/, ' 출력')
    .replace(/_pool$/, ' 맞춤');
}

/**
 * N16 층 블록 컴파일러 + 그림 분류 모델 (T1 LeNet, T3 ResNet).
 * 블록 목록을 TF.js 함수형 모델로 조립하고, 마지막에 펼치기 + 소프트맥스 출력층을 붙인다.
 * 학습은 직접 짠 반복(tf.variableGrads)이라 층별 기울기 크기를 매 에폭 기록한다 (ResNet 비교).
 * 기본: Adam, 학습률 0.001, 배치 32, step() 한 번 = 1에폭.
 */
export class CNNModel extends BaseModel {
  readonly type: 'cnn' | 'yolo' = 'cnn';
  readonly task = 'classification' as const;
  protected tf?: typeof TF;
  protected model?: TF.LayersModel;
  protected opt?: TF.Optimizer;
  protected shape?: [number, number, number];
  protected classNames: string[] = [];
  protected probeNames: string[] = [];
  protected probe?: TF.LayersModel;
  protected gradNorms: { layer: string; norm: number }[] = [];
  protected gradHistory: number[][] = [];
  protected firstGradNorms?: { layer: string; norm: number }[];
  protected rng: Rng;

  constructor(config: ModelConfig = {}) {
    super(config);
    this.rng = new Rng(config.seed ?? CNN_DEFAULTS.seed);
  }

  protected validate(c: ModelConfig) {
    validateBlocks(c.blocks);
    validateTraining(c);
    needNumber(c.adversarial, '적대적 학습 세기', 0, 1);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return JSON.stringify(a.blocks ?? null) !== JSON.stringify(b.blocks ?? null) || a.seed !== b.seed || a.grid !== b.grid;
  }

  protected floatWeights?: TF.Tensor[];
  protected bits = 32;

  /**
   * v0.6 T29 양자화: 가중치 텐서(층의 커널·편향)마다 대칭 정수로 반올림. scale = max|w| / (2^(bits−1) − 1).
   * 처음 부를 때 원래(32비트) 가중치를 기억해 두므로 bits 를 바꿔 여러 번 불러도 되고, 32 를 주면 되돌린다.
   * 크기 = 파라미터 수 × bits ÷ 8 ÷ 1024 KB.
   */
  async quantize(bits: number) {
    if (!this.model) throw new EngineError('NOT_TRAINED', '양자화할 모델을 먼저 학습시키세요.');
    const b = Math.round(bits);
    if (!(b >= 2 && b <= 32)) throw new EngineError('BAD_CONFIG', '비트 수는 2~32 사이여야 해요.');
    const tf = this.tf!;
    this.floatWeights ??= this.model.getWeights().map((w) => tf.keep(w.clone()));
    const levels = b >= 32 ? 0 : 2 ** (b - 1) - 1;
    const q = this.floatWeights.map((w) =>
      tf.tidy(() => {
        if (!levels) return w.clone();
        const scale = tf.div(tf.max(tf.abs(w)), levels);
        const safe = tf.maximum(scale, 1e-12);
        return tf.mul(tf.clipByValue(tf.round(tf.div(w, safe)), -levels, levels), safe);
      }),
    );
    this.model.setWeights(q);
    tf.dispose(q);
    this.bits = b;
    return this.sizeInfo();
  }

  /** 파라미터 수와 지금 비트 수의 크기 (KB, 1KB = 1,024바이트) */
  sizeInfo() {
    const params = this.model ? this.model.countParams() : 0;
    return { params, bits: this.bits, modelKB: (params * this.bits) / 8 / 1024 };
  }

  reset() {
    this.floatWeights?.forEach((w) => w.dispose());
    this.floatWeights = undefined;
    this.bits = 32;
    this.model?.dispose();
    this.probe = undefined;
    this.opt?.dispose();
    this.model = undefined;
    this.opt = undefined;
    this.shape = undefined;
    this.gradNorms = [];
    this.gradHistory = [];
    this.firstGradNorms = undefined;
    this.epoch = 0;
    this.rng = new Rng(this.config.seed ?? CNN_DEFAULTS.seed);
  }

  protected defaultLearningRate() {
    return CNN_DEFAULTS.learningRate;
  }

  protected defaultBlocks(): LayerBlock[] {
    // LeNet 비슷한 기본값
    return [
      { kind: 'conv', filters: 6, kernel: 5, activation: 'relu' },
      { kind: 'pool', size: 2 },
      { kind: 'conv', filters: 16, kernel: 5, activation: 'relu' },
      { kind: 'pool', size: 2 },
      { kind: 'flatten' },
      { kind: 'dense', units: 64, activation: 'relu' },
    ];
  }

  /** 블록을 이어 붙인다. 특징맵을 볼 층 이름은 probeNames 에 모은다 */
  protected body(tf: typeof TF, input: TF.SymbolicTensor, blocks: LayerBlock[]): TF.SymbolicTensor {
    let x = input;
    let seed = (this.config.seed ?? CNN_DEFAULTS.seed) * 1000;
    const init = () => tf.initializers.heNormal({ seed: seed++ });
    const count: Record<string, number> = {};
    const nm = (k: string) => `${k}${(count[k] = (count[k] ?? 0) + 1)}`;
    const is4d = () => (x.shape as number[]).length === 4;
    for (const b of blocks) {
      if (b.kind === 'conv') {
        if (!is4d()) throw new EngineError('BAD_CONFIG', "합성곱 층은 '펼치기' 앞에 와야 해요.");
        const name = nm('conv');
        x = tf.layers.conv2d({ filters: b.filters, kernelSize: b.kernel, strides: b.stride ?? 1, padding: 'same', activation: (b.activation ?? 'relu') as 'relu', kernelInitializer: init(), name }).apply(x) as TF.SymbolicTensor;
        this.probeNames.push(name);
      } else if (b.kind === 'pool') {
        if (!is4d()) throw new EngineError('BAD_CONFIG', "풀링 층은 '펼치기' 앞에 와야 해요.");
        const [, h, w] = x.shape as number[];
        if (h < b.size || w < b.size) throw new EngineError('BAD_CONFIG', `그림이 ${h}×${w}까지 작아져서 더 줄일 수 없어요. 풀링 층을 빼 보세요.`);
        const name = nm('pool');
        const L = b.mode === 'avg' ? tf.layers.averagePooling2d : tf.layers.maxPooling2d;
        x = L({ poolSize: b.size, strides: b.size, name }).apply(x) as TF.SymbolicTensor;
        this.probeNames.push(name);
      } else if (b.kind === 'flatten') {
        if (is4d()) x = tf.layers.flatten({ name: nm('flatten') }).apply(x) as TF.SymbolicTensor;
      } else if (b.kind === 'dense') {
        if (is4d()) x = tf.layers.flatten({ name: nm('flatten') }).apply(x) as TF.SymbolicTensor;
        x = tf.layers.dense({ units: b.units, activation: (b.activation ?? 'relu') as 'relu', kernelInitializer: init(), name: nm('dense') }).apply(x) as TF.SymbolicTensor;
      } else if (b.kind === 'dropout') {
        x = tf.layers.dropout({ rate: b.rate, seed: seed++, name: nm('dropout') }).apply(x) as TF.SymbolicTensor;
      } else if (b.kind === 'residual') {
        if (!is4d()) throw new EngineError('BAD_CONFIG', "잔차 블록은 '펼치기' 앞에 와야 해요.");
        const k = b.kernel ?? 3;
        for (let r = 0; r < (b.repeat ?? 1); r++) {
          const name = nm('res');
          const inC = (x.shape as number[])[3];
          let y = tf.layers.conv2d({ filters: b.filters, kernelSize: k, padding: 'same', activation: 'relu', kernelInitializer: init(), name: `${name}_a` }).apply(x) as TF.SymbolicTensor;
          y = tf.layers.conv2d({ filters: b.filters, kernelSize: k, padding: 'same', activation: 'linear', kernelInitializer: init(), name: `${name}_b` }).apply(y) as TF.SymbolicTensor;
          if (b.shortcut) {
            // 지름길: 입력을 그대로 더한다 (채널 수가 다르면 1×1 합성곱으로 맞춘다)
            const sc = inC === b.filters ? x : (tf.layers.conv2d({ filters: b.filters, kernelSize: 1, padding: 'same', kernelInitializer: init(), name: `${name}_proj` }).apply(x) as TF.SymbolicTensor);
            y = tf.layers.add({ name: `${name}_add` }).apply([sc, y]) as TF.SymbolicTensor;
          }
          x = tf.layers.activation({ activation: 'relu', name }).apply(y) as TF.SymbolicTensor;
          this.probeNames.push(name);
        }
      }
    }
    return x;
  }

  protected head(tf: typeof TF, x: TF.SymbolicTensor, classes: number): TF.SymbolicTensor {
    if ((x.shape as number[]).length === 4) x = tf.layers.flatten({ name: 'flatten_out' }).apply(x) as TF.SymbolicTensor;
    return tf.layers.dense({ units: classes, activation: 'softmax', kernelInitializer: tf.initializers.glorotNormal({ seed: (this.config.seed ?? 42) + 7 }), name: 'out' }).apply(x) as TF.SymbolicTensor;
  }

  protected async build(d: PixelDataset) {
    const shape: [number, number, number] = [d.height, d.width, d.channels];
    if (this.model) {
      if (this.shape!.join() !== shape.join()) throw new EngineError('DIM_MISMATCH', `이 모델은 ${this.shape![1]}×${this.shape![0]} 그림으로 학습 중이에요. 처음부터 다시 실행하세요.`);
      return this.model;
    }
    const tf = (this.tf = await getTf());
    this.probeNames = [];
    const input = tf.input({ shape });
    const x = this.body(tf, input, this.config.blocks ?? this.defaultBlocks());
    const out = this.headFor(tf, x, d);
    this.model = tf.model({ inputs: input, outputs: out });
    this.opt = tf.train.adam(this.config.learningRate ?? this.defaultLearningRate());
    this.shape = shape;
    this.classNames = d.classNames.slice();
    return this.model;
  }

  protected headFor(tf: typeof TF, x: TF.SymbolicTensor, d: PixelDataset) {
    return this.head(tf, x, Math.max(d.classNames.length, 1 + Math.max(...d.rows.map((r) => r.y))));
  }

  protected toX(rows: PixelDataset['rows']): TF.Tensor4D {
    const [h, w, c] = this.shape!;
    const buf = new Float32Array(rows.length * h * w * c);
    rows.forEach((r, i) => buf.set(r.x as ArrayLike<number>, i * h * w * c));
    return this.tf!.tensor4d(buf, [rows.length, h, w, c]);
  }

  /** 미니배치 손실 (분류: 교차엔트로피) */
  protected lossFn(pred: TF.Tensor, rows: PixelDataset['rows']): TF.Scalar {
    const tf = this.tf!;
    const y = tf.oneHot(tf.tensor1d(rows.map((r) => r.y), 'int32'), pred.shape[1] as number);
    return tf.neg(tf.mean(tf.sum(tf.mul(y, tf.log(tf.clipByValue(pred, 1e-7, 1))), 1))) as TF.Scalar;
  }

  /** 1에폭 학습. 층별 기울기 크기는 에폭 동안의 평균 */
  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    let d = requirePixels(data, this.type === 'yolo' ? '탐지 모델' : '그림 모델');
    // v0.9 H23 적대적 학습: 에폭마다 지금 모델로 공격 예제를 새로 만들어 원래 데이터와 함께 학습 (첫 에폭은 원래 데이터만)
    if (this.config.adversarial && this.model && this.type === 'cnn') d = await this.attackData(d, { eps: this.config.adversarial, include: true, seed: this.epoch + 1 });
    const model = await this.build(d);
    const tf = this.tf!;
    if (this.opt && this.config.learningRate !== undefined) (this.opt as unknown as { learningRate: number }).learningRate = this.config.learningRate;
    const t0 = performance.now();
    const order = this.rng.shuffle(d.rows.map((_, i) => i));
    const bs = Math.max(1, this.config.batchSize ?? CNN_DEFAULTS.batchSize);
    const vars = model.trainableWeights.map((w) => (w as unknown as { val: TF.Variable }).val);
    const layerOf = (v: TF.Variable) => v.name.replace(/\/(kernel|bias)(_\d+)?$/, '').replace(/_\d+$/, '');
    // 층별 기울기 노름은 GPU 안에서 더해 두고 에폭 끝에 한 번만 읽는다 (WebGL 에서 배치마다 읽으면 크게 느려진다)
    const acc = new Map<string, TF.Tensor>();
    let batches = 0;
    for (let s = 0; s < order.length; s += bs) {
      const rows = order.slice(s, s + bs).map((i) => d.rows[i]);
      const xb = this.toX(rows);
      const { value, grads } = tf.variableGrads(() => this.lossFn(model.apply(xb, { training: true }) as TF.Tensor, rows), vars);
      const normObj = tf.tidy(() => {
        const sq = new Map<string, TF.Tensor>();
        for (const v of vars) {
          const g = grads[v.name];
          if (!g) continue;
          const key = layerOf(v);
          const part = tf.sum(tf.square(g));
          const prev = sq.get(key);
          sq.set(key, prev ? tf.add(prev, part) : part);
        }
        const o: Record<string, TF.Tensor> = {};
        for (const [k, t] of sq) o[k] = tf.sqrt(t);
        return o;
      }) as Record<string, TF.Tensor>;
      const norms = new Map(Object.entries(normObj));
      if (!this.firstGradNorms) {
        const keys = [...norms.keys()];
        const vals = await Promise.all(keys.map(async (k) => (await norms.get(k)!.data())[0]));
        this.firstGradNorms = keys.map((layer, i) => ({ layer, norm: vals[i] })).filter((g) => !g.layer.endsWith('_proj'));
      }
      for (const [k, t] of norms) {
        const prev = acc.get(k);
        if (prev) {
          acc.set(k, tf.add(prev, t));
          tf.dispose([prev, t]);
        } else acc.set(k, t);
      }
      this.opt!.applyGradients(grads);
      tf.dispose([xb, value, ...Object.values(grads)]);
      batches++;
      await new Promise((r) => setTimeout(r, 0));
    }
    const sums = new Map<string, number>();
    for (const [k, t] of acc) sums.set(k, (await t.data())[0]);
    tf.dispose([...acc.values()]);
    this.epoch++;
    this.gradNorms = [...sums.entries()].filter(([k]) => !k.endsWith('_proj')).map(([layer, v]) => ({ layer, norm: v / batches }));
    this.gradHistory.push(this.gradNorms.map((g) => g.norm));
    const ms = performance.now() - t0;
    // 에폭마다 보여 주는 훈련 손실·정확도는 고르게 뽑은 300장으로 잰다 (전부 재면 에폭 시간의 3~4할이 여기 든다)
    const probe = d.rows.length > 300 ? { ...d, rows: Array.from({ length: 300 }, (_, i) => d.rows[Math.floor((i * d.rows.length) / 300)]) } : d;
    const info: StepInfo = { epoch: this.epoch, ...(await this.measure(probe)), ms, backend: tf.getBackend() };
    if (!Number.isFinite(info.loss!)) info.diverged = true;
    if (opts.validation) {
      const v = await this.measure(requirePixels(opts.validation, '검증'));
      info.valLoss = v.loss;
      info.valAccuracy = v.accuracy;
    }
    return info;
  }

  protected async forwardAll(rows: PixelDataset['rows']): Promise<Float32Array[]> {
    const tf = this.tf!;
    const out: Float32Array[] = [];
    for (let s = 0; s < rows.length; s += 128) {
      const xb = this.toX(rows.slice(s, s + 128));
      const p = this.model!.predict(xb) as TF.Tensor;
      const arr = (await p.data()) as Float32Array;
      const k = arr.length / Math.min(128, rows.length - s);
      for (let i = 0; i < arr.length; i += k) out.push(arr.slice(i, i + k));
      tf.dispose([xb, p]);
    }
    return out;
  }

  protected async measure(d: PixelDataset): Promise<{ loss: number; accuracy: number }> {
    const probs = await this.forwardAll(d.rows);
    let loss = 0;
    let correct = 0;
    probs.forEach((p, i) => {
      const y = d.rows[i].y;
      loss += -Math.log(Math.max(p[y], 1e-7));
      let b = 0;
      for (let k = 1; k < p.length; k++) if (p[k] > p[b]) b = k;
      if (b === y) correct++;
    });
    return { loss: loss / d.rows.length, accuracy: correct / d.rows.length };
  }

  protected ready() {
    if (!this.model) throw new EngineError('NOT_TRAINED', '그림 모델을 먼저 학습시키세요.');
    return this.model;
  }

  protected pixelsOf(x: number[] | Float32Array | ImageInput): Float32Array {
    const [h, w, c] = this.shape!;
    if (Array.isArray(x) || x instanceof Float32Array) {
      if (x.length !== h * w * c) throw new EngineError('DIM_MISMATCH', `그림 픽셀이 ${h * w * c}개여야 하는데 ${x.length}개예요.`);
      return Float32Array.from(x);
    }
    // RGBA ImageInput → 모델 크기로 줄여 흑백/컬러 0~1 (가장 가까운 픽셀)
    const out = new Float32Array(h * w * c);
    for (let yy = 0; yy < h; yy++)
      for (let xx = 0; xx < w; xx++) {
        const sx = Math.min(x.width - 1, Math.floor(((xx + 0.5) * x.width) / w));
        const sy = Math.min(x.height - 1, Math.floor(((yy + 0.5) * x.height) / h));
        const p = (sy * x.width + sx) * 4;
        if (c === 1) out[yy * w + xx] = (0.299 * x.data[p] + 0.587 * x.data[p + 1] + 0.114 * x.data[p + 2]) / 255;
        else for (let k = 0; k < 3; k++) out[(yy * w + xx) * 3 + k] = x.data[p + k] / 255;
      }
    return out;
  }

  async predict(x: number[] | ImageInput | Float32Array): Promise<Prediction> {
    return (await this.predictMany([x]))[0];
  }

  /** 여러 그림을 한 번의 신경망 실행으로 (창 훑기용) */
  async predictMany(xs: (number[] | ImageInput | Float32Array)[]): Promise<Prediction[]> {
    this.ready();
    const ps = await this.forwardAll(xs.map((x) => ({ x: this.pixelsOf(x), y: 0 })));
    return ps.map((p) => {
      const probs = Array.from(p);
      let b = 0;
      for (let k = 1; k < probs.length; k++) if (probs[k] > probs[b]) b = k;
      return { value: b, probs, label: this.classNames[b] };
    });
  }

  // ----- v0.9 4단원: 공격과 설명 (N33, N15) -----
  protected gradSource(): GradSource {
    this.ready();
    if (this.type !== 'cnn') throw new EngineError('BAD_CONFIG', '공격·강조 지도는 그림 분류 모델(cnn)에서만 쓸 수 있어요.');
    const tf = this.tf!;
    const [height, width, channels] = this.shape!;
    const k = this.classNames.length;
    const rowsOf = (xs: ArrayLike<number>[]) => xs.map((x) => ({ x: x as number[], y: 0 }));
    return {
      classNames: this.classNames.slice(),
      image: { width, height, channels },
      probs: async (xs) => (await this.forwardAll(rowsOf(xs))).map((p) => Array.from(p)),
      grads: async (xs, ys) => {
        const out: Float32Array[] = [];
        const size = height * width * channels;
        for (let s = 0; s < xs.length; s += 64) {
          const rows = rowsOf(xs.slice(s, s + 64));
          const xb = this.toX(rows);
          const yb = tf.oneHot(tf.tensor1d(ys.slice(s, s + 64), 'int32'), k);
          const g = tf.grad((x: TF.Tensor) => tf.neg(tf.sum(tf.mul(yb, tf.log(tf.clipByValue(this.model!.apply(x) as TF.Tensor, 1e-7, 1))))))(xb);
          const arr = (await g.data()) as Float32Array;
          for (let i = 0; i < rows.length; i++) out.push(arr.slice(i * size, (i + 1) * size));
          tf.dispose([xb, yb, g]);
        }
        return out;
      },
    };
  }

  /** N33 FGSM 한 장: 픽셀마다 eps 만큼 (0~1 로 잘라서) */
  async attack(x: number[] | Float32Array | ImageInput, opts?: { eps?: number; label?: number }) {
    return fgsmAttack(this.gradSource(), this.pixelsOf(x), opts);
  }

  async attackCurve(data: Dataset, opts?: { eps?: number[]; n?: number; seed?: number }) {
    return fgsmCurve(this.gradSource(), requirePixels(data, '공격 곡선'), opts);
  }

  async attackData(data: Dataset, opts?: { eps?: number; include?: boolean; n?: number; seed?: number }) {
    return fgsmDataset(this.gradSource(), requirePixels(data, '공격 데이터'), opts);
  }

  /** N15 강조 지도: 그림과 같은 크기(h×w), 0~1 */
  async saliency(x: number[] | Float32Array | ImageInput, opts?: { label?: number }) {
    return saliency(this.gradSource(), this.pixelsOf(x), opts);
  }

  async evaluate(data: Dataset): Promise<EvalResult & { mistakeIndices?: number[] }> {
    this.ready();
    const d = requirePixels(data, '평가');
    const probs = await this.forwardAll(d.rows);
    const preds = probs.map((p) => {
      let b = 0;
      for (let k = 1; k < p.length; k++) if (p[k] > p[b]) b = k;
      return { value: b, probs: Array.from(p) };
    });
    const table: TabularDataset = { kind: 'table', name: d.name, features: [], label: '정답', task: 'classification', classNames: this.classNames, rows: d.rows.map((r) => ({ x: [], y: r.y })) };
    const ev = buildEval(table, preds, 'classification');
    const mistakeIndices = d.rows.map((r, i) => (preds[i].value !== r.y ? i : -1)).filter((i) => i >= 0);
    return { ...ev, mistakes: ev.mistakes?.map((m) => ({ ...m, x: [] })), mistakeIndices };
  }

  protected summary() {
    const m = this.model!;
    return m.layers
      .filter((l) => l.getClassName() !== 'InputLayer')
      .map((l) => ({
        name: l.name,
        label: koreanLayerName(l.name),
        kind: l.getClassName(),
        outputShape: ((l.outputShape as number[]) ?? []).slice(1).map((v) => v ?? 0),
        params: l.countParams(),
      }));
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: this.type, epoch: this.epoch, gradNorms: this.gradNorms.slice(), gradHistory: this.gradHistory.map((g) => g.slice()) };
    if (this.firstGradNorms) out.firstGradNorms = this.firstGradNorms.map((g) => ({ ...g }));
    if (!this.model) return out;
    const tf = this.tf!;
    out.layers = this.summary();
    out.totalParams = this.model.countParams();
    out.classNames = this.classNames.slice();
    // 첫 합성곱 층 필터 [필터][h][w] (첫 입력 채널)
    const conv = this.model.layers.find((l) => l.getClassName() === 'Conv2D');
    if (conv) {
      const k = conv.getWeights()[0];
      const [kh, kw, inC, f] = k.shape;
      const a = k.dataSync();
      out.filters = Array.from({ length: f }, (_, fi) =>
        Array.from({ length: kh }, (_, y) => Array.from({ length: kw }, (_, x) => a[((y * kw + x) * inC + 0) * f + fi])),
      );
    }
    if (req.featureMapsFor) {
      if (!this.probeNames.length) out.featureMaps = [];
      else {
        this.probe ??= tf.model({ inputs: this.model.inputs, outputs: this.probeNames.map((n) => this.model!.getLayer(n).output as TF.SymbolicTensor) });
        const xb = this.toX([{ x: this.pixelsOf(req.featureMapsFor as number[]), y: 0 }]);
        const outs = this.probe.predict(xb) as TF.Tensor | TF.Tensor[];
        const list = Array.isArray(outs) ? outs : [outs];
        out.featureMaps = [];
        for (let li = 0; li < list.length; li++) {
          const [, h, w, c] = list[li].shape;
          const a = await list[li].data();
          out.featureMaps.push({
            layer: this.probeNames[li],
            maps: Array.from({ length: Math.min(c, 16) }, (_, ch) => Array.from({ length: h }, (_, y) => Array.from({ length: w }, (_, x) => a[(y * w + x) * c + ch]))),
          });
        }
        tf.dispose([xb, ...list]);
      }
    }
    return out;
  }

  dispose() {
    super.dispose();
    this.model?.dispose();
    this.opt?.dispose();
    this.model = undefined;
  }
}

/**
 * T7 ② 초소형 YOLO 식 격자 탐지기. 그림을 S×S 칸으로 나누고 칸마다 [물체 있음, x, y, w, h, 클래스 확률] 를 한 번에 예측한다.
 * 상자 하나는 가운데가 들어 있는 칸이 맡는다. 손실 = 물체 BCE (빈 칸 가중치 0.5) + 상자 MSE ×5 (x, y, √w, √h) + 클래스 교차엔트로피.
 * 기본 몸통: 합성곱 16-32-32-64, 풀링 4번 (64×64 → 4×4). 기본 학습률 0.002.
 */
export class YoloModel extends CNNModel {
  readonly type = 'yolo' as const;
  private S = 4;
  private C = 3;

  /** 도형 장면 400~800장, 30에폭 기준으로 고른 값 (0.001 은 30에폭에 정밀도·재현율 0.7 근처에 머문다) */
  protected defaultLearningRate() {
    return 0.005;
  }

  protected defaultBlocks(): LayerBlock[] {
    return [
      // 8-16-32-32: 16-32-32-64 와 정확도가 같고(30에폭 P·R 약 0.85~0.88) 소프트웨어 WebGL 에서 에폭당 19초 → 8초
      // 맨 앞에서 먼저 2배로 줄이면(64 → 32) 계산이 약 3분의 1로 줄어 GPU 없는 기기에서도 30에폭이 2분 안에 든다
      { kind: 'pool', size: 2 },
      { kind: 'conv', filters: 8, kernel: 3, activation: 'relu' },
      { kind: 'pool', size: 2 },
      { kind: 'conv', filters: 16, kernel: 3, activation: 'relu' },
      { kind: 'pool', size: 2 },
      { kind: 'conv', filters: 32, kernel: 3, activation: 'relu' },
      { kind: 'pool', size: 2 },
      { kind: 'conv', filters: 32, kernel: 3, activation: 'relu' },
    ];
  }

  protected validate(c: ModelConfig) {
    super.validate(c);
    needNumber(c.grid, '격자 크기', 1, 16, true);
    if (c.blocks?.some((b) => b.kind === 'flatten' || b.kind === 'dense'))
      throw new EngineError('BAD_CONFIG', "탐지 모델은 칸마다 예측해야 해서 '펼치기'·'완전연결' 층을 쓸 수 없어요.");
  }

  protected headFor(tf: typeof TF, x: TF.SymbolicTensor, d: PixelDataset) {
    this.S = this.config.grid ?? 4;
    this.C = d.classNames.length;
    const [, h, w] = x.shape as number[];
    if (h !== w || h % this.S !== 0)
      throw new EngineError('BAD_CONFIG', `몸통 출력이 ${h}×${w}라서 ${this.S}×${this.S} 격자로 나눌 수 없어요. 풀링 층 수를 맞춰 보세요.`);
    if (h > this.S) x = tf.layers.averagePooling2d({ poolSize: h / this.S, strides: h / this.S, name: 'grid_pool' }).apply(x) as TF.SymbolicTensor;
    // 활성화는 손실/해석에서 적용 (로짓 그대로)
    return tf.layers.conv2d({ filters: 5 + this.C, kernelSize: 1, padding: 'same', kernelInitializer: tf.initializers.glorotNormal({ seed: (this.config.seed ?? 42) + 9 }), name: 'grid_out' }).apply(x) as TF.SymbolicTensor;
  }

  /** 정답 상자 → 격자 목표 [N, S, S, 5 + C] */
  private targets(rows: PixelDataset['rows']) {
    const S = this.S;
    const C = this.C;
    const t = new Float32Array(rows.length * S * S * (5 + C));
    rows.forEach((r, n) => {
      for (const b of r.boxes ?? []) {
        const cx = b.x + b.w / 2;
        const cy = b.y + b.h / 2;
        const ix = Math.min(S - 1, Math.max(0, Math.floor(cx * S)));
        const iy = Math.min(S - 1, Math.max(0, Math.floor(cy * S)));
        const o = ((n * S + iy) * S + ix) * (5 + C);
        if (t[o] === 1) continue; // 한 칸에 하나만
        t[o] = 1;
        t[o + 1] = cx * S - ix;
        t[o + 2] = cy * S - iy;
        t[o + 3] = Math.sqrt(Math.max(0, b.w));
        t[o + 4] = Math.sqrt(Math.max(0, b.h));
        t[o + 5 + b.cls] = 1;
      }
    });
    return this.tf!.tensor4d(t, [rows.length, S, S, 5 + C]);
  }

  protected lossFn(pred: TF.Tensor, rows: PixelDataset['rows']): TF.Scalar {
    const tf = this.tf!;
    const C = this.C;
    const y = this.targets(rows);
    const [objL, xyL, whL, clsL] = tf.split(pred, [1, 2, 2, C], 3);
    const [objT, xyT, whT, clsT] = tf.split(y, [1, 2, 2, C], 3);
    const n = rows.length;
    const objP = tf.sigmoid(objL);
    const bce = tf.neg(tf.add(tf.mul(objT, tf.log(tf.add(objP, 1e-7))), tf.mul(tf.sub(1, objT), tf.log(tf.sub(1 + 1e-7, objP)))));
    const objW = tf.add(objT, tf.mul(tf.sub(1, objT), 0.5));
    const lObj = tf.div(tf.sum(tf.mul(bce, objW)), n);
    const lXY = tf.div(tf.sum(tf.mul(objT, tf.square(tf.sub(tf.sigmoid(xyL), xyT)))), n);
    const lWH = tf.div(tf.sum(tf.mul(objT, tf.square(tf.sub(tf.sigmoid(whL), whT)))), n);
    const logp = tf.logSoftmax(clsL);
    const lCls = tf.div(tf.sum(tf.mul(objT, tf.neg(tf.sum(tf.mul(clsT, logp), 3, true)))), n);
    return tf.addN([lObj, tf.mul(tf.add(lXY, lWH), 5), lCls]) as TF.Scalar;
  }

  protected async measure(d: PixelDataset): Promise<{ loss: number; accuracy: number }> {
    const tf = this.tf!;
    let loss = 0;
    for (let s = 0; s < d.rows.length; s += 128) {
      const rows = d.rows.slice(s, s + 128);
      const l = tf.tidy(() => this.lossFn(this.model!.predict(this.toX(rows)) as TF.Tensor, rows));
      loss += (await l.data())[0] * rows.length;
      l.dispose();
    }
    // accuracy = IoU 0.5 기준 재현율 (찾은 정답 상자 비율)
    const preds = await this.detectRows(d.rows, { score: 0.5, iou: 0.5, nms: true });
    const m = matchDetections(preds, d.rows.map((r) => r.boxes ?? []));
    return { loss: loss / d.rows.length, accuracy: m.recall };
  }

  /** 격자 출력 해석: 칸마다 {obj, cls, probs, box} */
  private decode(a: Float32Array | number[], off: number) {
    const S = this.S;
    const C = this.C;
    const sg = (v: number) => 1 / (1 + Math.exp(-v));
    const cells: { obj: number; cls: number; probs: number[]; box: Box }[][] = [];
    for (let iy = 0; iy < S; iy++) {
      const row: { obj: number; cls: number; probs: number[]; box: Box }[] = [];
      for (let ix = 0; ix < S; ix++) {
        const o = off + (iy * S + ix) * (5 + C);
        const obj = sg(a[o]);
        const cx = (ix + sg(a[o + 1])) / S;
        const cy = (iy + sg(a[o + 2])) / S;
        const w = sg(a[o + 3]) ** 2;
        const h = sg(a[o + 4]) ** 2;
        const logits = Array.from({ length: C }, (_, k) => a[o + 5 + k]);
        const mx = Math.max(...logits);
        const ex = logits.map((v) => Math.exp(v - mx));
        const sum = ex.reduce((p, q) => p + q, 0);
        const probs = ex.map((v) => v / sum);
        let cls = 0;
        for (let k = 1; k < C; k++) if (probs[k] > probs[cls]) cls = k;
        row.push({ obj, cls, probs, box: { x: cx - w / 2, y: cy - h / 2, w, h, cls, score: obj * probs[cls], label: this.classNames[cls] } });
      }
      cells.push(row);
    }
    return cells;
  }

  private async detectRows(rows: PixelDataset['rows'], opts: { score?: number; iou?: number; nms?: boolean }): Promise<Box[][]> {
    const outs = await this.forwardAll(rows);
    return outs.map((a) => {
      const boxes = this.decode(a, 0).flat().map((c) => c.box).filter((b) => (b.score ?? 0) >= (opts.score ?? 0.5));
      return opts.nms === false ? boxes : runNms(boxes, { iou: opts.iou ?? 0.5 });
    });
  }

  /** 그림 한 장 → 상자들. nms: false 면 정리 전 상자 (점수 기준만 적용) */
  async detect(image: number[] | Float32Array | ImageInput, opts: { score?: number; iou?: number; nms?: boolean } = {}): Promise<Box[]> {
    this.ready();
    const [boxes] = await this.detectRows([{ x: this.pixelsOf(image), y: 0 }], opts);
    return boxes;
  }

  async predictMany(xs: (number[] | ImageInput | Float32Array)[]): Promise<Prediction[]> {
    const out: Prediction[] = [];
    for (const x of xs) out.push(await this.predict(x));
    return out;
  }

  async predict(x: number[] | ImageInput | Float32Array): Promise<Prediction> {
    const boxes = await this.detect(x);
    const best = boxes[0];
    return best ? { value: best.cls, label: best.label, probs: undefined } : { value: -1, label: '없음' };
  }

  async evaluate(data: Dataset): Promise<EvalResult & { meanIoU: number; precision: number; recall: number }> {
    this.ready();
    const d = requirePixels(data, '평가');
    const preds = await this.detectRows(d.rows, { score: 0.5, iou: 0.5 });
    const m = matchDetections(preds, d.rows.map((r) => r.boxes ?? []));
    return { count: d.rows.length, precision: m.precision, recall: m.recall, meanIoU: m.meanIoU, accuracy: m.recall, classNames: this.classNames.slice() };
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out = await super.inspect({ ...req, gridFor: undefined });
    if (req.gridFor && this.model) {
      const [a] = await this.forwardAll([{ x: this.pixelsOf(req.gridFor as number[]), y: 0 }]);
      out.cells = this.decode(a, 0);
    }
    return out;
  }
}
