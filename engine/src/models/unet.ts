import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import type { SegmentationDataset } from '../data/v05';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo } from '../types';
import { needNumber } from './base';
import { TfModel } from './tfbase';

export interface UNetSpec {
  size: number;
  inChannels: number;
  outChannels: number;
  levels: number;
  filters: number;
  skip: boolean;
  outActivation: 'softmax' | 'linear' | 'sigmoid';
  name: string;
  /** 조건 입력 채널 수 (디퓨전: 시간 1 + 이름표 K). 주면 두 번째 입력을 받아 모든 단계에 크기를 맞춰 이어 붙인다 */
  condChannels?: number;
  /** 가중치 초기값 시드. 주면 층마다 seed + 번호로 정해서 같은 시드면 늘 같은 출발점 (없으면 TF.js 기본: 실행마다 다름) */
  seed?: number;
}

/**
 * 초소형 U-Net (T8 분할, N22 디퓨전이 같이 쓴다).
 * 줄이기: [합성곱 3×3 ×2 → 최대 풀링 2] × levels, 바닥 합성곱, 키우기: [업샘플 2 → (건너 잇기: 같은 크기의 줄이기 출력과 이어 붙이기) → 합성곱 ×2] × levels, 1×1 합성곱 출력.
 * 층 이름: down1_a, down1_b, pool1, bottom_a, up1, skip1, up1_a, up1_b, out (화면용 한국어는 koreanUNetName).
 */
export function buildUNet(tf: typeof TF, s: UNetSpec): TF.LayersModel {
  if (s.size % 2 ** s.levels !== 0) throw new EngineError('BAD_CONFIG', `그림 크기(${s.size})가 2^${s.levels} 로 나누어떨어져야 해요. 단계 수를 줄이세요.`);
  const L = tf.layers;
  const input = tf.input({ shape: [s.size, s.size, s.inChannels], name: `${s.name}_in` });
  let k = 0;
  const init = () => (s.seed === undefined ? undefined : tf.initializers.glorotUniform({ seed: s.seed + 101 * ++k }));
  const conv = (x: TF.SymbolicTensor, f: number, nm: string) => L.conv2d({ filters: f, kernelSize: 3, padding: 'same', activation: 'relu', kernelInitializer: init(), name: `${s.name}_${nm}` }).apply(x) as TF.SymbolicTensor;
  const cond = s.condChannels ? tf.input({ shape: [s.size, s.size, s.condChannels], name: `${s.name}_cond` }) : undefined;
  // 단계 level 의 크기(size / 2^level)에 맞춘 조건 맵
  const condAt: TF.SymbolicTensor[] = [];
  if (cond) {
    condAt.push(cond);
    for (let i = 1; i <= s.levels; i++) condAt.push(L.averagePooling2d({ poolSize: 2 ** i, name: `${s.name}_cond${i}` }).apply(cond) as TF.SymbolicTensor);
  }
  const withCond = (x: TF.SymbolicTensor, level: number, nm: string) => (cond ? (L.concatenate({ name: `${s.name}_${nm}` }).apply([x, condAt[level]]) as TF.SymbolicTensor) : x);
  let x: TF.SymbolicTensor = input;
  const saved: TF.SymbolicTensor[] = [];
  for (let i = 1; i <= s.levels; i++) {
    const f = s.filters * 2 ** (i - 1);
    x = conv(conv(withCond(x, i - 1, `cin_d${i}`), f, `down${i}_a`), f, `down${i}_b`);
    saved.push(x);
    x = L.maxPooling2d({ poolSize: 2, name: `${s.name}_pool${i}` }).apply(x) as TF.SymbolicTensor;
  }
  x = conv(withCond(x, s.levels, 'cin_b'), s.filters * 2 ** s.levels, 'bottom_a');
  for (let i = s.levels; i >= 1; i--) {
    const f = s.filters * 2 ** (i - 1);
    x = L.upSampling2d({ size: [2, 2], name: `${s.name}_up${i}` }).apply(x) as TF.SymbolicTensor;
    if (s.skip) x = L.concatenate({ name: `${s.name}_skip${i}` }).apply([x, saved[i - 1]]) as TF.SymbolicTensor;
    x = conv(conv(withCond(x, i - 1, `cin_u${i}`), f, `up${i}_a`), f, `up${i}_b`);
  }
  const out = L.conv2d({ filters: s.outChannels, kernelSize: 1, padding: 'same', activation: s.outActivation, kernelInitializer: init(), name: `${s.name}_out` }).apply(x) as TF.SymbolicTensor;
  return tf.model({ inputs: cond ? [input, cond] : input, outputs: out, name: s.name });
}

export function koreanUNetName(n: string) {
  return n
    .replace(/^.*?_/, '')
    .replace(/^down(\d+)_([ab])$/, (_, i, k) => `줄이기${i} ${k === 'a' ? '첫' : '둘째'} 합성곱`)
    .replace(/^pool(\d+)$/, '줄이기$1 풀링')
    .replace(/^bottom_a$/, '바닥 합성곱')
    .replace(/^up(\d+)$/, '키우기$1 업샘플')
    .replace(/^skip(\d+)$/, '건너 잇기$1')
    .replace(/^up(\d+)_([ab])$/, (_, i, k) => `키우기${i} ${k === 'a' ? '첫' : '둘째'} 합성곱`)
    .replace(/^out$/, '출력')
    .replace(/^in$/, '입력');
}

export function requireSeg(data: Dataset | undefined, who: string): SegmentationDataset {
  const d = data as unknown as SegmentationDataset;
  if (!d || d.kind !== 'segmentation') throw new EngineError('BAD_INPUT', `${who}: 분할 모델은 픽셀마다 정답이 있는 데이터가 필요해요. ("도형 분할 데이터" 블록)`);
  if (!d.rows.length) throw new EngineError('NO_DATA', `${who}: 그림이 한 장도 없어요.`);
  return d;
}

/** T8 U-Net: 픽셀마다 클래스를 고른다. skip 을 끄면 건너 잇기 없는 인코더-디코더 (경계가 뭉개진다) */
export class UNetModel extends TfModel {
  readonly type = 'unet' as const;
  readonly task = 'classification' as const;
  private net?: TF.LayersModel;
  private spec?: UNetSpec;
  private classNames: string[] = [];

  protected defaultLr() {
    return 0.01;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.levels, '단계 수', 1, 4, true);
    needNumber(c.filters, '필터 수', 1, 64, true);
    needNumber(c.learningRate, '학습률', 0, 1);
    needNumber(c.batchSize, '배치 크기', 1, 4096, true);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.levels !== b.levels || a.filters !== b.filters || (a.skip ?? true) !== (b.skip ?? true) || a.seed !== b.seed;
  }

  protected layerModels() {
    return this.net ? [this.net] : [];
  }

  protected resetState() {
    this.net = undefined;
    this.spec = undefined;
  }

  private async bind(data: Dataset | undefined, who: string) {
    const d = requireSeg(data, who);
    const tf = await this.ensureTf();
    if (d.width !== d.height) throw new EngineError('BAD_INPUT', '분할 모델은 정사각형 그림만 받아요.');
    if (this.spec) {
      if (this.spec.size !== d.width || this.spec.inChannels !== d.channels) throw new EngineError('DIM_MISMATCH', '학습 중에 그림 크기가 바뀌었어요. 처음부터 다시 실행하세요.');
      return d;
    }
    this.spec = {
      size: d.width,
      inChannels: d.channels,
      outChannels: d.classNames.length,
      levels: this.config.levels ?? 2,
      filters: this.config.filters ?? 8,
      skip: this.config.skip ?? true,
      outActivation: 'softmax',
      name: 'unet',
      seed: this.config.seed ?? 42,
    };
    this.classNames = d.classNames.slice();
    this.net = buildUNet(tf, this.spec);
    return d;
  }

  private toX(rows: { x: ArrayLike<number> }[]) {
    const s = this.spec!;
    const n = s.size * s.size * s.inChannels;
    const buf = new Float32Array(rows.length * n);
    rows.forEach((r, i) => buf.set(r.x, i * n));
    return this.tf!.tensor4d(buf, [rows.length, s.size, s.size, s.inChannels]);
  }

  private toY(rows: { mask: ArrayLike<number> }[]) {
    const s = this.spec!;
    const buf = new Int32Array(rows.length * s.size * s.size);
    rows.forEach((r, i) => buf.set(r.mask, i * s.size * s.size));
    return this.tf!.oneHot(this.tf!.tensor1d(buf, 'int32'), s.outChannels);
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const d = await this.bind(data, 'U-Net');
    const tf = this.tf!;
    const t0 = performance.now();
    const order = this.rng.shuffle(d.rows.map((_, i) => i));
    const bs = this.config.batchSize ?? 16;
    const vars = this.weightsOf(this.net!);
    const K = this.spec!.outChannels;
    let loss = 0;
    for (let s = 0; s < order.length; s += bs) {
      const rows = order.slice(s, s + bs).map((i) => d.rows[i]);
      const x = this.toX(rows);
      const y = this.toY(rows);
      loss +=
        (await this.trainOn(() => {
          const p = tf.reshape(this.net!.apply(x, { training: true }) as TF.Tensor, [-1, K]);
          // 배경이 대부분이라 처음에 "전부 배경" 에 머물지 않게 물체 픽셀에 무게 fgWeight (기본 4)
          const ce = tf.neg(tf.sum(tf.mul(y, tf.log(tf.clipByValue(p, 1e-7, 1))), 1));
          const fw = this.config.fgWeight ?? 4;
          const w = tf.add(1, tf.mul(fw - 1, tf.sub(1, tf.reshape(tf.slice(y, [0, 0], [-1, 1]), [-1]))));
          return tf.div(tf.sum(tf.mul(ce, w)), tf.sum(w)) as TF.Scalar;
        }, vars)) * rows.length;
      tf.dispose([x, y]);
      await new Promise((r) => setTimeout(r, 0));
    }
    this.epoch++;
    // 학습 정확도는 앞 64장으로만 (전부 다시 계산하면 에폭마다 시간이 꽤 든다)
    const ev = await this.evaluate({ ...d, rows: d.rows.slice(0, 64) });
    const info: StepInfo = { epoch: this.epoch, loss: loss / d.rows.length, accuracy: ev.pixelAccuracy, ...this.timeInfo(t0) };
    if (!Number.isFinite(info.loss!)) info.diverged = true;
    if (opts.validation) {
      const v = await this.evaluate(requireSeg(opts.validation, '검증'));
      info.valAccuracy = v.pixelAccuracy;
    }
    return info;
  }

  private ready() {
    if (!this.net) throw new EngineError('NOT_TRAINED', 'U-Net 을 먼저 학습시키세요.');
  }

  private async masks(rows: { x: ArrayLike<number> }[], withProbs = false) {
    const tf = this.tf!;
    const S = this.spec!.size;
    const out: { mask: number[][]; probs?: number[][][] }[] = [];
    for (let s = 0; s < rows.length; s += 64) {
      const x = this.toX(rows.slice(s, s + 64));
      const p = this.net!.predict(x) as TF.Tensor4D;
      const am = tf.argMax(p, -1);
      const ms = (await am.array()) as number[][][];
      const ps = withProbs ? ((await p.array()) as number[][][][]) : undefined;
      ms.forEach((m, i) => out.push({ mask: m, probs: ps?.[i] }));
      tf.dispose([x, p, am]);
    }
    void S;
    return out;
  }

  private pix(x: number[] | Float32Array | ImageInput) {
    const s = this.spec!;
    const n = s.size * s.size * s.inChannels;
    if (!(Array.isArray(x) || x instanceof Float32Array)) throw new EngineError('BAD_INPUT', 'U-Net 에는 그림 데이터의 한 장(픽셀 배열)을 넣어 주세요.');
    if (x.length !== n) throw new EngineError('DIM_MISMATCH', `그림 픽셀이 ${n}개여야 하는데 ${x.length}개예요.`);
    return { x };
  }

  async segment(image: number[] | Float32Array | ImageInput) {
    this.ready();
    return (await this.masks([this.pix(image)]))[0].mask;
  }

  async predict(x: number[] | ImageInput | Float32Array): Promise<Prediction> {
    const m = await this.segment(x);
    // 배경이 아닌 픽셀이 가장 많은 클래스
    const cnt = new Array(this.classNames.length).fill(0);
    m.flat().forEach((c) => c > 0 && cnt[c]++);
    const b = cnt.indexOf(Math.max(...cnt));
    return { value: b, label: this.classNames[b] };
  }

  async evaluate(data: Dataset): Promise<EvalResult> {
    this.ready();
    const d = requireSeg(data, '평가');
    const K = this.classNames.length;
    const inter = new Array(K).fill(0);
    const uni = new Array(K).fill(0);
    let ok = 0;
    let all = 0;
    const ms = await this.masks(d.rows);
    ms.forEach(({ mask }, i) => {
      const S = mask.length;
      const truth = d.rows[i].mask;
      for (let y = 0; y < S; y++)
        for (let x = 0; x < S; x++) {
          const p = mask[y][x];
          const t = truth[y * S + x];
          all++;
          if (p === t) {
            ok++;
            inter[t]++;
            uni[t]++;
          } else {
            uni[t]++;
            uni[p]++;
          }
        }
    });
    const classIoU = inter.map((v, k) => (uni[k] ? v / uni[k] : 1));
    const fg = classIoU.slice(1);
    return { count: d.rows.length, pixelAccuracy: ok / all, accuracy: ok / all, classIoU, meanIoU: fg.reduce((a, b) => a + b, 0) / (fg.length || 1), classNames: this.classNames.slice() };
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'unet', epoch: this.epoch };
    if (!this.net) return out;
    out.totalParams = this.totalParams();
    out.classNames = this.classNames.slice();
    out.layers = this.net.layers.map((l) => {
      const name = l.name.replace(/^unet_/, '');
      const shape = (Array.isArray(l.outputShape[0]) ? l.outputShape[0] : l.outputShape) as (number | null)[];
      return { name, label: koreanUNetName(l.name), kind: l.getClassName(), outputShape: shape.slice(1) as number[], params: l.countParams() };
    });
    if (req.segmentFor) out.segmentation = (await this.masks([this.pix(req.segmentFor as number[])], true))[0];
    return out;
  }
}
