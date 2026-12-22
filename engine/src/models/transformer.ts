import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, PixelDataset, Prediction, StepInfo } from '../types';
import { needNumber } from './base';
import { requirePixels } from './cnn';
import { TfModel, layerNorm, makeBlockParams, transformerBlock } from './tfbase';

export const TRANSFORMER_DEFAULTS = { depth: 2, heads: 2, dim: 32, context: 32, learningRate: 0.003, batchSize: 32 };

export function validateTransformer(c: ModelConfig) {
  needNumber(c.depth, '층 수', 1, 12, true);
  needNumber(c.heads, '헤드 수', 1, 16, true);
  needNumber(c.dim, '차원', 4, 512, true);
  needNumber(c.context, '문맥 길이', 4, 256, true);
  needNumber(c.patch, '패치 크기', 1, 32, true);
  needNumber(c.learningRate, '학습률', 0, 1);
  needNumber(c.batchSize, '배치 크기', 1, 4096, true);
  const D = c.dim ?? TRANSFORMER_DEFAULTS.dim;
  const H = c.heads ?? TRANSFORMER_DEFAULTS.heads;
  if (D % H !== 0) throw new EngineError('BAD_CONFIG', `차원(${D})이 헤드 수(${H})로 나누어떨어져야 해요.`);
}

export const structural = (a: ModelConfig, b: ModelConfig) =>
  (['depth', 'heads', 'dim', 'context', 'patch', 'positional', 'seed', 'objective', 'experts', 'topK'] as const).some((k) => a[k] !== b[k]);

/**
 * N19 ViT (T4): 그림을 patch×patch 조각으로 자르고 조각 하나를 "단어"처럼 트랜스포머에 넣는다.
 * 맨 앞에 분류 토큰(CLS)을 붙이고, 마지막 층의 CLS 로 클래스를 고른다. 어텐션은 앞뒤 모두 본다.
 */
export class ViTModel extends TfModel {
  readonly type = 'vit' as const;
  readonly task = 'classification' as const;
  private shape?: [number, number, number];
  private classNames: string[] = [];

  protected defaultLr() {
    return 0.002;
  }

  protected validate(c: ModelConfig) {
    validateTransformer(c);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return structural(a, b);
  }

  protected resetState() {
    this.shape = undefined;
  }

  private get cfg() {
    const c = this.config;
    return { L: c.depth ?? TRANSFORMER_DEFAULTS.depth, H: c.heads ?? TRANSFORMER_DEFAULTS.heads, D: c.dim ?? TRANSFORMER_DEFAULTS.dim, P: c.patch ?? 7, pos: c.positional ?? true };
  }

  private grid() {
    const [h, w] = this.shape!;
    const { P } = this.cfg;
    return [Math.floor(h / P), Math.floor(w / P)] as [number, number];
  }

  private async bind(data: Dataset | undefined, who: string) {
    const d = requirePixels(data, who);
    await this.ensureTf();
    const shape: [number, number, number] = [d.height, d.width, d.channels];
    const K = Math.max(d.classNames.length, 1 + Math.max(...d.rows.map((r) => r.y)));
    if (this.shape) {
      if (shape.join() !== this.shape.join()) throw new EngineError('DIM_MISMATCH', '학습 중에 그림 크기가 바뀌었어요. 처음부터 다시 실행하세요.');
      return d;
    }
    const { L, D, P } = this.cfg;
    if (P > Math.min(d.height, d.width)) throw new EngineError('BAD_CONFIG', `패치 크기(${P})가 그림(${d.width}×${d.height})보다 커요.`);
    this.shape = shape;
    this.classNames = d.classNames.slice();
    const [gh, gw] = this.grid();
    this.param('Wp', [P * P * d.channels, D], Math.sqrt(1 / (P * P * d.channels)));
    this.param('bp', [D], 0);
    this.param('cls', [1, 1, D], 0.1);
    this.param('pos', [gh * gw + 1, D], 0.1);
    for (let i = 0; i < L; i++) makeBlockParams(this, i, D);
    this.param('lnfg', [D], 'ones');
    this.param('lnfb', [D], 0);
    this.param('Wout', [D, K], Math.sqrt(1 / D));
    this.param('bout', [K], 0);
    return d;
  }

  /** x [B, h, w, c] → 패치 [B, N, P*P*c] */
  private patches(x: TF.Tensor4D) {
    const tf = this.tf!;
    const { P } = this.cfg;
    const [B, , , c] = x.shape;
    const [gh, gw] = this.grid();
    const crop = tf.slice(x, [0, 0, 0, 0], [B, gh * P, gw * P, c]);
    const r = tf.reshape(crop, [B, gh, P, gw, P, c]);
    return tf.reshape(tf.transpose(r, [0, 1, 3, 2, 4, 5]), [B, gh * gw, P * P * c]) as TF.Tensor3D;
  }

  private forward(x: TF.Tensor4D) {
    const tf = this.tf!;
    const v = this.vars;
    const { L, H, D, P, pos } = this.cfg;
    const B = x.shape[0];
    const p = this.patches(x);
    const N = p.shape[1];
    let h = tf.reshape(tf.add(tf.matMul(tf.reshape(p, [B * N, -1]), v.Wp as TF.Tensor2D), v.bp), [B, N, D]) as TF.Tensor3D;
    h = tf.concat([tf.tile(v.cls, [B, 1, 1]), h], 1) as TF.Tensor3D;
    if (pos) h = tf.add(h, v.pos) as TF.Tensor3D;
    void P;
    const atts: TF.Tensor4D[] = [];
    for (let i = 0; i < L; i++) {
      const r = transformerBlock(tf, h, v, i, H, false);
      h = r.x;
      atts.push(r.att);
    }
    const c = tf.reshape(tf.slice(layerNorm(tf, h, v.lnfg, v.lnfb), [0, 0, 0], [B, 1, D]), [B, D]) as TF.Tensor2D;
    return { logits: tf.add(tf.matMul(c, v.Wout as TF.Tensor2D), v.bout) as TF.Tensor2D, atts };
  }

  private toX(rows: { x: ArrayLike<number> }[]) {
    const [h, w, c] = this.shape!;
    const buf = new Float32Array(rows.length * h * w * c);
    rows.forEach((r, i) => buf.set(r.x, i * h * w * c));
    return this.tf!.tensor4d(buf, [rows.length, h, w, c]);
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const d = await this.bind(data, 'ViT');
    const tf = this.tf!;
    const t0 = performance.now();
    const order = this.rng.shuffle(d.rows.map((_, i) => i));
    const bs = this.config.batchSize ?? 32;
    const K = this.vars.bout.shape[0];
    for (let s = 0; s < order.length; s += bs) {
      const rows = order.slice(s, s + bs).map((i) => d.rows[i]);
      const x = this.toX(rows);
      const y = tf.oneHot(tf.tensor1d(rows.map((r) => r.y), 'int32'), K);
      await this.trainOn(() => tf.neg(tf.mean(tf.sum(tf.mul(y, tf.logSoftmax(this.forward(x).logits)), 1))) as TF.Scalar);
      tf.dispose([x, y]);
      await new Promise((r) => setTimeout(r, 0));
    }
    this.epoch++;
    const m = await this.measure(d);
    const info: StepInfo = { epoch: this.epoch, loss: m.loss, accuracy: m.accuracy, ...this.timeInfo(t0) };
    if (!Number.isFinite(m.loss)) info.diverged = true;
    if (opts.validation) {
      const v = await this.measure(requirePixels(opts.validation, '검증'));
      info.valLoss = v.loss;
      info.valAccuracy = v.accuracy;
    }
    return info;
  }

  private async probsOf(rows: { x: ArrayLike<number> }[]) {
    const tf = this.tf!;
    const out: number[][] = [];
    for (let s = 0; s < rows.length; s += 128) {
      const x = this.toX(rows.slice(s, s + 128));
      const p = tf.tidy(() => tf.softmax(this.forward(x).logits));
      out.push(...((await p.array()) as number[][]));
      tf.dispose([x, p]);
    }
    return out;
  }

  private async measure(d: PixelDataset) {
    const ps = await this.probsOf(d.rows);
    let loss = 0;
    let correct = 0;
    ps.forEach((p, i) => {
      loss -= Math.log(Math.max(p[d.rows[i].y], 1e-7));
      if (p.indexOf(Math.max(...p)) === d.rows[i].y) correct++;
    });
    return { loss: loss / ps.length, accuracy: correct / ps.length };
  }

  private ready() {
    if (!this.shape) throw new EngineError('NOT_TRAINED', 'ViT 를 먼저 학습시키세요.');
  }

  private pix(x: number[] | Float32Array | ImageInput) {
    const [h, w, c] = this.shape!;
    if (!(Array.isArray(x) || x instanceof Float32Array)) throw new EngineError('BAD_INPUT', 'ViT 에는 그림 데이터의 한 장(픽셀 배열)을 넣어 주세요.');
    if (x.length !== h * w * c) throw new EngineError('DIM_MISMATCH', `그림 픽셀이 ${h * w * c}개여야 하는데 ${x.length}개예요.`);
    return { x };
  }

  async predict(x: number[] | ImageInput | Float32Array): Promise<Prediction> {
    this.ready();
    const [p] = await this.probsOf([this.pix(x)]);
    const b = p.indexOf(Math.max(...p));
    return { value: b, probs: p, label: this.classNames[b] };
  }

  async evaluate(data: Dataset): Promise<EvalResult & { mistakeIndices?: number[] }> {
    this.ready();
    const d = requirePixels(data, '평가');
    const ps = await this.probsOf(d.rows);
    const K = this.classNames.length;
    const confusion = Array.from({ length: K }, () => new Array(K).fill(0));
    const mistakeIndices: number[] = [];
    let correct = 0;
    ps.forEach((p, i) => {
      const b = p.indexOf(Math.max(...p));
      const y = d.rows[i].y;
      if (confusion[y] && b < K) confusion[y][b]++;
      if (b === y) correct++;
      else mistakeIndices.push(i);
    });
    return { count: ps.length, accuracy: correct / ps.length, confusion, classNames: this.classNames.slice(), mistakeIndices };
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'vit', epoch: this.epoch };
    const { L, H, D, P } = this.cfg;
    out.architecture = [L, H, D, P];
    if (!this.shape) return out;
    out.totalParams = this.totalParams();
    out.patchGrid = this.grid();
    out.classNames = this.classNames.slice();
    if (req.featureMapsFor) {
      const tf = this.tf!;
      const x = this.toX([this.pix(req.featureMapsFor as number[])]);
      const r = tf.tidy(() => this.forward(x).atts.map((a) => tf.squeeze(a, [0])));
      out.attention = (await Promise.all(r.map((a) => a.array()))) as number[][][][];
      tf.dispose([x, ...r]);
    }
    return out;
  }
}
