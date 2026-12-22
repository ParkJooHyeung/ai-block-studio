import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { Dataset, EvalResult, InspectRequest, Inspection, ModelConfig, PixelDataset, Prediction, StepInfo } from '../types';
import { needNumber } from './base';
import { TfModel } from './tfbase';

/** v0.7 T15 그림-문장 쌍 데이터 */
export interface CaptionDataset {
  kind: 'captions';
  name: string;
  /** 그림 (PixelDataset 과 같은 모양) */
  width: number;
  height: number;
  channels: 1 | 3;
  classNames: string[];
  rows: { x: Float32Array | number[]; y: number; caption: string }[];
  /** 글자 사전 (문장 인코더용) */
  vocab: string[];
}

const NATIVE = ['영', '하나', '둘', '셋', '넷', '다섯', '여섯', '일곱', '여덟', '아홉'];
const SINO = ['영', '일', '이', '삼', '사', '오', '육', '칠', '팔', '구'];
const josa = (w: string) => ((w.charCodeAt(w.length - 1) - 0xac00) % 28 ? '을' : '를');

/** 숫자 d 를 설명하는 문장 세 가지 꼴 */
export function digitCaptions(d: number) {
  return [`${NATIVE[d]}${josa(NATIVE[d])} 쓴 그림`, `숫자 ${SINO[d]}`, `숫자 ${d}`];
}

function captionVocab() {
  const chars = new Set<string>();
  for (let d = 0; d < 10; d++) for (const c of digitCaptions(d)) for (const ch of c) chars.add(ch);
  return ['?', ...[...chars].sort()];
}

/**
 * 숫자 그림마다 설명 문장을 하나씩 붙인다 (세 꼴 중 무작위). KIND 'digits'.
 * 그림 데이터는 앱이 불러온 숫자 데이터를 그대로 넘긴다.
 */
export function captionPairs(images: PixelDataset, { kind = 'digits', seed = 1, forms = [0, 1, 2] }: { kind?: 'digits'; seed?: number; forms?: number[] } = {}): CaptionDataset {
  if (!forms.length || forms.some((f) => ![0, 1, 2].includes(f))) throw new EngineError('BAD_CONFIG', '문장 꼴은 0(…을 쓴 그림), 1(숫자 일), 2(숫자 1) 중에서 골라요.');
  if (kind !== 'digits') throw new EngineError('BAD_CONFIG', `'${kind}' 설명 데이터는 없어요. (digits)`);
  const rng = new Rng(seed);
  return {
    kind: 'captions',
    name: `${images.name} + 설명`,
    width: images.width,
    height: images.height,
    channels: images.channels,
    classNames: images.classNames.slice(),
    rows: images.rows.map((r) => ({ x: r.x, y: r.y, caption: digitCaptions(r.y)[forms[rng.int(forms.length)]] })),
    vocab: captionVocab(),
  };
}

export function requireCaptions(d: Dataset | undefined, who: string): CaptionDataset {
  const c = d as unknown as CaptionDataset;
  if (!c || c.kind !== 'captions') throw new EngineError('BAD_INPUT', `${who}: CLIP 은 그림-문장 쌍 데이터가 필요해요. ("그림 설명 쌍" 블록)`);
  if (!c.rows.length) throw new EngineError('NO_DATA', `${who}: 쌍이 하나도 없어요.`);
  return c;
}

/**
 * v0.7 T15 CLIP: 그림 인코더와 문장 인코더가 같은 dim 차원 공간에 점을 찍게 하고,
 * 짝인 그림-문장은 가깝게, 짝이 아닌 것은 멀게 (대칭 InfoNCE, 배우는 온도).
 * 그림: 펴서 은닉 128 → dim. 문장: 글자 임베딩 평균 → 은닉 64 → dim.
 */
export class CLIPModel extends TfModel {
  readonly type = 'clip' as const;
  readonly task = 'classification' as const;
  private shape?: [number, number, number];
  private vocab: string[] = [];
  private classNames: string[] = [];

  protected defaultLr() {
    return 0.003;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.dim, '공간 차원', 2, 256, true);
    needNumber(c.learningRate, '학습률', 0, 1);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.dim !== b.dim || a.hidden !== b.hidden || a.seed !== b.seed;
  }

  protected resetState() {
    this.shape = undefined;
  }

  private bind(data: Dataset | undefined, who: string) {
    const d = requireCaptions(data, who);
    const shape: [number, number, number] = [d.height, d.width, d.channels];
    if (this.shape) {
      if (shape.join() !== this.shape.join()) throw new EngineError('DIM_MISMATCH', '그림 크기가 바뀌었어요. 처음부터 다시 실행하세요.');
      return d;
    }
    this.shape = shape;
    this.vocab = d.vocab.slice();
    this.classNames = d.classNames.slice();
    const P = shape[0] * shape[1] * shape[2];
    const D = this.config.dim ?? 16;
    const H = this.config.hidden ?? 128;
    this.param('W1', [P, H], Math.sqrt(2 / P));
    this.param('b1', [H], 0);
    this.param('W2', [H, D]);
    this.param('b2', [D], 0);
    this.param('E', [this.vocab.length, 32], 0.3);
    this.param('U1', [32, 64]);
    this.param('c1', [64], 0);
    this.param('U2', [64, D]);
    this.param('c2', [D], 0);
    this.param('logScale', [1], 0);
    this.vars.logScale.assign(this.tf!.tensor1d([Math.log(1 / 0.07)]));
    return d;
  }

  private norm(x: TF.Tensor2D) {
    const tf = this.tf!;
    return tf.div(x, tf.add(tf.norm(x, 'euclidean', 1, true), 1e-8)) as TF.Tensor2D;
  }

  private encImg(x: TF.Tensor2D) {
    const tf = this.tf!;
    const v = this.vars;
    return this.norm(tf.add(tf.matMul(tf.relu(tf.add(tf.matMul(x, v.W1 as TF.Tensor2D), v.b1)), v.W2 as TF.Tensor2D), v.b2) as TF.Tensor2D);
  }

  private textIds(texts: string[]) {
    const idx = new Map(this.vocab.map((c, i) => [c, i]));
    const L = Math.max(1, ...texts.map((t) => Array.from(t).length));
    const ids = new Int32Array(texts.length * L);
    const m = new Float32Array(texts.length * L);
    texts.forEach((t, b) => Array.from(t).forEach((ch, j) => ((ids[b * L + j] = idx.get(ch) ?? 0), (m[b * L + j] = 1))));
    const tf = this.tf!;
    return { ids: tf.tensor2d(ids, [texts.length, L], 'int32'), m: tf.tensor2d(m, [texts.length, L]) };
  }

  private encText(ids: TF.Tensor2D, m: TF.Tensor2D) {
    const tf = this.tf!;
    const v = this.vars;
    const e = tf.gather(v.E, ids);
    const mean = tf.div(tf.sum(tf.mul(e, tf.expandDims(m, 2)), 1), tf.expandDims(tf.maximum(tf.sum(m, 1), 1), 1)) as TF.Tensor2D;
    return this.norm(tf.add(tf.matMul(tf.relu(tf.add(tf.matMul(mean, v.U1 as TF.Tensor2D), v.c1)), v.U2 as TF.Tensor2D), v.c2) as TF.Tensor2D);
  }

  private flat(rows: { x: ArrayLike<number> }[]) {
    const [h, w, c] = this.shape!;
    const P = h * w * c;
    const buf = new Float32Array(rows.length * P);
    rows.forEach((r, i) => buf.set(r.x, i * P));
    return this.tf!.tensor2d(buf, [rows.length, P]);
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    await this.ensureTf();
    const d = this.bind(data, 'CLIP');
    const tf = this.tf!;
    const t0 = performance.now();
    const order = this.rng.shuffle(d.rows.map((_, i) => i));
    const bs = this.config.batchSize ?? 64;
    let sum = 0;
    let n = 0;
    for (let s = 0; s < order.length; s += bs) {
      const rows = order.slice(s, s + bs).map((i) => d.rows[i]);
      if (rows.length < 2) continue;
      const x = this.flat(rows);
      const { ids, m } = this.textIds(rows.map((r) => r.caption));
      const B = rows.length;
      const loss = await this.trainOn(() => {
        const sc = tf.exp(tf.minimum(this.vars.logScale, Math.log(100)));
        const lg = tf.mul(tf.matMul(this.encImg(x), this.encText(ids, m), false, true), sc);
        const y = tf.oneHot(tf.range(0, B, 1, 'int32'), B);
        return tf.div(tf.add(tf.losses.softmaxCrossEntropy(y, lg), tf.losses.softmaxCrossEntropy(y, tf.transpose(lg))), 2) as TF.Scalar;
      });
      tf.dispose([x, ids, m]);
      sum += loss * B;
      n += B;
      await new Promise((r) => setTimeout(r, 0));
    }
    this.epoch++;
    const info: StepInfo = { epoch: this.epoch, loss: sum / Math.max(1, n), ...this.timeInfo(t0) };
    if (opts.validation) info.valAccuracy = (await this.evaluate(opts.validation)).zeroShotAccuracy;
    return info;
  }

  private ready() {
    if (!this.shape) throw new EngineError('NOT_TRAINED', 'CLIP 을 먼저 학습시키세요.');
  }

  private async imgEmb(rows: { x: ArrayLike<number> }[]) {
    const tf = this.tf!;
    const out: number[][] = [];
    for (let s = 0; s < rows.length; s += 256) {
      const x = this.flat(rows.slice(s, s + 256));
      const e = tf.tidy(() => this.encImg(x));
      out.push(...((await e.array()) as number[][]));
      tf.dispose([x, e]);
    }
    return out;
  }

  async textEmbeddings(texts: string[]) {
    this.ready();
    const tf = this.tf!;
    const { ids, m } = this.textIds(texts);
    const e = tf.tidy(() => this.encText(ids, m));
    const out = (await e.array()) as number[][];
    tf.dispose([ids, m, e]);
    return out;
  }

  async imageEmbeddings(data: Dataset | { x: ArrayLike<number> }[]) {
    this.ready();
    return this.imgEmb(Array.isArray(data) ? data : (data as unknown as PixelDataset).rows);
  }

  /** 문장으로 그림 찾기: 가장 가까운 k 장 (행 번호, 점수, 숫자) */
  async retrieve(text: string, data: Dataset, k = 8) {
    this.ready();
    const rows = (data as unknown as PixelDataset).rows;
    const [q] = await this.textEmbeddings([text]);
    const e = await this.imgEmb(rows);
    return e
      .map((v, i) => ({ index: i, score: v.reduce((a, x, j) => a + x * q[j], 0), label: rows[i].y }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k);
  }

  /** 제로샷 분류: 숫자마다 문장 (기본 "숫자 d" 꼴 대신 세 꼴 평균) 과 가장 가까운 것을 고른다 */
  private async classText() {
    const all = await this.textEmbeddings(Array.from({ length: 10 }, (_, d) => digitCaptions(d)).flat());
    return Array.from({ length: 10 }, (_, d) => {
      const v = [0, 1, 2].map((j) => all[d * 3 + j]).reduce((a, b) => a.map((x, i) => x + b[i]));
      const z = Math.hypot(...v) || 1;
      return v.map((x) => x / z);
    });
  }

  async predict(x: unknown): Promise<Prediction> {
    this.ready();
    const [e] = await this.imgEmb([{ x: x as number[] }]);
    const T = await this.classText();
    const s = T.map((t) => t.reduce((a, v, i) => a + v * e[i], 0));
    const b = s.indexOf(Math.max(...s));
    return { value: b, probs: s, label: this.classNames[b] ?? String(b) };
  }

  /**
   * retrievalAccuracy: 숫자 10개의 "…을 쓴 그림" 문장마다 가장 가까운 8장 중 맞는 숫자 비율의 평균.
   * zeroShotAccuracy: 그림마다 숫자 문장 10개 중 가장 가까운 것을 고른 정확도 (이름표로 학습한 적 없음).
   */
  async evaluate(data: Dataset, { form = 0 }: { form?: number } = {}): Promise<EvalResult & { retrievalAccuracy: number; zeroShotAccuracy: number }> {
    this.ready();
    const rows = (data as unknown as PixelDataset).rows;
    if (!rows?.length) throw new EngineError('NO_DATA', '평가할 그림이 없어요.');
    const e = await this.imgEmb(rows);
    const q = await this.textEmbeddings(Array.from({ length: 10 }, (_, d) => digitCaptions(d)[form]));
    let ret = 0;
    q.forEach((t, d) => {
      const top = e
        .map((v, i) => ({ s: v.reduce((a, x, j) => a + x * t[j], 0), y: rows[i].y }))
        .sort((a, b) => b.s - a.s)
        .slice(0, 8);
      ret += top.filter((r) => r.y === d).length / 8;
    });
    const T = await this.classText();
    let ok = 0;
    e.forEach((v, i) => {
      const s = T.map((t) => t.reduce((a, x, j) => a + x * v[j], 0));
      if (s.indexOf(Math.max(...s)) === rows[i].y) ok++;
    });
    return { count: rows.length, retrievalAccuracy: ret / 10, zeroShotAccuracy: ok / rows.length, accuracy: ok / rows.length };
  }

  async inspect(_req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'clip', epoch: this.epoch };
    if (!this.shape) return out;
    out.totalParams = this.totalParams();
    return out;
  }
}
