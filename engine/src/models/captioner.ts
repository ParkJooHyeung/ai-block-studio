import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import { generateDetection } from '../data/pixels';
import type { Dataset, EvalResult, InspectRequest, Inspection, ModelConfig, PixelDataset, Prediction, StepInfo } from '../types';
import { needNumber } from './base';
import { layerNorm, makeBlockParams, TfModel } from './tfbase';

/** v0.7 T35 도형 장면 + 설명 문장 ("동그라미 2개, 세모 1개") */
export interface ShapeCaptionDataset extends Omit<PixelDataset, 'kind'> {
  kind: 'captions';
  rows: (PixelDataset['rows'][number] & { caption: string })[];
  vocab: string[];
}

const CAP_WORDS = ['<끝>', '동그라미', '네모', '세모', '1개', '2개', '3개', ','];

/** 상자 정답으로 설명 문장 만들기: 종류 순서(동그라미→네모→세모)대로 "종류 N개" 를 쉼표로 잇는다 */
export function shapeCaption(boxes: { cls: number }[], classNames: string[]) {
  const cnt = classNames.map((_, c) => boxes.filter((b) => b.cls === c).length);
  return cnt
    .map((n, c) => (n ? `${classNames[c]} ${n}개` : ''))
    .filter(Boolean)
    .join(', ');
}

export function generateShapeCaptions({ n = 600, size = 64, seed = 1, maxObjects = 3 }: { n?: number; size?: number; seed?: number; maxObjects?: number } = {}): ShapeCaptionDataset {
  const d = generateDetection({ n, size, seed, maxObjects });
  return { ...d, kind: 'captions', name: `도형 장면 + 설명 ${n}장`, rows: d.rows.map((r) => ({ ...r, caption: shapeCaption(r.boxes ?? [], d.classNames) })), vocab: CAP_WORDS.slice() };
}

function tokenize(caption: string) {
  return caption
    .replace(/,/g, ' , ')
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => {
      const i = CAP_WORDS.indexOf(w);
      if (i < 0) throw new EngineError('BAD_INPUT', `설명에 모르는 낱말 '${w}' 이 있어요.`);
      return i;
    });
}

const detok = (ids: number[]) => ids.map((i) => CAP_WORDS[i]).join(' ').replace(/ ,/g, ',');

/**
 * v0.7 T35 VLM 원리판 (LLaVA·Florence 식): 그림 인코더 → 시각 토큰 tokens 개 → 연결 층(bridge) → 작은 언어 모델(트랜스포머 디코더)이 설명을 한 낱말씩.
 * 그림 인코더는 먼저 "어떤 도형이 있나" 만 배운 뒤 얼린다 (실제 VLM 이 미리 학습된 비전 모델을 쓰는 것처럼). 개수는 모른다.
 * bridge: true = 배우는 연결 층 (2층 MLP), false = 배우지 않는 고정 무작위 연결 → 언어 모델이 시각 특징을 알아듣기 어렵다.
 * tokens 4 / 16 / 64 = 시각 특징을 2×2 / 4×4 / 8×8 칸으로 평균해 넘긴다 (적으면 개수 세기가 어렵다).
 */
export class CaptionerModel extends TfModel {
  readonly type = 'captioner' as const;
  readonly task = 'generation' as const;
  private shape?: [number, number];
  private classNames: string[] = [];
  private D = 32;
  private V = CAP_WORDS.length;
  private maxLen = 12;
  private encoderVars: TF.Variable[] = [];

  protected defaultLr() {
    return 0.003;
  }

  protected validate(c: ModelConfig) {
    if (c.tokens !== undefined && ![4, 16, 64].includes(c.tokens)) throw new EngineError('BAD_CONFIG', '시각 토큰 수는 4, 16, 64 중 하나예요.');
    needNumber(c.learningRate, '학습률', 0, 1);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.tokens !== b.tokens || a.bridge !== b.bridge || a.seed !== b.seed;
  }

  protected resetState() {
    this.shape = undefined;
    this.encoderVars = [];
  }

  private get nTok() {
    return this.config.tokens ?? 16;
  }

  private requireCap(data: Dataset | undefined, who: string) {
    const d = data as unknown as ShapeCaptionDataset;
    if (!d || d.kind !== 'captions' || !d.rows?.[0] || !('boxes' in d.rows[0])) throw new EngineError('BAD_INPUT', `${who}: 도형 장면 설명 쌍 데이터가 필요해요. ("그림 설명 쌍 [도형]" 블록)`);
    return d;
  }

  private images(rows: { x: ArrayLike<number> }[]) {
    const [h, w] = this.shape!;
    const buf = new Float32Array(rows.length * h * w);
    rows.forEach((r, i) => buf.set(r.x, i * h * w));
    return this.tf!.tensor4d(buf, [rows.length, h, w, 1]);
  }

  /** 그림 → 특징 지도 [B, h/8, w/8, 32] */
  private encode(x: TF.Tensor4D) {
    const tf = this.tf!;
    const v = this.vars;
    const conv = (z: TF.Tensor4D, K: TF.Tensor, b: TF.Tensor) => tf.maxPool(tf.relu(tf.add(tf.conv2d(z, K as TF.Tensor4D, 1, 'same'), b)) as TF.Tensor4D, 2, 2, 'valid');
    return conv(conv(conv(x, v.K1, v.k1), v.K2, v.k2), v.K3, v.k3);
  }

  private visualTokens(x: TF.Tensor4D) {
    const tf = this.tf!;
    const v = this.vars;
    let f = this.encode(x);
    const side = Math.round(Math.sqrt(this.nTok));
    const pool = f.shape[1] / side;
    if (pool > 1) f = tf.avgPool(f, pool, pool, 'valid');
    const B = x.shape[0];
    const flat = tf.reshape(f, [B * this.nTok, 32]) as TF.Tensor2D;
    const br = this.config.bridge === false ? tf.matMul(flat, v.Rfix as TF.Tensor2D) : tf.matMul(tf.relu(tf.add(tf.matMul(flat, v.P1 as TF.Tensor2D), v.p1)), v.P2 as TF.Tensor2D);
    return tf.add(tf.reshape(br, [B, this.nTok, this.D]), v.vpos) as TF.Tensor3D;
  }

  /** 시각 토큰 + 낱말들 → 다음 낱말 로짓 [B, T, V] (그림은 앞에 붙고 낱말은 앞 낱말만 본다) */
  private decode(vis: TF.Tensor3D, ids: TF.Tensor2D) {
    const tf = this.tf!;
    const v = this.vars;
    const [B, T] = ids.shape;
    const N = this.nTok;
    const emb = tf.add(tf.gather(v.E, ids), tf.slice(v.tpos, [0, 0], [T, this.D])) as TF.Tensor3D;
    let h = tf.concat([vis, emb], 1) as TF.Tensor3D;
    // prefix-LM: 그림 토큰끼리는 서로 다 보고, 낱말은 그림 전부 + 앞 낱말만
    const L = N + T;
    const m = new Float32Array(L * L);
    for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) m[i * L + j] = j < N || (i >= N && j <= i) ? 0 : -1e9;
    const mask = tf.tensor2d(m, [L, L]);
    for (let i = 0; i < 2; i++) h = this.block(h, i, mask);
    const out = tf.slice(h, [0, N, 0], [B, T, this.D]);
    const z = tf.reshape(layerNorm(tf, out, v.lnog, v.lnob), [B * T, this.D]) as TF.Tensor2D;
    return tf.reshape(tf.add(tf.matMul(z, v.Wout as TF.Tensor2D), v.bout), [B, T, this.V]) as TF.Tensor3D;
  }

  private block(x: TF.Tensor3D, i: number, mask: TF.Tensor) {
    const tf = this.tf!;
    const v = this.vars;
    const [B, T, D] = x.shape;
    const H = 2;
    const hd = D / H;
    const xn = layerNorm(tf, x, v[`ln1g${i}`], v[`ln1b${i}`]);
    const proj = (W: TF.Tensor) => tf.transpose(tf.reshape(tf.matMul(tf.reshape(xn, [B * T, D]), W as TF.Tensor2D), [B, T, H, hd]), [0, 2, 1, 3]);
    const s = tf.add(tf.div(tf.matMul(proj(v[`Wq${i}`]), proj(v[`Wk${i}`]), false, true), Math.sqrt(hd)), mask);
    const o = tf.reshape(tf.transpose(tf.matMul(tf.softmax(s, -1), proj(v[`Wv${i}`])), [0, 2, 1, 3]), [B * T, D]);
    const x1 = tf.add(x, tf.reshape(tf.matMul(o, v[`Wo${i}`] as TF.Tensor2D), [B, T, D])) as TF.Tensor3D;
    const h = tf.reshape(layerNorm(tf, x1, v[`ln2g${i}`], v[`ln2b${i}`]), [B * T, D]) as TF.Tensor2D;
    const mm = tf.add(tf.matMul(tf.relu(tf.add(tf.matMul(h, v[`W1${i}`] as TF.Tensor2D), v[`b1${i}`])), v[`W2${i}`] as TF.Tensor2D), v[`b2${i}`]);
    return tf.add(x1, tf.reshape(mm, [B, T, D])) as TF.Tensor3D;
  }

  private async bind(data: Dataset | undefined, who: string) {
    const d = this.requireCap(data, who);
    if (this.shape) {
      if (this.shape[0] !== d.height || this.shape[1] !== d.width) throw new EngineError('DIM_MISMATCH', '그림 크기가 바뀌었어요. 처음부터 다시 실행하세요.');
      return d;
    }
    if (d.width % 64 && d.width !== 64) throw new EngineError('BAD_INPUT', '그림은 64×64 여야 해요.');
    this.shape = [d.height, d.width];
    this.classNames = d.classNames.slice();
    const D = this.D;
    const tf = this.tf!;
    this.param('K1', [3, 3, 1, 8], Math.sqrt(2 / 9));
    this.param('k1', [8], 0);
    this.param('K2', [3, 3, 8, 16], Math.sqrt(2 / 72));
    this.param('k2', [16], 0);
    this.param('K3', [3, 3, 16, 32], Math.sqrt(2 / 144));
    this.param('k3', [32], 0);
    this.param('Hp', [32, 3], Math.sqrt(1 / 32));
    this.param('hp', [3], 0);
    this.encoderVars = ['K1', 'k1', 'K2', 'k2', 'K3', 'k3'].map((k) => this.vars[k]);
    // 1단계: 그림 인코더가 "어떤 도형이 있나" 만 배우기 (3에폭, 개수는 배우지 않음) → 얼림
    const pre = this.tf!.train.adam(0.005);
    for (let ep = 0; ep < 3; ep++) {
      const ix = this.rng.shuffle(d.rows.map((_, i) => i));
      for (let s = 0; s < ix.length; s += 32) {
        const rows = ix.slice(s, s + 32).map((i) => d.rows[i]);
        const x = this.images(rows);
        const y = tf.tensor2d(rows.map((r) => [0, 1, 2].map((c) => ((r.boxes ?? []).some((b) => b.cls === c) ? 1 : 0))));
        await this.trainOn(
          () => {
            const g = tf.mean(this.encode(x), [1, 2]) as TF.Tensor2D;
            return tf.losses.sigmoidCrossEntropy(y, tf.add(tf.matMul(g, this.vars.Hp as TF.Tensor2D), this.vars.hp)) as TF.Scalar;
          },
          [...this.encoderVars, this.vars.Hp, this.vars.hp],
          pre,
        );
        tf.dispose([x, y]);
      }
      await new Promise((r) => setTimeout(r, 0));
    }
    pre.dispose();
    // 2단계 변수: 연결 층 + 언어 모델
    if (this.config.bridge === false) this.param('Rfix', [32, D], Math.sqrt(1 / 32));
    else {
      this.param('P1', [32, 64], Math.sqrt(2 / 32));
      this.param('p1', [64], 0);
      this.param('P2', [64, D], Math.sqrt(1 / 64));
    }
    this.param('vpos', [this.nTok, D], 0.1);
    this.param('E', [this.V + 1, D], 0.3); // 마지막 = 시작 표시
    this.param('tpos', [this.maxLen + 1, D], 0.1);
    for (let i = 0; i < 2; i++) makeBlockParams(this, i, D);
    this.param('lnog', [D], 'ones');
    this.param('lnob', [D], 0);
    this.param('Wout', [D, this.V], Math.sqrt(1 / D));
    this.param('bout', [this.V], 0);
    return d;
  }

  private trainableVars() {
    const frozen = new Set(['K1', 'k1', 'K2', 'k2', 'K3', 'k3', 'Hp', 'hp', 'Rfix']);
    return Object.entries(this.vars)
      .filter(([k]) => !frozen.has(k))
      .map(([, v]) => v);
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    await this.ensureTf();
    const d = await this.bind(data, '캡션 모델');
    const tf = this.tf!;
    const t0 = performance.now();
    const order = this.rng.shuffle(d.rows.map((_, i) => i));
    const bs = this.config.batchSize ?? 32;
    const Tl = this.maxLen;
    let sum = 0;
    let n = 0;
    for (let s = 0; s < order.length; s += bs) {
      const rows = order.slice(s, s + bs).map((i) => d.rows[i]);
      const B = rows.length;
      const inp = new Int32Array(B * Tl);
      const tgt = new Int32Array(B * Tl);
      const w = new Float32Array(B * Tl);
      rows.forEach((r, b) => {
        const t = [...tokenize(r.caption), 0].slice(0, Tl);
        inp[b * Tl] = this.V; // 시작
        t.forEach((id, j) => {
          if (j + 1 < Tl) inp[b * Tl + j + 1] = id;
          tgt[b * Tl + j] = id;
          w[b * Tl + j] = 1;
        });
      });
      const x = this.images(rows);
      const ids = tf.tensor2d(inp, [B, Tl], 'int32');
      const y = tf.oneHot(tf.tensor1d(tgt, 'int32'), this.V);
      const wt = tf.tensor1d(w);
      const loss = await this.trainOn(() => {
        const lg = tf.reshape(this.decode(this.visualTokens(x), ids), [B * Tl, this.V]);
        const ce = tf.neg(tf.sum(tf.mul(y, tf.logSoftmax(lg)), 1));
        return tf.div(tf.sum(tf.mul(ce, wt)), tf.sum(wt)) as TF.Scalar;
      }, this.trainableVars());
      tf.dispose([x, ids, y, wt]);
      sum += loss * B;
      n += B;
      await new Promise((r) => setTimeout(r, 0));
    }
    this.epoch++;
    const info: StepInfo = { epoch: this.epoch, loss: sum / Math.max(1, n), ...this.timeInfo(t0) };
    if (opts.validation) info.valAccuracy = (await this.evaluate(opts.validation)).captionAccuracy;
    return info;
  }

  private ready() {
    if (!this.shape) throw new EngineError('NOT_TRAINED', '캡션 모델을 먼저 학습시키세요.');
  }

  /** 그림마다 설명 만들기 (가장 그럴듯한 낱말을 차례로, '<끝>' 에서 멈춤) */
  async caption(images: { x: ArrayLike<number> }[]): Promise<string[]> {
    this.ready();
    const tf = this.tf!;
    const out: string[] = [];
    for (let s = 0; s < images.length; s += 64) {
      const part = images.slice(s, s + 64);
      const B = part.length;
      const x = this.images(part);
      const vis = tf.tidy(() => this.visualTokens(x));
      const seqs: number[][] = part.map(() => []);
      const done = new Array(B).fill(false);
      // 길이를 늘 maxLen 으로 채워 모양을 하나로 (WebGL 이 걸음마다 셰이더를 새로 만들지 않게). 앞만 보는 마스크라 결과는 같다
      const L = this.maxLen;
      for (let t = 0; t < this.maxLen && done.some((v) => !v); t++) {
        const inp = new Int32Array(B * L);
        seqs.forEach((q, b) => {
          inp[b * L] = this.V;
          q.forEach((id, j) => (inp[b * L + j + 1] = id));
        });
        const ids = tf.tensor2d(inp, [B, L], 'int32');
        const nxt = tf.tidy(() => tf.argMax(tf.squeeze(tf.slice(this.decode(vis, ids), [0, t, 0], [B, 1, this.V]), [1]), -1));
        const a = (await nxt.array()) as number[];
        tf.dispose([ids, nxt]);
        a.forEach((id, b) => {
          if (done[b]) return;
          if (id === 0) done[b] = true;
          else seqs[b].push(id);
        });
      }
      tf.dispose([x, vis]);
      out.push(...seqs.map(detok));
    }
    return out;
  }

  async predict(x: unknown): Promise<Prediction> {
    const [c] = await this.caption([{ x: ((x as { x?: ArrayLike<number> }).x ?? x) as ArrayLike<number> }]);
    return { value: 0, label: c };
  }

  /** captionAccuracy = 종류와 개수를 모두 맞힌 설명 비율. kindAccuracy = 종류만 맞힌 비율 */
  async evaluate(data: Dataset, { examples = 5 }: { examples?: number } = {}): Promise<EvalResult & { captionAccuracy: number; kindAccuracy: number; examples: { truth: string; caption: string }[] }> {
    this.ready();
    const d = this.requireCap(data, '평가');
    const caps = await this.caption(d.rows);
    const kinds = (c: string) =>
      c
        .split(', ')
        .map((p) => p.split(' ')[0])
        .sort()
        .join();
    let ok = 0;
    let kk = 0;
    caps.forEach((c, i) => {
      if (c === d.rows[i].caption) ok++;
      if (kinds(c) === kinds(d.rows[i].caption)) kk++;
    });
    return {
      count: d.rows.length,
      captionAccuracy: ok / d.rows.length,
      kindAccuracy: kk / d.rows.length,
      accuracy: ok / d.rows.length,
      examples: caps.slice(0, examples).map((c, i) => ({ truth: d.rows[i].caption, caption: c })),
    };
  }

  async inspect(_req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'captioner', epoch: this.epoch, classNames: this.classNames.slice() } as Inspection;
    if (!this.shape) return out;
    out.totalParams = this.totalParams();
    return out;
  }
}
