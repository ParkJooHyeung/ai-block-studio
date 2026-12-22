import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { END, decode, type SequenceDataset } from '../data/sequence';
import type { Dataset, EvalResult, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo } from '../types';
import { TfModel, layerNorm, makeBlockParams, transformerBlock } from './tfbase';
import { TRANSFORMER_DEFAULTS, structural, validateTransformer } from './transformer';

/**
 * N19 소형 GPT (T13): 앞 토큰들만 보고(인과 마스크) 다음 토큰을 맞히는 트랜스포머.
 * 토큰 = 데이터 사전의 한 칸 (글자 또는 BPE 조각). 위치 정보는 배우는 위치 임베딩.
 */
export class TransformerModel extends TfModel {
  readonly type = 'transformer' as const;
  readonly task = 'sequence' as const;
  protected vocab?: string[];

  protected defaultLr() {
    return TRANSFORMER_DEFAULTS.learningRate;
  }

  protected validate(c: ModelConfig) {
    validateTransformer(c);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return structural(a, b);
  }

  protected resetState() {
    this.vocab = undefined;
  }

  protected get cfg() {
    const c = this.config;
    return {
      L: c.depth ?? TRANSFORMER_DEFAULTS.depth,
      H: c.heads ?? TRANSFORMER_DEFAULTS.heads,
      D: c.dim ?? TRANSFORMER_DEFAULTS.dim,
      C: c.context ?? TRANSFORMER_DEFAULTS.context,
      pos: c.positional ?? true,
    };
  }

  protected requireSeq(data: Dataset | undefined, who: string): SequenceDataset {
    if (!data || data.kind !== 'sequence' || data.task !== 'next')
      throw new EngineError('BAD_INPUT', `${who}: 트랜스포머(GPT)에는 문장 데이터(다음 토큰 맞히기)를 넣어 주세요.`);
    return data;
  }

  protected async bind(data: Dataset | undefined, who: string) {
    const d = this.requireSeq(data, who);
    await this.ensureTf();
    if (this.vocab) {
      if (d.vocab.join('\u0001') !== this.vocab.join('\u0001'))
        throw new EngineError('DIM_MISMATCH', '학습할 때와 다른 글자 사전의 데이터예요. 같은 데이터에서 나눈 묶음을 쓰거나 처음부터 다시 실행하세요.');
      return d;
    }
    this.vocab = d.vocab.slice();
    this.build(this.vocab.length);
    return d;
  }

  protected build(V: number) {
    const { L, D, C } = this.cfg;
    this.param('tok', [V, D], 0.1);
    this.param('pos', [C, D], 0.1);
    for (let i = 0; i < L; i++) makeBlockParams(this, i, D);
    this.param('lnfg', [D], 'ones');
    this.param('lnfb', [D], 0);
    this.param('Wout', [D, V], Math.sqrt(1 / D));
    this.param('bout', [V], 0);
  }

  /** ids [B, T] → logits [B, T, V], 층별 어텐션 [B, H, T, T] */
  protected forward(ids: TF.Tensor2D) {
    const tf = this.tf!;
    const v = this.vars;
    const { L, H, D, pos } = this.cfg;
    const [B, T] = ids.shape;
    let h = tf.gather(v.tok, ids) as TF.Tensor3D;
    if (pos) h = tf.add(h, tf.slice(v.pos, [0, 0], [T, D])) as TF.Tensor3D;
    const atts: TF.Tensor4D[] = [];
    for (let i = 0; i < L; i++) {
      const r = transformerBlock(tf, h, v, i, H, true);
      h = r.x;
      atts.push(r.att);
    }
    const V = v.bout.shape[0];
    const z = tf.reshape(layerNorm(tf, h, v.lnfg, v.lnfb), [B * T, D]) as TF.Tensor2D;
    const logits = tf.reshape(tf.add(tf.matMul(z, v.Wout as TF.Tensor2D), v.bout), [B, T, V]) as TF.Tensor3D;
    return { logits, atts };
  }

  /** 순서 → 문맥 길이 C 이하의 학습 조각 (입력 C 개 + 정답 C 개) */
  protected windows(d: SequenceDataset) {
    const { C } = this.cfg;
    const out: number[][] = [];
    for (const s of d.sequences) {
      if (s.length < 2) continue;
      if (s.length <= C + 1) out.push(s);
      else for (let a = 0; a < s.length - 1; a += C) out.push(s.slice(a, a + C + 1));
    }
    return out.filter((w) => w.length >= 2);
  }

  /** 길이가 다른 조각을 뒤를 0 으로 채워 묶는다. w = 1 인 자리만 손실에 넣는다 */
  protected batchTensors(ws: number[][]) {
    const tf = this.tf!;
    const T = Math.max(...ws.map((w) => w.length - 1));
    const B = ws.length;
    const x = new Int32Array(B * T);
    const y = new Int32Array(B * T);
    const m = new Float32Array(B * T);
    ws.forEach((w, b) => {
      for (let t = 0; t < w.length - 1; t++) {
        x[b * T + t] = w[t];
        y[b * T + t] = w[t + 1];
        m[b * T + t] = 1;
      }
    });
    return { x: tf.tensor2d(x, [B, T], 'int32'), y: tf.tensor1d(y, 'int32'), m: tf.tensor1d(m), B, T };
  }

  protected lossOf(logits: TF.Tensor3D, y: TF.Tensor1D, m: TF.Tensor1D) {
    const tf = this.tf!;
    const V = logits.shape[2];
    const lp = tf.logSoftmax(tf.reshape(logits, [-1, V]));
    const nll = tf.neg(tf.sum(tf.mul(lp, tf.oneHot(y, V)), 1));
    return tf.div(tf.sum(tf.mul(nll, m)), tf.maximum(tf.sum(m), 1)) as TF.Scalar;
  }

  /** 학습 손실 (하위 클래스가 보조 손실을 더할 수 있게 분리) */
  protected trainLoss(x: TF.Tensor2D, y: TF.Tensor1D, m: TF.Tensor1D) {
    return this.lossOf(this.forward(x).logits, y, m);
  }

  /** 학습할 변수 (LoRA 는 일부만) */
  protected trainableVars(): TF.Variable[] | undefined {
    return undefined;
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const d = await this.bind(data, '트랜스포머');
    const tf = this.tf!;
    const t0 = performance.now();
    const ws = this.windows(d);
    if (!ws.length) throw new EngineError('NO_DATA', '두 토큰 이상인 문장이 없어요.');
    const order = this.rng.shuffle(ws.map((_, i) => i));
    const bs = this.config.batchSize ?? TRANSFORMER_DEFAULTS.batchSize;
    for (let s = 0; s < order.length; s += bs) {
      const { x, y, m } = this.batchTensors(order.slice(s, s + bs).map((i) => ws[i]));
      await this.trainOn(() => this.trainLoss(x, y, m), this.trainableVars());
      tf.dispose([x, y, m]);
      await new Promise((r) => setTimeout(r, 0));
    }
    this.epoch++;
    const mm = await this.measure(d);
    const info: StepInfo = { epoch: this.epoch, loss: mm.loss, accuracy: mm.accuracy, ...this.timeInfo(t0) };
    if (!Number.isFinite(mm.loss)) info.diverged = true;
    if (opts.validation) {
      const vm = await this.measure(this.requireSeq(opts.validation, '검증'));
      info.valLoss = vm.loss;
      info.valAccuracy = vm.accuracy;
    }
    return info;
  }

  /** 모든 자리의 평균 손실과 다음 토큰 정확도 */
  protected async measure(d: SequenceDataset) {
    const tf = this.tf!;
    const ws = this.windows(d);
    let loss = 0;
    let correct = 0;
    let count = 0;
    for (let s = 0; s < ws.length; s += 128) {
      const { x, y, m } = this.batchTensors(ws.slice(s, s + 128));
      const r = tf.tidy(() => {
        const lg = this.forward(x).logits;
        const V = lg.shape[2];
        const flat = tf.reshape(lg, [-1, V]);
        const nll = tf.neg(tf.sum(tf.mul(tf.logSoftmax(flat), tf.oneHot(y, V)), 1));
        const hit = tf.cast(tf.equal(tf.argMax(flat, 1), y), 'float32');
        return tf.stack([tf.sum(tf.mul(nll, m)), tf.sum(tf.mul(hit, m)), tf.sum(m)]);
      });
      const [l, c, n] = await r.data();
      loss += l;
      correct += c;
      count += n;
      tf.dispose([x, y, m, r]);
    }
    return { loss: loss / Math.max(count, 1), accuracy: correct / Math.max(count, 1), count };
  }

  protected trained() {
    if (!this.vocab) throw new EngineError('NOT_TRAINED', '트랜스포머를 먼저 학습시키세요.');
    return this.vocab;
  }

  /** 글자열 → 토큰 번호. BPE 사전도 되도록 가장 긴 조각부터 맞춘다 */
  toIds(text: string): number[] {
    const vocab = this.trained();
    const idx = new Map(vocab.map((t, i) => [t, i]));
    const maxLen = Math.max(...vocab.map((t) => Array.from(t).length));
    const chars = Array.from(text);
    const out: number[] = [];
    for (let i = 0; i < chars.length; ) {
      let hit = -1;
      let len = 0;
      for (let k = Math.min(maxLen, chars.length - i); k >= 1; k--) {
        const j = idx.get(chars.slice(i, i + k).join(''));
        if (j !== undefined) {
          hit = j;
          len = k;
          break;
        }
      }
      if (hit < 0) throw new EngineError('BAD_INPUT', `'${chars[i]}' 글자는 배운 적 없는 글자예요.`);
      out.push(hit);
      i += len;
    }
    return out;
  }

  /** 마지막 자리의 다음 토큰 확률 */
  protected async nextProbs(seq: number[]): Promise<number[]> {
    const tf = this.tf!;
    const { C } = this.cfg;
    const ctx = seq.slice(-C);
    const x = tf.tensor2d([ctx], [1, ctx.length], 'int32');
    const p = tf.tidy(() => {
      const lg = this.forward(x).logits;
      return tf.softmax(tf.reshape(tf.slice(lg, [0, ctx.length - 1, 0], [1, 1, -1]), [-1]));
    });
    const out = Array.from(await p.data());
    tf.dispose([x, p]);
    return out;
  }

  protected startIds(prompt: string) {
    const vocab = this.trained();
    if (prompt) return this.toIds(prompt);
    const e = vocab.indexOf(END);
    return [e >= 0 ? e : 0];
  }

  async generate(prompt: string, n: number, opts: { temperature?: number; seed?: number; stopAtEnd?: boolean } = {}): Promise<string> {
    const vocab = this.trained();
    const seq = this.startIds(prompt);
    const rng = new Rng(opts.seed ?? 7);
    const temp = opts.temperature ?? 0.8;
    const out: number[] = [];
    for (let k = 0; k < Math.min(500, Math.max(0, Math.round(n))); k++) {
      const pr = await this.nextProbs(seq);
      let pick = 0;
      if (temp <= 0) for (let q = 1; q < pr.length; q++) pick = pr[q] > pr[pick] ? q : pick;
      else {
        const w = pr.map((p) => Math.pow(Math.max(p, 1e-12), 1 / temp));
        let r = rng.next() * w.reduce((a, b) => a + b, 0);
        while (pick < w.length - 1 && (r -= w[pick]) > 0) pick++;
      }
      if ((opts.stopAtEnd ?? true) && vocab[pick] === END) break;
      out.push(pick);
      seq.push(pick);
    }
    return decode({ vocab }, out);
  }

  /** 다음 토큰 하나: value = 가장 확률 높은 토큰 번호, label = 그 토큰 */
  async predict(x: unknown): Promise<Prediction> {
    const vocab = this.trained();
    if (typeof x !== 'string') throw new EngineError('BAD_INPUT', '트랜스포머에는 문장(글자열)을 넣어 주세요.');
    const p = await this.nextProbs(this.startIds(x));
    const b = p.indexOf(Math.max(...p));
    return { value: b, probs: p, label: vocab[b] };
  }

  async evaluate(data: Dataset): Promise<EvalResult & { loss: number }> {
    this.trained();
    const d = this.requireSeq(data, '평가');
    const m = await this.measure(d);
    return { count: m.count, accuracy: m.accuracy, loss: m.loss };
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: this.type, epoch: this.epoch };
    const { L, H, D, C } = this.cfg;
    out.architecture = [L, H, D, C];
    if (!this.vocab) return out;
    out.totalParams = this.totalParams();
    if (req.statesFor !== undefined) {
      const tf = this.tf!;
      const vocab = this.vocab;
      const ids = (typeof req.statesFor === 'string' ? this.toIds(req.statesFor) : req.statesFor.slice()).slice(-C);
      if (!ids.length) throw new EngineError('BAD_INPUT', '어텐션을 볼 문장이 비어 있어요.');
      out.tokens = ids.map((i) => vocab[i] ?? '?');
      const x = tf.tensor2d([ids], [1, ids.length], 'int32');
      const r = tf.tidy(() => {
        const f = this.forward(x);
        const T = ids.length;
        const last = tf.softmax(tf.reshape(tf.slice(f.logits, [0, T - 1, 0], [1, 1, -1]), [-1]));
        return { atts: f.atts.map((a) => tf.squeeze(a, [0])), last };
      });
      out.attention = (await Promise.all(r.atts.map((a) => a.array()))) as number[][][][];
      out.nextProbs = Array.from(await r.last.data());
      tf.dispose([x, ...r.atts, r.last]);
    }
    return out;
  }
}
