import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { parseArithAnswer } from '../data/arith';
import { END, decode, type SequenceDataset } from '../data/sequence';
import type { Dataset, EvalResult, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo } from '../types';
import { TfModel, layerNorm, makeBlockParams, selfAttention, transformerBlock } from './tfbase';
import { TRANSFORMER_DEFAULTS, structural, validateTransformer } from './transformer';

/** 저장한 트랜스포머 (미리 학습된 ko_gpt 등) */
export interface TransformerWeights {
  format: 'ml-engine-transformer';
  version: 1;
  name?: string;
  config: ModelConfig;
  vocab: string[];
  epoch: number;
  /** 이름 → [모양, base64 float32] */
  tensors: Record<string, [number[], string]>;
}

/** 선호 쌍 (T25). chosen 이 없으면 학습에 쓰지 않는다 */
export interface PreferencePair {
  prompt: string;
  a: string;
  b: string;
  /** 'a' | 'b' = 고른 쪽, null = 아직 안 고름 (또는 auto 평가자가 고를 수 없음) */
  chosen: 'a' | 'b' | null;
}

const toB64 = (f: Float32Array) => {
  const u = new Uint8Array(f.buffer, f.byteOffset, f.byteLength);
  let s = '';
  for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode(...u.subarray(i, i + 0x8000));
  return btoa(s);
};
const fromB64 = (b: string) => {
  const s = atob(b);
  const u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Float32Array(u.buffer);
};

/** "요." 로 끝나는가 (말투 비율 · auto 평가자 기준) */
export const isPolite = (s: string) => /요\.\s*$/.test(s.trim());

/**
 * N19 소형 GPT (T13) + v0.6 확장 (T14 BERT·GPT, T24 LoRA, T25 DPO, T26 MoE, T27 덧셈·강화학습).
 * - objective 'next' (기본): 앞 토큰만 보고(인과 마스크) 다음 토큰 맞히기
 * - objective 'mask': 토큰 15% 를 [빈칸]으로 바꾸고 앞뒤를 모두 보며 맞히기 (BERT)
 * - 분류 데이터(task 'classify')로 step 하면 평균 풀링 위에 분류 머리를 붙여 학습 (미세조정). freeze() 뒤면 머리만
 * - experts > 0: 층마다 MLP 대신 전문가 experts 개 + 라우터 (토큰마다 topK 명)
 * - addLoRA(rank): 어텐션 Wq·Wv 에 A·B (B 는 0 에서 시작) 를 붙이고 원래 가중치는 얼린다
 */
export class TransformerModel extends TfModel {
  readonly type = 'transformer' as const;
  readonly task = 'sequence' as const;
  protected vocab?: string[];
  private frozen = new Set<string>();
  private loraRank = 0;
  private ref?: Record<string, TF.Tensor>;
  private K = 0;
  private classNames: string[] = [];
  private lastAux = 0;
  private freezeOnBuild = false;

  protected defaultLr() {
    // LoRA 는 작은 행렬만 배우므로 학습률을 크게 (LoRA 논문·실무 관행). 몸통을 얼리고 분류 머리만 배울 때도 0.01
    if (this.loraRank) return 0.02;
    if (this.K && this.frozen.size) return 0.01;
    return TRANSFORMER_DEFAULTS.learningRate;
  }

  protected validate(c: ModelConfig) {
    validateTransformer(c);
    if (c.objective !== undefined && c.objective !== 'next' && c.objective !== 'mask') throw new EngineError('BAD_CONFIG', "학습 방식은 'next' 또는 'mask' 예요.");
    if (c.experts !== undefined && c.experts !== 0 && !(Number.isInteger(c.experts) && c.experts >= 2 && c.experts <= 16)) throw new EngineError('BAD_CONFIG', '전문가 수는 2~16 사이여야 해요.');
    if (c.topK !== undefined && !(Number.isInteger(c.topK) && c.topK >= 1 && c.topK <= (c.experts || 1))) throw new EngineError('BAD_CONFIG', '고르는 전문가 수는 1~전문가 수 사이여야 해요.');
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return structural(a, b);
  }

  protected resetState() {
    this.vocab = undefined;
    this.frozen = new Set();
    this.freezeOnBuild = false;
    this.loraRank = 0;
    if (this.ref) Object.values(this.ref).forEach((t) => t.dispose());
    this.ref = undefined;
    this.K = 0;
    this.classNames = [];
  }

  protected get cfg() {
    const c = this.config;
    return {
      L: c.depth ?? TRANSFORMER_DEFAULTS.depth,
      H: c.heads ?? TRANSFORMER_DEFAULTS.heads,
      D: c.dim ?? TRANSFORMER_DEFAULTS.dim,
      C: c.context ?? TRANSFORMER_DEFAULTS.context,
      pos: c.positional ?? true,
      mask: c.objective === 'mask',
      E: c.experts ?? 0,
      k: c.topK ?? 1,
    };
  }

  protected requireSeq(data: Dataset | undefined, who: string): SequenceDataset {
    if (!data || data.kind !== 'sequence') throw new EngineError('BAD_INPUT', `${who}: 트랜스포머에는 문장 데이터를 넣어 주세요.`);
    if (!data.sequences.length) throw new EngineError('NO_DATA', `${who}: 문장이 하나도 없어요.`);
    return data;
  }

  protected async bind(data: Dataset | undefined, who: string) {
    const d = this.requireSeq(data, who);
    await this.ensureTf();
    if (!this.vocab) {
      this.vocab = d.vocab.slice();
      this.build(this.vocab.length);
      if (this.freezeOnBuild) Object.keys(this.vars).forEach((n) => this.frozen.add(n));
    } else if (d.vocab.join('\u0001') !== this.vocab.join('\u0001'))
      throw new EngineError('DIM_MISMATCH', '학습할 때와 다른 글자 사전의 데이터예요. 같은 데이터에서 나눈 묶음을 쓰거나 처음부터 다시 실행하세요.');
    if (d.task === 'classify') {
      const K = Math.max(d.classNames?.length ?? 0, 1 + Math.max(...(d.labels ?? [0])));
      if (!this.K) {
        this.K = K;
        this.classNames = d.classNames?.slice() ?? Array.from({ length: K }, (_, i) => String(i));
        this.param('Wc', [this.cfg.D, K], Math.sqrt(1 / this.cfg.D));
        this.param('bc', [K], 0);
      } else if (K > this.K) throw new EngineError('DIM_MISMATCH', '분류할 클래스 수가 바뀌었어요. 처음부터 다시 실행하세요.');
    }
    return d;
  }

  protected build(V: number) {
    const { L, D, C, mask, E } = this.cfg;
    this.param('tok', [mask ? V + 1 : V, D], 0.1);
    this.param('pos', [C, D], 0.1);
    for (let i = 0; i < L; i++) {
      makeBlockParams(this, i, D);
      if (E) {
        // 전문가마다 MLP 하나씩 (보통 층의 W1·W2 는 지운다)
        for (const n of [`W1${i}`, `b1${i}`, `W2${i}`, `b2${i}`]) {
          this.vars[n].dispose();
          delete this.vars[n];
        }
        this.param(`Wr${i}`, [D, E], Math.sqrt(1 / D));
        for (let e = 0; e < E; e++) {
          this.param(`W1${i}e${e}`, [D, 4 * D], Math.sqrt(1 / D));
          this.param(`b1${i}e${e}`, [4 * D], 0);
          this.param(`W2${i}e${e}`, [4 * D, D], Math.sqrt(1 / (4 * D)));
          this.param(`b2${i}e${e}`, [D], 0);
        }
      }
    }
    this.param('lnfg', [D], 'ones');
    this.param('lnfb', [D], 0);
    this.param('Wout', [D, V], Math.sqrt(1 / D));
    this.param('bout', [V], 0);
  }

  /** LoRA 를 붙인 실제 가중치 (Wq + A·B) */
  private effective(v: Record<string, TF.Tensor>) {
    if (!this.loraRank || !v.Aq0) return v;
    const tf = this.tf!;
    const out = { ...v };
    for (let i = 0; i < this.cfg.L; i++)
      for (const w of ['q', 'v']) out[`W${w}${i}`] = tf.add(v[`W${w}${i}`], tf.matMul(v[`A${w}${i}`] as TF.Tensor2D, v[`B${w}${i}`] as TF.Tensor2D));
    return out;
  }

  /** MoE 층: x [B,T,D] → 출력, 라우터 확률 [B*T, E], 고른 전문가 [B*T, k], 부하 균형 벌점 */
  private moeBlock(x: TF.Tensor3D, v: Record<string, TF.Tensor>, i: number, causal: boolean) {
    const tf = this.tf!;
    const { H, E, k } = this.cfg;
    const [B, T, D] = x.shape;
    const a = selfAttention(tf, layerNorm(tf, x, v[`ln1g${i}`], v[`ln1b${i}`]) as TF.Tensor3D, { Wq: v[`Wq${i}`], Wk: v[`Wk${i}`], Wv: v[`Wv${i}`], Wo: v[`Wo${i}`] }, H, causal);
    const x1 = tf.add(x, a.out) as TF.Tensor3D;
    const h = tf.reshape(layerNorm(tf, x1, v[`ln2g${i}`], v[`ln2b${i}`]), [B * T, D]) as TF.Tensor2D;
    const probs = tf.softmax(tf.matMul(h, v[`Wr${i}`] as TF.Tensor2D)) as TF.Tensor2D;
    // 고르기는 미분하지 않는다 (확률 값을 읽어 JS 에서 상위 k 개). 고른 전문가의 확률만 기울기를 받는다
    const pv = probs.dataSync();
    const N = B * T;
    const pickArr = new Int32Array(N * k);
    const selArr = new Float32Array(N * E);
    for (let n = 0; n < N; n++) {
      const row = Array.from(pv.subarray(n * E, (n + 1) * E));
      const order = row.map((p, e) => [p, e] as const).sort((p, q) => q[0] - p[0] || p[1] - q[1]);
      for (let j = 0; j < k; j++) {
        pickArr[n * k + j] = order[j][1];
        selArr[n * E + order[j][1]] = 1;
      }
    }
    const top = { indices: tf.tensor2d(pickArr, [N, k], 'int32') };
    const sel = tf.tensor2d(selArr, [N, E]); // [N, E] 0/1
    const g = tf.mul(probs, sel);
    const gates = tf.div(g, tf.add(tf.sum(g, 1, true), 1e-9)) as TF.Tensor2D;
    let y: TF.Tensor = tf.zerosLike(h);
    for (let e = 0; e < E; e++) {
      const o = tf.add(tf.matMul(tf.relu(tf.add(tf.matMul(h, v[`W1${i}e${e}`] as TF.Tensor2D), v[`b1${i}e${e}`])), v[`W2${i}e${e}`] as TF.Tensor2D), v[`b2${i}e${e}`]);
      y = tf.add(y, tf.mul(o, tf.slice(gates, [0, e], [-1, 1])));
    }
    // 부하 균형 (Switch Transformer): E × Σ (첫째로 고른 비율 × 평균 확률). 고르게 나누면 1
    const first = new Float32Array(E);
    for (let n = 0; n < N; n++) first[pickArr[n * k]] += 1 / N;
    const frac = tf.tensor1d(first);
    const aux = tf.mul(E, tf.sum(tf.mul(frac, tf.mean(probs, 0)))) as TF.Scalar;
    return { x: tf.add(x1, tf.reshape(y, [B, T, D])) as TF.Tensor3D, att: a.att, probs, picks: top.indices, aux };
  }

  /** ids [B, T] → logits [B, T, V], 마지막 은닉 [B, T, D], 층별 어텐션, MoE 정보 */
  protected forward(ids: TF.Tensor2D, opts: { vars?: Record<string, TF.Tensor>; causal?: boolean } = {}) {
    const tf = this.tf!;
    const v = this.effective(opts.vars ?? this.vars);
    const { L, H, D, pos, mask, E } = this.cfg;
    const causal = opts.causal ?? !mask;
    const [B, T] = ids.shape;
    let h = tf.gather(v.tok, ids) as TF.Tensor3D;
    if (pos) h = tf.add(h, tf.slice(v.pos, [0, 0], [T, D])) as TF.Tensor3D;
    const atts: TF.Tensor4D[] = [];
    const router: { probs: TF.Tensor2D; picks: TF.Tensor }[] = [];
    let aux: TF.Scalar = tf.scalar(0);
    for (let i = 0; i < L; i++) {
      if (E) {
        const r = this.moeBlock(h, v, i, causal);
        h = r.x;
        atts.push(r.att);
        router.push({ probs: r.probs, picks: r.picks });
        aux = tf.add(aux, tf.div(r.aux, L)) as TF.Scalar;
      } else {
        const r = transformerBlock(tf, h, v, i, H, causal);
        h = r.x;
        atts.push(r.att);
      }
    }
    const V = v.bout.shape[0];
    const hidden = layerNorm(tf, h, v.lnfg, v.lnfb) as TF.Tensor3D;
    const logits = tf.reshape(tf.add(tf.matMul(tf.reshape(hidden, [B * T, D]) as TF.Tensor2D, v.Wout as TF.Tensor2D), v.bout), [B, T, V]) as TF.Tensor3D;
    return { logits, hidden, atts, router, aux };
  }

  /** 순서 → 문맥 길이 C 이하의 학습 조각. 다음 토큰은 C+1, 빈칸·분류는 C */
  protected windows(d: SequenceDataset) {
    const { C, mask } = this.cfg;
    const out: { w: number[]; from: number; i: number }[] = [];
    const len = d.task === 'classify' || mask ? C : C + 1;
    d.sequences.forEach((s, i) => {
      const from = d.lossFrom?.[i] ?? 0;
      if (d.task === 'classify') return void out.push({ w: s.slice(0, C), from: 0, i });
      if (s.length < 2) return;
      if (s.length <= len) out.push({ w: s, from, i });
      else for (let a = 0; a < s.length - 1; a += len - (mask ? 0 : 1)) out.push({ w: s.slice(a, a + len), from: Math.max(0, from - a), i });
    });
    return out.filter((o) => o.w.length >= (d.task === 'classify' ? 1 : 2));
  }

  /** 다음 토큰 묶음: 뒤를 0 으로 채우고 m = 1 인 자리만 손실에 넣는다 */
  protected nextBatch(ws0: { w: number[]; from: number }[]) {
    const tf = this.tf!;
    // 문맥 길이보다 긴 것은 앞에서부터 C+1 토큰만 (DPO·강화학습의 긴 답)
    const ws = ws0.map((o) => (o.w.length > this.cfg.C + 1 ? { ...o, w: o.w.slice(0, this.cfg.C + 1) } : o));
    const T = Math.max(...ws.map((o) => o.w.length - 1));
    const B = ws.length;
    const x = new Int32Array(B * T);
    const y = new Int32Array(B * T);
    const m = new Float32Array(B * T);
    ws.forEach(({ w, from }, b) => {
      for (let t = 0; t < w.length - 1; t++) {
        x[b * T + t] = w[t];
        y[b * T + t] = w[t + 1];
        m[b * T + t] = t + 1 >= from ? 1 : 0;
      }
    });
    return { x: tf.tensor2d(x, [B, T], 'int32'), y: tf.tensor1d(y, 'int32'), m: tf.tensor1d(m) };
  }

  /** 빈칸 묶음: 15% (적어도 하나) 를 빈칸 토큰으로 바꾸고 그 자리만 맞힌다 */
  protected maskBatch(ws: { w: number[] }[], rng: Rng) {
    const tf = this.tf!;
    const MASK = this.vocab!.length;
    const T = Math.max(...ws.map((o) => o.w.length));
    const B = ws.length;
    const x = new Int32Array(B * T);
    const y = new Int32Array(B * T);
    const m = new Float32Array(B * T);
    ws.forEach(({ w }, b) => {
      const pick = new Set<number>();
      for (let t = 0; t < w.length; t++) if (rng.next() < 0.15) pick.add(t);
      if (!pick.size) pick.add(Math.floor(rng.next() * w.length));
      for (let t = 0; t < w.length; t++) {
        x[b * T + t] = pick.has(t) ? MASK : w[t];
        y[b * T + t] = w[t];
        m[b * T + t] = pick.has(t) ? 1 : 0;
      }
    });
    return { x: tf.tensor2d(x, [B, T], 'int32'), y: tf.tensor1d(y, 'int32'), m: tf.tensor1d(m) };
  }

  /** 분류 묶음: 평균 풀링에 쓸 자리 표시 p [B, T] */
  protected classBatch(ws: { w: number[]; i: number }[], labels: number[]) {
    const tf = this.tf!;
    const T = Math.max(...ws.map((o) => o.w.length));
    const B = ws.length;
    const x = new Int32Array(B * T);
    const p = new Float32Array(B * T);
    ws.forEach(({ w }, b) => w.forEach((t, j) => ((x[b * T + j] = t), (p[b * T + j] = 1))));
    return { x: tf.tensor2d(x, [B, T], 'int32'), p: tf.tensor2d(p, [B, T]), y: tf.tensor1d(ws.map((o) => labels[o.i]), 'int32') };
  }

  protected tokenLoss(logits: TF.Tensor3D, y: TF.Tensor1D, m: TF.Tensor1D) {
    const tf = this.tf!;
    const V = logits.shape[2];
    const nll = tf.neg(tf.sum(tf.mul(tf.logSoftmax(tf.reshape(logits, [-1, V])), tf.oneHot(y, V)), 1));
    return tf.div(tf.sum(tf.mul(nll, m)), tf.maximum(tf.sum(m), 1)) as TF.Scalar;
  }

  protected classLogits(x: TF.Tensor2D, p: TF.Tensor2D) {
    const tf = this.tf!;
    const { hidden } = this.forward(x);
    const pooled = tf.div(tf.sum(tf.mul(hidden, tf.expandDims(p, 2)), 1), tf.expandDims(tf.sum(p, 1), 1)) as TF.Tensor2D;
    return tf.add(tf.matMul(pooled, this.vars.Wc as TF.Tensor2D), this.vars.bc) as TF.Tensor2D;
  }

  /** 지금 학습할 변수: 얼린 것 빼고. 분류 데이터가 아니면 분류 머리도 뺀다 */
  protected trainable(classify: boolean): TF.Variable[] {
    return Object.entries(this.vars)
      .filter(([n]) => !this.frozen.has(n) && (classify || (n !== 'Wc' && n !== 'bc')))
      .map(([, v]) => v);
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const d = await this.bind(data, '트랜스포머');
    const tf = this.tf!;
    const t0 = performance.now();
    const classify = d.task === 'classify';
    const ws = this.windows(d);
    if (!ws.length) throw new EngineError('NO_DATA', '두 토큰 이상인 문장이 없어요.');
    const order = this.rng.shuffle(ws.map((_, i) => i));
    // 분류 미세조정은 이름표가 적으므로(20개 등) 작은 묶음으로 자주 고친다
    const bs = this.config.batchSize ?? (classify ? 8 : TRANSFORMER_DEFAULTS.batchSize);
    const vars = this.trainable(classify);
    if (!vars.length) throw new EngineError('BAD_CONFIG', '모든 가중치가 얼어 있어요. LoRA 어댑터나 분류 머리를 붙이세요.');
    let auxSum = 0;
    let nb = 0;
    for (let s = 0; s < order.length; s += bs) {
      const part = order.slice(s, s + bs).map((i) => ws[i]);
      if (classify) {
        const { x, p, y } = this.classBatch(part, d.labels!);
        await this.trainOn(() => {
          const lg = this.classLogits(x, p);
          return tf.neg(tf.mean(tf.sum(tf.mul(tf.logSoftmax(lg), tf.oneHot(y, this.K)), 1))) as TF.Scalar;
        }, vars);
        tf.dispose([x, p, y]);
      } else {
        const { x, y, m } = this.cfg.mask ? this.maskBatch(part, this.rng) : this.nextBatch(part);
        let aux: TF.Scalar | undefined;
        await this.trainOn(() => {
          const f = this.forward(x);
          if (this.cfg.E) {
            aux = tf.keep(tf.clone(f.aux));
            return tf.add(this.tokenLoss(f.logits, y, m), tf.mul(0.01, f.aux)) as TF.Scalar;
          }
          return this.tokenLoss(f.logits, y, m);
        }, vars);
        if (aux) {
          auxSum += (await (aux as TF.Scalar).data())[0];
          (aux as TF.Scalar).dispose();
          nb++;
        }
        tf.dispose([x, y, m]);
      }
      await new Promise((r) => setTimeout(r, 0));
    }
    this.lastAux = nb ? auxSum / nb : 0;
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

  /** 평균 손실과 정확도 (다음 토큰·빈칸은 자리마다, 분류는 문장마다). 빈칸은 고정 seed 로 가린다 */
  protected async measure(d: SequenceDataset) {
    const tf = this.tf!;
    const ws = this.windows(d);
    const rng = new Rng(12345);
    let loss = 0;
    let correct = 0;
    let count = 0;
    const preds: number[] = [];
    for (let s = 0; s < ws.length; s += 128) {
      const part = ws.slice(s, s + 128);
      let r: TF.Tensor;
      if (d.task === 'classify') {
        const { x, p, y } = this.classBatch(part, d.labels!);
        const out = tf.tidy(() => {
          const lg = this.classLogits(x, p);
          const nll = tf.neg(tf.sum(tf.mul(tf.logSoftmax(lg), tf.oneHot(y, this.K)), 1));
          const am = tf.argMax(lg, 1);
          return [tf.stack([tf.sum(nll), tf.sum(tf.cast(tf.equal(am, y), 'float32')), tf.scalar(part.length)]), am];
        });
        r = out[0];
        preds.push(...Array.from(await out[1].data()));
        tf.dispose([x, p, y, out[1]]);
      } else {
        const { x, y, m } = this.cfg.mask ? this.maskBatch(part, rng) : this.nextBatch(part);
        r = tf.tidy(() => {
          const lg = this.forward(x).logits;
          const V = lg.shape[2];
          const flat = tf.reshape(lg, [-1, V]);
          const nll = tf.neg(tf.sum(tf.mul(tf.logSoftmax(flat), tf.oneHot(y, V)), 1));
          const hit = tf.cast(tf.equal(tf.argMax(flat, 1), y), 'float32');
          return tf.stack([tf.sum(tf.mul(nll, m)), tf.sum(tf.mul(hit, m)), tf.sum(m)]);
        });
        tf.dispose([x, y, m]);
      }
      const [l, c, n] = await r.data();
      loss += l;
      correct += c;
      count += n;
      r.dispose();
    }
    return { loss: loss / Math.max(count, 1), accuracy: correct / Math.max(count, 1), count, preds };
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

  /** 여러 순서의 마지막 자리 다음 토큰 확률 (길이가 같아야 함) [B][V] */
  /** 순서마다 다음 글자 확률. 길이가 달라도 한 번에 (오른쪽을 채우고, 순서마다 자기 마지막 자리의 확률을 쓴다. 앞만 보는 어텐션이라 채운 자리는 영향이 없다) */
  protected async nextProbsBatch(seqs: number[][]): Promise<number[][]> {
    const tf = this.tf!;
    const { C } = this.cfg;
    const ctx = seqs.map((s) => s.slice(-C));
    // 길이·묶음 수를 16 단위로 올려 모양 가짓수를 줄인다. WebGL 은 새 모양마다 셰이더를 다시 만들어서
    // 한 글자씩 길어지는 생성에서 이게 대부분의 시간이었다 (앞만 보는 어텐션이라 오른쪽 채움은 결과에 영향 없음)
    const T = Math.min(C, Math.ceil(Math.max(...ctx.map((c) => c.length)) / 16) * 16);
    const B = Math.ceil(ctx.length / 16) * 16;
    const buf = new Int32Array(B * T);
    ctx.forEach((c, b) => buf.set(c, b * T));
    const x = tf.tensor2d(buf, [B, T], 'int32');
    const last = tf.tensor1d(
      ctx.map((c, b) => b * T + c.length - 1),
      'int32',
    );
    const p = tf.tidy(() => {
      const lg = this.forward(x).logits;
      return tf.softmax(tf.gather(tf.reshape(lg, [B * T, -1]), last));
    });
    const out = (await p.array()) as number[][];
    tf.dispose([x, last, p]);
    return out;
  }

  protected async nextProbs(seq: number[]): Promise<number[]> {
    return (await this.nextProbsBatch([seq]))[0];
  }

  protected startIds(prompt: string) {
    const vocab = this.trained();
    if (prompt) return this.toIds(prompt);
    const e = vocab.indexOf(END);
    return [e >= 0 ? e : 0];
  }

  private noGen() {
    if (this.cfg.mask) throw new EngineError('BAD_CONFIG', '빈칸 맞히기(BERT식)로 배운 모델은 글을 이어 쓰지 못해요. 다음 글자 맞히기(GPT식)로 학습하세요.');
  }

  private pickFrom(pr: number[], temp: number, rng: Rng) {
    let pick = 0;
    if (temp <= 0) for (let q = 1; q < pr.length; q++) pick = pr[q] > pr[pick] ? q : pick;
    else {
      const w = pr.map((p) => Math.pow(Math.max(p, 1e-12), 1 / temp));
      let r = rng.next() * w.reduce((a, b) => a + b, 0);
      while (pick < w.length - 1 && (r -= w[pick]) > 0) pick++;
    }
    return pick;
  }

  /** 같은 길이의 시작 여러 개를 한꺼번에 이어 쓰기. 돌려주는 토큰에는 끝 표시(END)가 포함될 수 있다 */
  protected async sampleBatch(prompts: number[][], maxNew: number, temp: number, rng: Rng): Promise<number[][]> {
    const endId = this.vocab!.indexOf(END);
    const seqs = prompts.map((p) => p.slice());
    const outs: number[][] = prompts.map(() => []);
    const done = prompts.map(() => false);
    for (let k = 0; k < maxNew && done.some((x) => !x); k++) {
      const pr = await this.nextProbsBatch(seqs);
      pr.forEach((p, b) => {
        const pick = done[b] ? Math.max(endId, 0) : this.pickFrom(p, temp, rng);
        seqs[b].push(pick);
        if (!done[b]) {
          outs[b].push(pick);
          if (pick === endId) done[b] = true;
        }
      });
    }
    return outs;
  }

  async generate(prompt: string, n: number, opts: { temperature?: number; seed?: number; stopAtEnd?: boolean } = {}): Promise<string> {
    const vocab = this.trained();
    this.noGen();
    const seq = this.startIds(prompt);
    const rng = new Rng(opts.seed ?? 7);
    const temp = opts.temperature ?? 0.8;
    const out: number[] = [];
    for (let k = 0; k < Math.min(500, Math.max(0, Math.round(n))); k++) {
      const pick = this.pickFrom(await this.nextProbs(seq), temp, rng);
      if ((opts.stopAtEnd ?? true) && vocab[pick] === END) break;
      out.push(pick);
      seq.push(pick);
    }
    return decode({ vocab }, out);
  }

  /** 한 시작에서 여러 문장 (끝 표시까지, 최대 maxLen 토큰). 시작 글자를 포함해 돌려준다 */
  async generateMany(prompt: string, count: number, opts: { temperature?: number; seed?: number; maxLen?: number } = {}): Promise<string[]> {
    const vocab = this.trained();
    this.noGen();
    const start = this.startIds(prompt);
    const outs = await this.sampleBatch(Array.from({ length: count }, () => start), opts.maxLen ?? 40, opts.temperature ?? 0.8, new Rng(opts.seed ?? 7));
    return outs.map((o) => prompt + decode({ vocab }, o.filter((t) => vocab[t] !== END)));
  }

  /** T24 말투 비율 · T25 선호 비율: start 로 count 문장을 만들어 "요." 로 끝나는 비율 */
  async styleRate(opts: { start?: string; count?: number; temperature?: number; seed?: number } = {}) {
    const samples = await this.generateMany(opts.start ?? '저는', opts.count ?? 20, { temperature: opts.temperature ?? 0.7, seed: opts.seed ?? 11 });
    return { rate: samples.filter(isPolite).length / samples.length, samples };
  }

  /** 글자 사전 (같은 사전으로 새 문장 데이터를 만들 때: textToSequences(text, { vocab })) */
  getVocab(): string[] {
    return this.trained().slice();
  }

  /**
   * BERT식 빈칸 채우기: text 의 '_' 자리마다 가장 그럴듯한 글자 k 개. 빈칸 맞히기로 학습한 모델만.
   */
  async fillMask(text: string, k = 5): Promise<{ position: number; candidates: { token: string; prob: number }[] }[]> {
    const vocab = this.trained();
    if (!this.cfg.mask) throw new EngineError('BAD_CONFIG', '빈칸 채우기는 빈칸 맞히기(BERT식)로 학습한 모델에서만 돼요.');
    const MASK = vocab.length;
    const chars = Array.from(text);
    const ids: number[] = [];
    const holes: number[] = [];
    chars.forEach((c) => {
      if (c === '_') {
        holes.push(ids.length);
        ids.push(MASK);
      } else ids.push(...this.toIds(c));
    });
    if (!holes.length) throw new EngineError('BAD_INPUT', "빈칸 자리에 '_' 를 넣어 주세요.");
    const tf = this.tf!;
    const x = tf.tensor2d([ids.slice(0, this.cfg.C)], [1, Math.min(ids.length, this.cfg.C)], 'int32');
    const p = tf.tidy(() => tf.softmax(tf.squeeze(this.forward(x).logits, [0])));
    const pr = (await p.array()) as number[][];
    tf.dispose([x, p]);
    return holes
      .filter((h) => h < pr.length)
      .map((h) => ({
        position: h,
        candidates: pr[h]
          .map((q, i) => ({ token: vocab[i], prob: q }))
          .sort((a, b) => b.prob - a.prob)
          .slice(0, k),
      }));
  }

  /** 다음 토큰 하나 (분류 머리가 있으면 클래스) */
  async predict(x: unknown): Promise<Prediction> {
    const vocab = this.trained();
    if (typeof x !== 'string') throw new EngineError('BAD_INPUT', '트랜스포머에는 문장(글자열)을 넣어 주세요.');
    if (this.K) {
      const ids = [...this.toIds(x), vocab.indexOf(END)].slice(0, this.cfg.C);
      const tf = this.tf!;
      const { x: xt, p } = this.classBatch([{ w: ids, i: 0 }], [0]);
      const pr = tf.tidy(() => tf.softmax(this.classLogits(xt, p)));
      const probs = Array.from(await pr.data());
      tf.dispose([xt, p, pr]);
      const b = probs.indexOf(Math.max(...probs));
      return { value: b, probs, label: this.classNames[b] };
    }
    this.noGen();
    const p = await this.nextProbs(this.startIds(x));
    const b = p.indexOf(Math.max(...p));
    return { value: b, probs: p, label: vocab[b] };
  }

  async evaluate(data: Dataset): Promise<EvalResult & { loss: number; byCarry?: { carry: boolean; count: number; accuracy: number }[]; examples?: { problem: string; output: string; correct: boolean }[] }> {
    this.trained();
    const d = this.requireSeq(data, '평가');
    if (d.problems) return this.evalArith(d);
    const m = await this.measure(d);
    if (d.task === 'classify') {
      const K = this.K;
      const confusion = Array.from({ length: K }, () => new Array(K).fill(0));
      this.windows(d).forEach((o, j) => {
        const y = d.labels![o.i];
        if (confusion[y]) confusion[y][m.preds[j]] += 1;
      });
      return { count: m.count, accuracy: m.accuracy, loss: m.loss, confusion, classNames: this.classNames.slice() };
    }
    return { count: m.count, accuracy: m.accuracy, loss: m.loss };
  }

  /** 덧셈: 문제만 주고 끝까지 쓰게 해서 답이 맞은 비율 (가장 확률 높은 글자만 고름) */
  private async evalArith(d: SequenceDataset) {
    const outs = await this.solve(d, { temperature: 0 });
    const m = await this.measure(d);
    const by = [false, true].map((carry) => {
      const ix = d.problems!.map((p, i) => [p, i] as const).filter(([p]) => p.carry === carry);
      return { carry, count: ix.length, accuracy: ix.length ? ix.filter(([, i]) => outs[i].correct).length / ix.length : 0 };
    });
    return {
      count: outs.length,
      accuracy: outs.filter((o) => o.correct).length / outs.length,
      loss: m.loss,
      byCarry: by,
      examples: outs.slice(0, 8).map((o, i) => ({ problem: `${d.problems![i].a}+${d.problems![i].b}=`, output: o.text, correct: o.correct })),
    };
  }

  /** 덧셈 문제 풀기 (같은 길이 문제끼리 묶어서) */
  private async solve(d: SequenceDataset, { temperature, rng }: { temperature: number; rng?: Rng }) {
    const vocab = this.trained();
    const mode = d.arithMode ?? 'direct';
    const res: { text: string; tokens: number[]; correct: boolean; prompt: number[] }[] = new Array(d.problems!.length);
    // 길이가 다른 문제도 한 묶음으로 (nextProbsBatch 가 길이 차이를 처리)
    const groups = new Map<number, number[]>([[0, d.problems!.map((_, i) => i)]]);
    // 정답보다 2글자 넘게 길면 어차피 틀린 답이라 거기서 멈춘다
    const maxNew = Math.max(...d.sequences.map((s, i) => s.length - (d.lossFrom?.[i] ?? 0))) + 1;
    const r = rng ?? new Rng(1);
    for (const ix of groups.values())
      for (let s = 0; s < ix.length; s += 64) {
        const part = ix.slice(s, s + 64);
        const prompts = part.map((i) => this.toIds(`${d.problems![i].a}+${d.problems![i].b}=`));
        const outs = await this.sampleBatch(prompts, maxNew, temperature, r);
        part.forEach((i, j) => {
          const text = decode({ vocab }, outs[j].filter((t) => vocab[t] !== END));
          res[i] = { text, tokens: outs[j], prompt: prompts[j], correct: parseArithAnswer(text, mode) === d.problems![i].answer };
        });
      }
    return res;
  }

  /**
   * T27 정답 확인 보상 강화학습 (REINFORCE): 문제마다 답을 뽑아 쓰고(온도 1), 맞으면 1 틀리면 0.
   * 묶음 평균 보상을 빼서(기준선) 보상이 높은 답의 확률을 올린다. steps 번 반복.
   */
  async trainRL(data: Dataset, opts: { steps?: number; batch?: number; temperature?: number; seed?: number; learningRate?: number; onStep?: (s: { step: number; steps: number; reward: number; ms: number }) => void } = {}) {
    this.trained();
    this.noGen();
    const d = this.requireSeq(data, '강화학습');
    if (!d.problems) throw new EngineError('BAD_INPUT', '강화학습은 정답을 확인할 수 있는 덧셈 과제 데이터로 해요.');
    const tf = this.tf!;
    const rng = new Rng(opts.seed ?? 5);
    const steps = Math.max(1, Math.min(2000, Math.round(opts.steps ?? 200)));
    const bs = opts.batch ?? 16;
    const vars = this.trainable(false);
    const opt = tf.train.adam(opts.learningRate ?? 1e-4);
    const history: { step: number; reward: number }[] = [];
    const t0 = performance.now();
    for (let st = 0; st < steps; st++) {
      const ix = Array.from({ length: bs }, () => Math.floor(rng.next() * d.problems!.length));
      const sub: SequenceDataset = { ...d, problems: ix.map((i) => d.problems![i]), sequences: ix.map((i) => d.sequences[i]), lossFrom: ix.map((i) => d.lossFrom?.[i] ?? 0) };
      const outs = await this.solve(sub, { temperature: opts.temperature ?? 1, rng });
      const r = outs.map((o) => (o.correct ? 1 : 0));
      const mean = r.reduce((a: number, b: number) => a + b, 0) / r.length;
      history.push({ step: st + 1, reward: mean });
      opts.onStep?.({ step: st + 1, steps, reward: mean, ms: performance.now() - t0 });
      const adv = r.map((x) => x - mean);
      if (adv.every((a) => a === 0)) continue;
      const seqs = outs.map((o) => ({ w: [...o.prompt, ...o.tokens], from: o.prompt.length }));
      const { x, y, m } = this.nextBatch(seqs);
      const T = x.shape[1];
      const wAdv = new Float32Array(bs * T);
      seqs.forEach((_, b) => wAdv.fill(adv[b], b * T, (b + 1) * T));
      const a = tf.tensor1d(wAdv);
      await this.trainOn(() => {
        const lg = this.forward(x).logits;
        const V = lg.shape[2];
        const lp = tf.sum(tf.mul(tf.logSoftmax(tf.reshape(lg, [-1, V])), tf.oneHot(y, V)), 1);
        return tf.div(tf.neg(tf.sum(tf.mul(tf.mul(lp, m), a))), bs) as TF.Scalar;
      }, vars, opt);
      tf.dispose([x, y, m, a]);
      await new Promise((res) => setTimeout(res, 0));
    }
    opt.dispose();
    return { history, ms: performance.now() - t0 };
  }

  // ---------------- T25 선호 학습 ----------------

  /**
   * 같은 시작으로 두 문장씩 n 쌍. mode 'auto' = "존댓말을 좋아하는 가상 평가자"가 "요." 로 끝나는 쪽을 고른다
   * (둘 다 / 둘 다 아니면 고르지 않음 = chosen null). 'me' = 모두 null (학생이 고른다).
   */
  async collectPreferences(opts: { n?: number; start?: string; mode?: 'me' | 'auto'; temperature?: number; seed?: number } = {}): Promise<PreferencePair[]> {
    const n = Math.max(1, Math.min(100, Math.round(opts.n ?? 16)));
    const start = opts.start ?? '저는';
    const s = await this.generateMany(start, 2 * n, { temperature: opts.temperature ?? 1, seed: opts.seed ?? 3 });
    return Array.from({ length: n }, (_, i) => {
      const a = s[2 * i];
      const b = s[2 * i + 1];
      let chosen: 'a' | 'b' | null = null;
      if (opts.mode === 'auto' && isPolite(a) !== isPolite(b)) chosen = isPolite(a) ? 'a' : 'b';
      return { prompt: start, a, b, chosen };
    });
  }

  /** 고른 쌍의 [시작 + 답 + 끝] 번호 */
  private pairIds(p: PreferencePair, which: 'chosen' | 'rejected') {
    const txt = (which === 'chosen') === (p.chosen === 'a') ? p.a : p.b;
    const prompt = this.toIds(p.prompt);
    const body = txt.startsWith(p.prompt) ? txt.slice(p.prompt.length) : txt;
    return { w: [...prompt, ...this.toIds(body), this.vocab!.indexOf(END)], from: prompt.length };
  }

  /** 답 부분 로그 확률의 합 [N] */
  private seqLogp(x: TF.Tensor2D, y: TF.Tensor1D, m: TF.Tensor1D, vars?: Record<string, TF.Tensor>) {
    const tf = this.tf!;
    const lg = this.forward(x, { vars }).logits;
    const [B, T, V] = lg.shape;
    const lp = tf.sum(tf.mul(tf.logSoftmax(tf.reshape(lg, [-1, V])), tf.oneHot(y, V)), 1);
    return tf.sum(tf.reshape(tf.mul(lp, m), [B, T]), 1) as TF.Tensor1D;
  }

  /**
   * DPO: −log σ(β·[(log π(고른 답) − log π_ref(고른 답)) − (log π(버린 답) − log π_ref(버린 답))]).
   * π_ref = 처음 dpo 를 부를 때의 모델 (얼려 둔 사본). steps 번, 고른 쌍 전부를 한 묶음으로.
   */
  async dpo(pairs: PreferencePair[], opts: { beta?: number; steps?: number; learningRate?: number } = {}) {
    this.trained();
    const tf = this.tf!;
    const use = pairs.filter((p) => p.chosen === 'a' || p.chosen === 'b');
    if (!use.length) throw new EngineError('NO_DATA', '고른 쌍이 하나도 없어요. 두 답 중 하나를 골라 주세요.');
    const beta = opts.beta ?? 0.1;
    const steps = Math.max(1, Math.min(1000, Math.round(opts.steps ?? 50)));
    this.ref ??= Object.fromEntries(Object.entries(this.vars).map(([n, v]) => [n, tf.keep(v.clone())]));
    const rows = [...use.map((p) => this.pairIds(p, 'chosen')), ...use.map((p) => this.pairIds(p, 'rejected'))];
    const { x, y, m } = this.nextBatch(rows);
    const P = use.length;
    const refLp = tf.tidy(() => this.seqLogp(x, y, m, this.ref));
    const vars = this.trainable(false);
    const opt = tf.train.adam(opts.learningRate ?? 3e-4);
    const history: { step: number; loss: number; margin: number; accuracy: number }[] = [];
    const t0 = performance.now();
    for (let st = 0; st < steps; st++) {
      let margin = 0;
      let acc = 0;
      const loss = await this.trainOn(() => {
        const dd = tf.sub(this.seqLogp(x, y, m), refLp);
        const z = tf.mul(beta, tf.sub(tf.slice(dd, [0], [P]), tf.slice(dd, [P], [P])));
        margin = tf.mean(z).dataSync()[0];
        acc = tf.mean(tf.cast(tf.greater(z, 0), 'float32')).dataSync()[0];
        return tf.neg(tf.mean(tf.logSigmoid(z))) as TF.Scalar;
      }, vars, opt);
      history.push({ step: st + 1, loss, margin: margin / beta, accuracy: acc });
      await new Promise((r) => setTimeout(r, 0));
    }
    tf.dispose([x, y, m, refLp]);
    opt.dispose();
    return { pairs: P, history, ms: performance.now() - t0 };
  }

  // ---------------- 얼리기 · LoRA · 크기 · 저장 ----------------

  /** 지금 있는 가중치를 모두 얼린다 (이후 붙는 분류 머리·LoRA 만 학습) */
  freeze() {
    if (!this.vocab) this.freezeOnBuild = true; // 아직 안 만든 몸통 (사전학습 없이 얼리기 비교)
    Object.keys(this.vars).forEach((n) => this.frozen.add(n));
  }

  unfreeze() {
    this.freezeOnBuild = false;
    this.frozen.clear();
  }

  /** 어텐션 Wq·Wv 마다 A [D, r] · B [r, D] (B = 0 이라 처음엔 원래 모델과 같다). 나머지는 얼린다 */
  addLoRA(rank = 4) {
    this.trained();
    if (this.loraRank) throw new EngineError('BAD_CONFIG', 'LoRA 어댑터가 이미 붙어 있어요.');
    const r = Math.round(rank);
    if (!(r >= 1 && r <= this.cfg.D)) throw new EngineError('BAD_CONFIG', `랭크는 1~${this.cfg.D} 사이여야 해요.`);
    this.freeze();
    this.opt?.dispose();
    this.opt = undefined;
    for (let i = 0; i < this.cfg.L; i++)
      for (const w of ['q', 'v']) {
        this.param(`A${w}${i}`, [this.cfg.D, r], Math.sqrt(1 / this.cfg.D));
        this.param(`B${w}${i}`, [r, this.cfg.D], 0);
      }
    this.loraRank = r;
  }

  /** 전체 · 학습하는 · 토큰 하나가 실제로 쓰는(MoE) 파라미터 수 */
  paramCounts() {
    const total = this.totalParams();
    const trainable = this.trainable(this.K > 0).reduce((s, v) => s + v.size, 0);
    const { L, D, E, k } = this.cfg;
    const expert = 2 * D * 4 * D + 4 * D + D;
    const active = E ? total - L * (E - k) * expert : total;
    return { total, trainable, active, trainableRatio: trainable / total, activeRatio: active / total, loraRank: this.loraRank };
  }

  /** 가중치 저장 (미리 학습된 모델 파일 만들기). LoRA·분류 머리는 빼고 몸통만 */
  async exportWeights(name?: string): Promise<TransformerWeights> {
    const vocab = this.trained();
    const tensors: TransformerWeights['tensors'] = {};
    for (const [n, v] of Object.entries(this.vars)) if (!/^(A|B)[qv]\d+$|^Wc$|^bc$/.test(n)) tensors[n] = [v.shape, toB64((await v.data()) as Float32Array)];
    return { format: 'ml-engine-transformer', version: 1, name, config: { ...this.config }, vocab: vocab.slice(), epoch: this.epoch, tensors };
  }

  /** 저장한 가중치로 모델 만들기 */
  static async fromWeights(w: TransformerWeights, patch: Partial<ModelConfig> = {}): Promise<TransformerModel> {
    if (w?.format !== 'ml-engine-transformer') throw new EngineError('BAD_INPUT', '트랜스포머 가중치 파일이 아니에요.');
    const m = new TransformerModel({ ...w.config, ...patch });
    const tf = await m.ensureTf();
    m.vocab = w.vocab.slice();
    m.build(m.vocab.length);
    for (const [n, [shape, b64]] of Object.entries(w.tensors)) {
      if (!m.vars[n]) throw new EngineError('DIM_MISMATCH', `가중치 ${n} 가 이 모델에 없어요.`);
      if (m.vars[n].shape.join() !== shape.join()) throw new EngineError('DIM_MISMATCH', `가중치 ${n} 모양이 맞지 않아요.`);
      const t = tf.tensor(fromB64(b64), shape);
      m.vars[n].assign(t);
      t.dispose();
    }
    m.epoch = w.epoch;
    return m;
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: this.type, epoch: this.epoch };
    const { L, H, D, C, E } = this.cfg;
    out.architecture = [L, H, D, C];
    if (!this.vocab) return out;
    out.totalParams = this.totalParams();
    out.paramCounts = this.paramCounts();
    if (E) out.auxLoss = this.lastAux;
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
        return { atts: f.atts.map((a) => tf.squeeze(a, [0])), last, probs: f.router.map((q) => q.probs), picks: f.router.map((q) => tf.cast(q.picks, 'int32')) };
      });
      out.attention = (await Promise.all(r.atts.map((a) => a.array()))) as number[][][][];
      out.nextProbs = Array.from(await r.last.data());
      if (E) {
        const picks = (await Promise.all(r.picks.map((p) => p.array()))) as number[][][];
        const probs = (await Promise.all(r.probs.map((p) => p.array()))) as number[][][];
        out.router = picks.map((pk, l) => ({
          picks: pk,
          probs: probs[l],
          usage: Array.from({ length: E }, (_, e) => pk.filter((t) => t.includes(e)).length / pk.length),
        }));
      }
      tf.dispose([x, ...r.atts, r.last, ...r.probs, ...r.picks]);
    }
    return out;
  }
}
