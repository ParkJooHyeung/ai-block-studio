import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import { S2S_END, type Seq2SeqDataset } from '../data/v05';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo } from '../types';
import { needNumber } from './base';
import { TfModel } from './tfbase';

export const SEQ2SEQ_DEFAULTS = { hidden: 32, learningRate: 0.01, batchSize: 32 };

/**
 * N18 인코더-디코더 + 어텐션 (T12, 날짜 형식 바꾸기).
 * 인코더 GRU 가 입력 글자를 읽어 상태 h_1..h_T 를 남기고, 디코더 GRU 가 출력 글자를 하나씩 낸다.
 * attention: true 면 디코더가 글자마다 h_1..h_T 중 어디를 볼지 고른다 (점곱 어텐션, Luong).
 * false 면 마지막 상태 하나에 모든 것을 담아야 한다 (어텐션 이전의 seq2seq).
 * 학습은 정답 앞 글자를 넣는 교사 강요, 예측은 탐욕 디코딩. step() 한 번 = 1에폭.
 */
export class Seq2SeqModel extends TfModel {
  readonly type = 'seq2seq' as const;
  readonly task = 'classification' as const;
  private data?: Seq2SeqDataset;

  protected defaultLr() {
    return SEQ2SEQ_DEFAULTS.learningRate;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.hidden, '은닉 크기', 2, 256, true);
    needNumber(c.learningRate, '학습률', 0, 1);
    needNumber(c.batchSize, '배치 크기', 1, 4096, true);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.hidden !== b.hidden || a.seed !== b.seed || (a.attention ?? true) !== (b.attention ?? true);
  }

  private get H() {
    return this.config.hidden ?? SEQ2SEQ_DEFAULTS.hidden;
  }

  private get useAtt() {
    return this.config.attention ?? true;
  }

  private async bind(data: Dataset | undefined, who: string) {
    const d = data as unknown as Seq2SeqDataset;
    if (!d || d.kind !== 'seq2seq') throw new EngineError('BAD_INPUT', `${who}: 바꾸기 모델은 (입력, 출력) 쌍 데이터가 필요해요. ("날짜 바꾸기 문제" 블록)`);
    if (!d.pairs.length) throw new EngineError('NO_DATA', `${who}: 쌍이 하나도 없어요.`);
    await this.ensureTf();
    if (this.vars.Es) {
      if (this.vars.Es.shape[0] !== d.srcVocab.length || this.vars.Wo.shape[1] !== d.tgtVocab.length)
        throw new EngineError('DIM_MISMATCH', '학습 중에 글자 사전이 바뀌었어요. 처음부터 다시 실행하세요.');
    } else {
      const H = this.H;
      this.param('Es', [d.srcVocab.length, H], 0.3);
      this.param('Et', [d.tgtVocab.length, H], 0.3);
      for (const p of ['e', 'd']) {
        this.param(`${p}W`, [H, 3 * H], Math.sqrt(1 / H));
        this.param(`${p}U`, [H, 3 * H], Math.sqrt(1 / H));
        this.param(`${p}b`, [3 * H], 0);
      }
      this.param('Wc', [2 * H, H], Math.sqrt(1 / (2 * H)));
      this.param('bc', [H], 0);
      this.param('Wo', [H, d.tgtVocab.length], Math.sqrt(1 / H));
      this.param('bo', [d.tgtVocab.length], 0);
    }
    this.data ??= d;
    return d;
  }

  /** GRU 한 걸음. x, h [B, H] */
  private gru(p: 'e' | 'd', x: TF.Tensor2D, h: TF.Tensor2D) {
    const tf = this.tf!;
    const v = this.vars;
    const H = this.H;
    const gx = tf.add(tf.matMul(x, v[`${p}W`] as TF.Tensor2D), v[`${p}b`]);
    const gh = tf.matMul(h, v[`${p}U`] as TF.Tensor2D);
    const [xz, xr, xn] = tf.split(gx, 3, 1);
    const [hz, hr, hn] = tf.split(gh, 3, 1);
    const z = tf.sigmoid(tf.add(xz, hz));
    const r = tf.sigmoid(tf.add(xr, hr));
    const n = tf.tanh(tf.add(xn, tf.mul(r, hn)));
    void H;
    return tf.add(tf.mul(tf.sub(1, z), n), tf.mul(z, h)) as TF.Tensor2D;
  }

  private encode(src: number[][]) {
    const tf = this.tf!;
    const B = src.length;
    const T = Math.max(...src.map((s) => s.length));
    const ids = new Int32Array(B * T);
    const m = new Float32Array(B * T);
    src.forEach((s, b) => s.forEach((c, t) => ((ids[b * T + t] = Math.max(0, c)), (m[b * T + t] = 1))));
    const idsT = tf.tensor2d(ids, [B, T], 'int32');
    const mask = tf.tensor2d(m, [B, T]);
    let h = tf.zeros([B, this.H]) as TF.Tensor2D;
    const states: TF.Tensor2D[] = [];
    for (let t = 0; t < T; t++) {
      const x = tf.gather(this.vars.Es, tf.slice(idsT, [0, t], [B, 1]).reshape([B])) as TF.Tensor2D;
      const mt = tf.slice(mask, [0, t], [B, 1]);
      const nh = this.gru('e', x, h);
      h = tf.add(tf.mul(nh, mt), tf.mul(h, tf.sub(1, mt))) as TF.Tensor2D;
      states.push(h);
    }
    return { enc: tf.stack(states, 1) as TF.Tensor3D, h, mask };
  }

  /** 디코더 한 걸음: 이전 글자 y [B] → 로짓 [B, V], 어텐션 [B, T] */
  private decodeStep(y: TF.Tensor1D, h: TF.Tensor2D, enc: TF.Tensor3D, mask: TF.Tensor2D) {
    const tf = this.tf!;
    const v = this.vars;
    const nh = this.gru('d', tf.gather(v.Et, y) as TF.Tensor2D, h);
    let ctx: TF.Tensor2D;
    let att: TF.Tensor2D | undefined;
    if (this.useAtt) {
      const s = tf.squeeze(tf.matMul(enc, tf.expandDims(nh, 2)), [2]);
      att = tf.softmax(tf.add(s, tf.mul(tf.sub(1, mask), -1e9))) as TF.Tensor2D;
      ctx = tf.squeeze(tf.matMul(tf.expandDims(att, 1), enc), [1]) as TF.Tensor2D;
    } else ctx = tf.zerosLike(nh);
    const o = tf.tanh(tf.add(tf.matMul(tf.concat([nh, ctx], 1), v.Wc as TF.Tensor2D), v.bc));
    return { logits: tf.add(tf.matMul(o, v.Wo as TF.Tensor2D), v.bo) as TF.Tensor2D, h: nh, att };
  }

  private lossOf(pairs: Seq2SeqDataset['pairs']) {
    const tf = this.tf!;
    const { enc, h: h0, mask } = this.encode(pairs.map((p) => p.src));
    const T = Math.max(...pairs.map((p) => p.tgt.length));
    const V = this.vars.Wo.shape[1]!;
    let h = h0;
    let loss: TF.Tensor = tf.scalar(0);
    let count = 0;
    for (let t = 0; t < T; t++) {
      const prev = tf.tensor1d(pairs.map((p) => (t === 0 ? 0 : p.tgt[t - 1] ?? 0)), 'int32');
      const r = this.decodeStep(prev, h, enc, mask);
      h = r.h;
      const yt = pairs.map((p) => p.tgt[t] ?? 0);
      const mt = tf.tensor1d(pairs.map((p) => (t < p.tgt.length ? 1 : 0)));
      const nll = tf.neg(tf.sum(tf.mul(tf.logSoftmax(r.logits), tf.oneHot(tf.tensor1d(yt, 'int32'), V)), 1));
      loss = tf.add(loss, tf.sum(tf.mul(nll, mt)));
      count += pairs.filter((p) => t < p.tgt.length).length;
    }
    return tf.div(loss, Math.max(1, count)) as TF.Scalar;
  }

  async step(data: Dataset): Promise<StepInfo> {
    this.alive();
    const d = await this.bind(data, '바꾸기 모델');
    const t0 = performance.now();
    const order = this.rng.shuffle(d.pairs.map((_, i) => i));
    const bs = this.config.batchSize ?? SEQ2SEQ_DEFAULTS.batchSize;
    let loss = 0;
    let n = 0;
    for (let s = 0; s < order.length; s += bs) {
      const batch = order.slice(s, s + bs).map((i) => d.pairs[i]);
      loss += (await this.trainOn(() => this.lossOf(batch))) * batch.length;
      n += batch.length;
      await new Promise((r) => setTimeout(r, 0));
    }
    this.epoch++;
    const info: StepInfo = { epoch: this.epoch, loss: loss / n, ...this.timeInfo(t0) };
    if (!Number.isFinite(info.loss!)) info.diverged = true;
    return info;
  }

  private trained() {
    if (!this.vars.Es || !this.data) throw new EngineError('NOT_TRAINED', '바꾸기 모델을 먼저 학습시키세요.');
    return this.data;
  }

  /** 탐욕 디코딩 (묶음) */
  private async greedy(srcs: number[][], maxLen = 24) {
    const tf = this.tf!;
    const d = this.trained();
    const B = srcs.length;
    const outs: number[][] = srcs.map(() => []);
    const atts: number[][][] = srcs.map(() => []);
    const done = new Array(B).fill(false);
    const e = tf.tidy(() => {
      const r = this.encode(srcs);
      return { enc: r.enc, h: r.h, mask: r.mask };
    }) as { enc: TF.Tensor3D; h: TF.Tensor2D; mask: TF.Tensor2D };
    const { enc, mask } = e;
    const h0 = e.h;
    let h = h0;
    let prev = tf.zeros([B], 'int32') as TF.Tensor1D;
    for (let t = 0; t < maxLen && done.some((x) => !x); t++) {
      const r = tf.tidy(() => {
        const o = this.decodeStep(prev, h, enc, mask);
        return { pick: tf.argMax(o.logits, 1), h: o.h, att: o.att ?? tf.zeros([1]) };
      }) as { pick: TF.Tensor1D; h: TF.Tensor2D; att: TF.Tensor };
      const pick = r.pick;
      const ids = Array.from(await pick.data());
      const a = this.useAtt ? ((await r.att.array()) as number[][]) : undefined;
      tf.dispose([prev, r.att, ...(t > 0 ? [h] : [])]);
      h = r.h;
      prev = pick;
      ids.forEach((c, b) => {
        if (done[b]) return;
        if (c === 0) done[b] = true;
        else {
          outs[b].push(c);
          if (a) atts[b].push(a[b].slice(0, srcs[b].length));
        }
      });
    }
    tf.dispose([enc, h, h0, mask, prev]);
    return outs.map((o, b) => ({ output: o.map((c) => d.tgtVocab[c]).join(''), attention: this.useAtt ? atts[b] : undefined }));
  }

  private encodeText(text: string) {
    const d = this.trained();
    const ids = [...text].map((c) => d.srcVocab.indexOf(c));
    const bad = [...text].filter((_, i) => ids[i] < 0);
    if (bad.length) throw new EngineError('BAD_INPUT', `'${bad[0]}'은(는) 배운 적 없는 글자예요.`);
    return ids;
  }

  async translate(text: string) {
    const [r] = await this.greedy([this.encodeText(text)]);
    return r;
  }

  async predict(x: number[] | ImageInput | string): Promise<Prediction> {
    if (typeof x !== 'string') throw new EngineError('BAD_INPUT', '바꾸기 모델에는 글자를 넣어 주세요.');
    const r = await this.translate(x);
    return { value: 0, label: r.output };
  }

  async evaluate(data: Dataset): Promise<EvalResult & { mistakes2?: { input: string; expected: string; output: string }[] }> {
    const d = await this.bind(data, '평가');
    const tv = this.trained();
    let exact = 0;
    let chars = 0;
    let charOk = 0;
    const wrong: { input: string; expected: string; output: string }[] = [];
    for (let s = 0; s < d.pairs.length; s += 128) {
      const batch = d.pairs.slice(s, s + 128);
      const rs = await this.greedy(batch.map((p) => p.src));
      rs.forEach((r, i) => {
        const want = batch[i].tgt.filter((c) => c !== 0).map((c) => tv.tgtVocab[c] ?? S2S_END).join('');
        if (r.output === want) exact++;
        else if (wrong.length < 50) wrong.push({ input: d.srcText[s + i], expected: want, output: r.output });
        for (let k = 0; k < want.length; k++) {
          chars++;
          if (r.output[k] === want[k]) charOk++;
        }
      });
    }
    return { count: d.pairs.length, accuracy: exact / d.pairs.length, charAccuracy: charOk / Math.max(1, chars), mistakes2: wrong };
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'seq2seq', epoch: this.epoch };
    if (!this.vars.Es) return out;
    out.totalParams = this.totalParams();
    if (req.translateFor) {
      const r = await this.translate(req.translateFor);
      out.translation = { input: req.translateFor, output: r.output, attention: r.attention };
    }
    return out;
  }
}
