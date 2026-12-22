import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import type { SequenceDataset } from '../data/sequence';
import type { Dataset, EvalResult, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo } from '../types';
import { needNumber } from './base';
import { TfModel } from './tfbase';

/**
 * v0.7 T30 상태공간 모델 (Mamba 를 아주 작게): 글자마다 상태 h (크기 state) 를
 *   h_t = a_t ⊙ h_{t−1} + (1 − a_t) ⊙ u_t,   u_t = W_u·x_t
 * 로 갱신한다. 곱하기·더하기만 있어서(선형) 길어도 기울기가 잘 사라지지 않고, 한 글자에 드는 계산이 길이와 상관없이 같다.
 * selective(기본 true): 잊는 정도 a_t = σ(W_a·x_t + b) 를 글자를 보고 정한다 (Mamba 의 "선택").
 * false 면 a = σ(b) 로 늘 같다 (S4 같은 고정 상태공간). 순서 분류(task 'classify')만: 마지막 상태로 클래스를 고른다.
 */
export class SSMModel extends TfModel {
  readonly type = 'ssm' as const;
  readonly task = 'classification' as const;
  private vocab?: string[];
  private classNames: string[] = [];

  protected defaultLr() {
    return 0.01;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.state, '상태 크기', 1, 256, true);
    needNumber(c.learningRate, '학습률', 0, 1);
    needNumber(c.batchSize, '배치 크기', 1, 4096, true);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.state !== b.state || a.selective !== b.selective || a.seed !== b.seed;
  }

  protected resetState() {
    this.vocab = undefined;
    this.classNames = [];
  }

  private get S() {
    return this.config.state ?? 16;
  }

  private bind(data: Dataset | undefined, who: string) {
    const d = data as SequenceDataset;
    if (!d || d.kind !== 'sequence' || d.task !== 'classify' || !d.labels) throw new EngineError('BAD_INPUT', `${who}: 상태공간 모델은 순서 분류 데이터(예: 첫 글자 기억하기)가 필요해요.`);
    if (!d.sequences.length) throw new EngineError('NO_DATA', `${who}: 순서가 하나도 없어요.`);
    if (!this.vocab) {
      this.vocab = d.vocab.slice();
      const K = Math.max(d.classNames?.length ?? 0, 1 + Math.max(...d.labels));
      this.classNames = d.classNames?.slice() ?? Array.from({ length: K }, (_, i) => String(i));
      const V = d.vocab.length;
      const S = this.S;
      this.param('emb', [V, S], 0.5);
      this.param('Wu', [S, S]);
      this.param('Wa', [S, S], 0.1);
      this.param('ba', [S], 0);
      this.vars.ba.assign(this.tf!.fill([S], 3)); // 처음엔 잘 잊지 않게 (a ≈ 0.95)
      this.param('Wo', [S, K]);
      this.param('bo', [K], 0);
    } else if (d.vocab.join() !== this.vocab.join()) throw new EngineError('DIM_MISMATCH', '학습할 때와 다른 글자 사전이에요. 처음부터 다시 실행하세요.');
    return d;
  }

  /** ids [B, T], m [B, T] (1 = 글자, 0 = 채움) → 마지막 상태 [B, S] */
  private run(ids: TF.Tensor2D, m: TF.Tensor2D) {
    const tf = this.tf!;
    const v = this.vars;
    const [B, T] = ids.shape;
    const S = this.S;
    const x = tf.reshape(tf.gather(v.emb, ids), [B * T, S]) as TF.Tensor2D;
    const u = tf.reshape(tf.matMul(x, v.Wu as TF.Tensor2D), [B, T, S]);
    const gate = this.config.selective === false ? tf.add(tf.zeros([B * T, S]), v.ba) : tf.add(tf.matMul(x, v.Wa as TF.Tensor2D), v.ba);
    // 채운 자리는 a = 1 (상태 그대로). 마지막 상태만 필요하므로 반복 대신 한 번에 계산 (병렬 스캔):
    // h_T = Σ_t (a_{t+1}·…·a_T)(1−a_t) u_t,  곱은 log 의 누적합으로 → 시간 길이만큼 반복하지 않아 훨씬 빠르다
    const mm = tf.expandDims(m, 2);
    const g = tf.reshape(gate, [B, T, S]);
    const logA = tf.mul(tf.neg(tf.softplus(tf.neg(g))), mm); // log σ(g), 채운 자리 0
    const oneMinusA = tf.mul(tf.sigmoid(tf.neg(g)), mm); // 1 − σ(g), 채운 자리 0
    // Σ_{s>t} log a_s (TF.js 누적합 기울기는 마지막 축에서만 맞아서 [B,S,T] 로 돌려 계산)
    const after = tf.transpose(tf.cumsum(tf.transpose(logA, [0, 2, 1]), 2, true, true), [0, 2, 1]);
    const h = tf.sum(tf.mul(tf.mul(tf.exp(after), oneMinusA), u), 1);
    return h as TF.Tensor2D;
  }

  private batch(d: SequenceDataset, ix: number[]) {
    const tf = this.tf!;
    const T = Math.max(...ix.map((i) => d.sequences[i].length));
    const ids = new Int32Array(ix.length * T);
    const m = new Float32Array(ix.length * T);
    ix.forEach((i, b) => d.sequences[i].forEach((tok, t) => ((ids[b * T + t] = tok), (m[b * T + t] = 1))));
    return { ids: tf.tensor2d(ids, [ix.length, T], 'int32'), m: tf.tensor2d(m, [ix.length, T]), y: tf.tensor1d(ix.map((i) => d.labels![i]), 'int32') };
  }

  private logits(ids: TF.Tensor2D, m: TF.Tensor2D) {
    const tf = this.tf!;
    return tf.add(tf.matMul(this.run(ids, m), this.vars.Wo as TF.Tensor2D), this.vars.bo) as TF.Tensor2D;
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    await this.ensureTf();
    const d = this.bind(data, '상태공간 모델');
    const tf = this.tf!;
    const t0 = performance.now();
    const order = this.rng.shuffle(d.sequences.map((_, i) => i));
    const bs = this.config.batchSize ?? 32;
    const K = this.classNames.length;
    for (let s = 0; s < order.length; s += bs) {
      const { ids, m, y } = this.batch(d, order.slice(s, s + bs));
      await this.trainOn(() => tf.losses.softmaxCrossEntropy(tf.oneHot(y, K), this.logits(ids, m)) as TF.Scalar);
      tf.dispose([ids, m, y]);
      await new Promise((r) => setTimeout(r, 0));
    }
    this.epoch++;
    const ev = await this.measure(d);
    const info: StepInfo = { epoch: this.epoch, loss: ev.loss, accuracy: ev.accuracy, ...this.timeInfo(t0) };
    if (opts.validation) {
      const v = await this.measure(this.bind(opts.validation, '검증'));
      info.valLoss = v.loss;
      info.valAccuracy = v.accuracy;
    }
    return info;
  }

  private async measure(d: SequenceDataset) {
    const tf = this.tf!;
    const K = this.classNames.length;
    let loss = 0;
    let ok = 0;
    const preds: number[] = [];
    const t0 = performance.now();
    for (let s = 0; s < d.sequences.length; s += 128) {
      const ix = Array.from({ length: Math.min(128, d.sequences.length - s) }, (_, k) => s + k);
      const { ids, m, y } = this.batch(d, ix);
      const r = tf.tidy(() => {
        const lg = this.logits(ids, m);
        const nll = tf.neg(tf.sum(tf.mul(tf.logSoftmax(lg), tf.oneHot(y, K)), 1));
        return [tf.sum(nll), tf.argMax(lg, 1)];
      });
      loss += (await r[0].data())[0];
      const p = Array.from(await r[1].data());
      preds.push(...p);
      p.forEach((q, k) => (ok += q === d.labels![ix[k]] ? 1 : 0));
      tf.dispose([ids, m, y, ...r]);
    }
    const n = d.sequences.length;
    return { loss: loss / n, accuracy: ok / n, preds, msPerSeq: (performance.now() - t0) / n };
  }

  async predict(x: unknown): Promise<Prediction> {
    if (!this.vocab) throw new EngineError('NOT_TRAINED', '상태공간 모델을 먼저 학습시키세요.');
    const ids = typeof x === 'string' ? Array.from(x).map((c) => this.vocab!.indexOf(c)) : (x as number[]);
    if (ids.some((i) => i < 0)) throw new EngineError('BAD_INPUT', '배운 적 없는 글자가 있어요.');
    const tf = this.tf!;
    const d: SequenceDataset = { kind: 'sequence', name: '', vocab: this.vocab, task: 'classify', sequences: [ids], labels: [0] };
    const { ids: t, m, y } = this.batch(d, [0]);
    const p = tf.tidy(() => tf.softmax(this.logits(t, m)));
    const probs = Array.from(await p.data());
    tf.dispose([t, m, y, p]);
    const b = probs.indexOf(Math.max(...probs));
    return { value: b, probs, label: this.classNames[b] };
  }

  /** 정확도, 순서 하나 처리 시간 msPerSeq (eval_cost), 거리별 정확도 */
  async evaluate(data: Dataset): Promise<EvalResult & { loss: number; msPerSeq: number; byDistance?: { distance: number; count: number; accuracy: number }[] }> {
    if (!this.vocab) throw new EngineError('NOT_TRAINED', '상태공간 모델을 먼저 학습시키세요.');
    const d = this.bind(data, '평가');
    const r = await this.measure(d);
    const out: EvalResult & { loss: number; msPerSeq: number; byDistance?: { distance: number; count: number; accuracy: number }[] } = { count: d.sequences.length, accuracy: r.accuracy, loss: r.loss, msPerSeq: r.msPerSeq };
    if (d.distances) {
      const g = new Map<number, number[]>();
      d.distances.forEach((x, i) => (g.get(x) ?? g.set(x, []).get(x)!).push(i));
      out.byDistance = [...g.entries()].sort((a, b) => a[0] - b[0]).map(([distance, ix]) => ({ distance, count: ix.length, accuracy: ix.filter((i) => r.preds[i] === d.labels![i]).length / ix.length }));
    }
    return out;
  }

  async inspect(_req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'ssm', epoch: this.epoch };
    if (!this.vocab) return out;
    out.totalParams = this.totalParams();
    out.classNames = this.classNames.slice();
    return out;
  }
}
