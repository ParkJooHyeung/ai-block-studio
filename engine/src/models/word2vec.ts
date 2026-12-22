import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { UNK, type WordCorpus } from '../data/v05';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo } from '../types';
import { BaseModel, needNumber } from './base';

export const W2V_DEFAULTS = { dim: 16, window: 2, negatives: 5, learningRate: 0.025, seed: 42 };

/**
 * T11 Word2Vec (skip-gram + 부정 표본). 순수 JS.
 * 낱말마다 "중심 벡터"와 "주변 벡터"를 두고, 실제로 가까이 나온 낱말 쌍은 내적을 크게,
 * 무작위로 뽑은 쌍(부정 표본, 출현 빈도^0.75 비례)은 작게 만든다. step() 한 번 = 1에폭.
 * StepInfo.loss = 쌍마다 −log σ(양성) − Σ log σ(−부정) 의 평균.
 */
export class Word2VecModel extends BaseModel {
  readonly type = 'word2vec' as const;
  private W?: Float64Array; // 중심 [V × D]
  private C?: Float64Array; // 주변 [V × D]
  private data?: WordCorpus;
  private table: number[] = [];
  private rng: Rng;

  constructor(config: ModelConfig = {}) {
    super(config);
    this.rng = new Rng(config.seed ?? W2V_DEFAULTS.seed);
  }

  protected validate(c: ModelConfig) {
    needNumber(c.dim, '차원', 2, 128, true);
    needNumber(c.window, '주변 창', 1, 10, true);
    needNumber(c.negatives, '부정 표본 수', 0, 20, true);
    needNumber(c.learningRate, '학습률', 0, 5);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.dim !== b.dim || a.seed !== b.seed;
  }

  reset() {
    this.W = this.C = undefined;
    this.epoch = 0;
    this.rng = new Rng(this.config.seed ?? W2V_DEFAULTS.seed);
  }

  private get D() {
    return this.config.dim ?? W2V_DEFAULTS.dim;
  }

  private bind(data: Dataset | undefined): WordCorpus {
    const d = data as unknown as WordCorpus;
    if (!d || d.kind !== 'words') throw new EngineError('BAD_INPUT', '낱말 모델은 낱말 데이터가 필요해요. ("낱말로 나누기" 블록)');
    if (this.W && this.data && this.data.vocab.length !== d.vocab.length) throw new EngineError('DIM_MISMATCH', '학습 중에 낱말 사전이 바뀌었어요. 처음부터 다시 실행하세요.');
    if (!this.W) {
      const V = d.vocab.length;
      const D = this.D;
      this.W = new Float64Array(V * D);
      this.C = new Float64Array(V * D);
      for (let i = 0; i < this.W.length; i++) this.W[i] = (this.rng.next() - 0.5) / D;
      // 부정 표본 표: 빈도^0.75
      const p = d.counts.map((c) => Math.pow(c, 0.75));
      const s = p.reduce((a, b) => a + b, 0);
      this.table = [];
      p.forEach((v, i) => {
        for (let k = 0; k < Math.max(1, Math.round((v / s) * 2000)); k++) this.table.push(i);
      });
    }
    this.data = d;
    return d;
  }

  private pairs(d: WordCorpus) {
    const win = this.config.window ?? W2V_DEFAULTS.window;
    const unk = d.vocab.indexOf(UNK);
    const out: [number, number][] = [];
    for (const s of d.sentences)
      for (let i = 0; i < s.length; i++) {
        if (s[i] === unk) continue;
        for (let j = Math.max(0, i - win); j <= Math.min(s.length - 1, i + win); j++) if (j !== i && s[j] !== unk) out.push([s[i], s[j]]);
      }
    return out;
  }

  async step(data: Dataset): Promise<StepInfo> {
    this.alive();
    const d = this.bind(data);
    const W = this.W!;
    const C = this.C!;
    const D = this.D;
    const neg = this.config.negatives ?? W2V_DEFAULTS.negatives;
    const lr = this.config.learningRate ?? W2V_DEFAULTS.learningRate;
    const pairs = this.rng.shuffle(this.pairs(d));
    if (!pairs.length) throw new EngineError('NO_DATA', '함께 나온 낱말 쌍이 없어요. 문장이 더 필요해요.');
    let loss = 0;
    const gw = new Float64Array(D);
    const sig = (z: number) => 1 / (1 + Math.exp(-z));
    for (const [a, b] of pairs) {
      gw.fill(0);
      const wo = a * D;
      for (let k = 0; k <= neg; k++) {
        const t = k === 0 ? b : this.table[this.rng.int(this.table.length)];
        if (k > 0 && t === b) continue;
        const label = k === 0 ? 1 : 0;
        const co = t * D;
        let z = 0;
        for (let q = 0; q < D; q++) z += W[wo + q] * C[co + q];
        const s = sig(z);
        loss += label ? -Math.log(Math.max(s, 1e-12)) : -Math.log(Math.max(1 - s, 1e-12));
        const g = (s - label) * lr;
        for (let q = 0; q < D; q++) {
          gw[q] += g * C[co + q];
          C[co + q] -= g * W[wo + q];
        }
      }
      for (let q = 0; q < D; q++) W[wo + q] -= gw[q];
    }
    this.epoch++;
    const info: StepInfo = { epoch: this.epoch, loss: loss / pairs.length };
    if (!Number.isFinite(info.loss!)) info.diverged = true;
    return info;
  }

  private trained() {
    if (!this.W || !this.data) throw new EngineError('NOT_TRAINED', '낱말 모델을 먼저 학습시키세요.');
    return { W: this.W, d: this.data };
  }

  /** 길이를 1로 맞춘 낱말 벡터 */
  private unit(i: number) {
    const { W } = this.trained();
    const D = this.D;
    const v = Array.from(W.subarray(i * D, (i + 1) * D));
    const n = Math.hypot(...v) || 1;
    return v.map((x) => x / n);
  }

  private idOf(word: string) {
    const { d } = this.trained();
    const i = d.vocab.indexOf(word.trim());
    if (i < 0) throw new EngineError('BAD_INPUT', `'${word}'은(는) 낱말 사전에 없어요.`);
    return i;
  }

  private nearest(q: number[], k: number, exclude: number[]) {
    const { d } = this.trained();
    const n = Math.hypot(...q) || 1;
    const out: { word: string; score: number }[] = [];
    for (let i = 0; i < d.vocab.length; i++) {
      if (exclude.includes(i) || d.vocab[i] === UNK) continue;
      const u = this.unit(i);
      out.push({ word: d.vocab[i], score: u.reduce((s, v, j) => s + (v * q[j]) / n, 0) });
    }
    return out.sort((a, b) => b.score - a.score).slice(0, k);
  }

  /** 코사인 유사도가 가장 큰 낱말 k 개 */
  async similar(word: string, k = 5) {
    const i = this.idOf(word);
    return this.nearest(this.unit(i), k, [i]);
  }

  /** a − b + c 에 가장 가까운 낱말 ("왕 − 남자 + 여자") */
  async analogy(a: string, b: string, c: string, k = 5) {
    const [ia, ib, ic] = [a, b, c].map((w) => this.idOf(w));
    const [va, vb, vc] = [ia, ib, ic].map((i) => this.unit(i));
    return this.nearest(va.map((v, j) => v - vb[j] + vc[j]), k, [ia, ib, ic]);
  }

  /** 두 낱말의 코사인 유사도 */
  async predict(x: number[] | ImageInput | string): Promise<Prediction> {
    if (typeof x !== 'string') throw new EngineError('BAD_INPUT', '낱말 모델에는 낱말을 넣어 주세요.');
    const [top] = await this.similar(x, 1);
    return { value: top?.score ?? 0, label: top?.word };
  }

  async evaluate(): Promise<EvalResult> {
    const { d } = this.trained();
    const l = (await this.measure(d)).loss;
    return { count: d.sentences.length, loss: l } as EvalResult;
  }

  private async measure(d: WordCorpus) {
    const W = this.W!;
    const C = this.C!;
    const D = this.D;
    let loss = 0;
    const ps = this.pairs(d);
    for (const [a, b] of ps) {
      let z = 0;
      for (let q = 0; q < D; q++) z += W[a * D + q] * C[b * D + q];
      loss += -Math.log(Math.max(1 / (1 + Math.exp(-z)), 1e-12));
    }
    return { loss: loss / (ps.length || 1) };
  }

  /** 2D 지도: 길이를 맞춘 벡터의 주성분 2개 (거듭제곱법) */
  private project(): { word: string; x: number; y: number; count: number }[] {
    const { d } = this.trained();
    const V = d.vocab.length;
    const D = this.D;
    const X = Array.from({ length: V }, (_, i) => this.unit(i));
    const mean = Array.from({ length: D }, (_, j) => X.reduce((s, r) => s + r[j], 0) / V);
    const Xc = X.map((r) => r.map((v, j) => v - mean[j]));
    const comps: number[][] = [];
    const rng = new Rng(3);
    for (let c = 0; c < 2; c++) {
      let v = Array.from({ length: D }, () => rng.next() - 0.5);
      for (let it = 0; it < 100; it++) {
        const s = Xc.map((r) => r.reduce((a, x, j) => a + x * v[j], 0));
        const nv = Array.from({ length: D }, (_, j) => Xc.reduce((a, r, i) => a + r[j] * s[i], 0));
        for (const p of comps) {
          const dot = nv.reduce((a, x, j) => a + x * p[j], 0);
          for (let j = 0; j < D; j++) nv[j] -= dot * p[j];
        }
        const n = Math.hypot(...nv) || 1;
        v = nv.map((x) => x / n);
      }
      comps.push(v);
    }
    return d.vocab.map((word, i) => ({
      word,
      x: Xc[i].reduce((a, v, j) => a + v * comps[0][j], 0),
      y: Xc[i].reduce((a, v, j) => a + v * comps[1][j], 0),
      count: d.counts[i],
    }));
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'word2vec' as Inspection['type'], epoch: this.epoch };
    if (!this.W || !this.data) return out;
    const D = this.D;
    out.vocab = this.data.vocab.slice();
    out.embeddings = this.data.vocab.map((_, i) => Array.from(this.W!.subarray(i * D, (i + 1) * D)));
    out.projection = this.project();
    if (req.similarTo) out.similar = await this.similar(req.similarTo, req.k ?? 5);
    return out;
  }
}
