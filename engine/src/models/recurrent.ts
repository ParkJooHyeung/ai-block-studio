import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { encode, decode, END, type SequenceDataset } from '../data/sequence';
import { buildEval } from '../eval/metrics';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo, TabularDataset } from '../types';
import { BaseModel, needNumber } from './base';
import { validateTraining } from './mlp';

const sig = (z: number) => 1 / (1 + Math.exp(-z));
const argmax = (a: ArrayLike<number>) => {
  let b = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i;
  return b;
};

interface Params {
  Wx: Float64Array; // [G*H x V]  (G = 1 rnn, 4 lstm: i f o g)
  Wh: Float64Array; // [G*H x H]
  b: Float64Array; //  [G*H]
  Wy: Float64Array; // [O x H]
  by: Float64Array; // [O]
}

interface Trace {
  h: Float64Array[]; // h[t+1] = t 시점 이후 은닉 (h[0] = 0)
  c: Float64Array[];
  gates: { i: Float64Array; f: Float64Array; o: Float64Array; g: Float64Array }[];
  probs: Float64Array[]; // 출력 확률 (next: 매 시점, classify: 마지막만)
}

export const RECURRENT_DEFAULTS = { hidden: 32, learningRate: 0.01, batchSize: 16, clip: 5, seed: 42 };

/**
 * N18 순환 모델 (T9 RNN, T10 LSTM). 순수 JS 화이트박스: 입력은 글자 원-핫, 시간 역전파(BPTT) 전체.
 * - task 'next': 매 시점 다음 글자 예측, 손실 = 글자별 교차엔트로피 평균
 * - task 'classify': 마지막 은닉 상태로 클래스 예측
 * Adam, 기본 학습률 0.01, 배치 16 순서, 기울기 전체 노름 5로 자르기. step() 한 번 = 1에폭.
 * LSTM 망각 게이트 편향은 1로 시작한다 (처음엔 기억을 지우지 않게).
 */
export class RecurrentModel extends BaseModel {
  readonly type: 'rnn' | 'lstm';
  private p?: Params;
  private m?: Params;
  private v?: Params;
  private t = 0;
  private data?: SequenceDataset;
  private rng: Rng;

  constructor(type: 'rnn' | 'lstm', config: ModelConfig = {}) {
    super(config);
    this.type = type;
    this.rng = new Rng(config.seed ?? RECURRENT_DEFAULTS.seed);
  }

  protected validate(c: ModelConfig) {
    needNumber(c.hidden, '은닉 크기', 1, 256, true);
    validateTraining(c);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.hidden !== b.hidden || a.seed !== b.seed;
  }

  get task() {
    return this.data?.task === 'next' ? ('classification' as const) : ('classification' as const);
  }

  private get G() {
    return this.type === 'lstm' ? 4 : 1;
  }
  private get H() {
    return this.config.hidden ?? RECURRENT_DEFAULTS.hidden;
  }

  reset() {
    this.p = this.m = this.v = undefined;
    this.t = 0;
    this.epoch = 0;
    this.rng = new Rng(this.config.seed ?? RECURRENT_DEFAULTS.seed);
  }

  private zeros(V: number, O: number): Params {
    const GH = this.G * this.H;
    return { Wx: new Float64Array(GH * V), Wh: new Float64Array(GH * this.H), b: new Float64Array(GH), Wy: new Float64Array(O * this.H), by: new Float64Array(O) };
  }

  private outSize(d: SequenceDataset) {
    return d.task === 'next' ? d.vocab.length : (d.classNames?.length ?? Math.max(...(d.labels ?? [0])) + 1);
  }

  private bind(data: Dataset | undefined, who: string): SequenceDataset {
    const d = data as SequenceDataset;
    if (!d || d.kind !== 'sequence') throw new EngineError('BAD_INPUT', `${who}: 순환 모델은 글자·순서 데이터가 필요해요. ("문장 불러오기" 블록)`);
    if (!d.sequences?.length) throw new EngineError('NO_DATA', `${who}: 순서가 하나도 없어요.`);
    if (d.task === 'classify' && (!d.labels || d.labels.length !== d.sequences.length))
      throw new EngineError('BAD_INPUT', `${who}: 순서마다 정답이 있어야 해요.`);
    const V = d.vocab.length;
    const O = this.outSize(d);
    if (this.p) {
      if (this.p.Wx.length !== this.G * this.H * V || this.p.by.length !== O || this.data?.task !== d.task)
        throw new EngineError('DIM_MISMATCH', '학습 중에 글자 사전이나 과제가 바뀌었어요. 처음부터 다시 실행하세요.');
    } else {
      const p = this.zeros(V, O);
      const sx = Math.sqrt(1 / this.H);
      for (const k of ['Wx', 'Wh', 'Wy'] as const) for (let i = 0; i < p[k].length; i++) p[k][i] = this.rng.normal() * sx;
      if (this.type === 'lstm') for (let j = this.H; j < 2 * this.H; j++) p.b[j] = 1;
      this.p = p;
      this.m = this.zeros(V, O);
      this.v = this.zeros(V, O);
    }
    this.data = d;
    return d;
  }

  /** 순전파. outAll: 매 시점 출력 확률을 낼지 */
  private forward(seq: number[], outAll: boolean): Trace {
    const { Wx, Wh, b, Wy, by } = this.p!;
    const H = this.H;
    const G = this.G;
    const V = Wx.length / (G * H);
    const O = by.length;
    const tr: Trace = { h: [new Float64Array(H)], c: [new Float64Array(H)], gates: [], probs: [] };
    for (let t = 0; t < seq.length; t++) {
      const x = seq[t];
      const hp = tr.h[t];
      const z = new Float64Array(G * H);
      for (let r = 0; r < G * H; r++) {
        let s = b[r] + Wx[r * V + x];
        const off = r * H;
        for (let k = 0; k < H; k++) s += Wh[off + k] * hp[k];
        z[r] = s;
      }
      const h = new Float64Array(H);
      if (G === 1) {
        for (let k = 0; k < H; k++) h[k] = Math.tanh(z[k]);
        tr.c.push(h);
      } else {
        const i = new Float64Array(H), f = new Float64Array(H), o = new Float64Array(H), g = new Float64Array(H), c = new Float64Array(H);
        const cp = tr.c[t];
        for (let k = 0; k < H; k++) {
          i[k] = sig(z[k]);
          f[k] = sig(z[H + k]);
          o[k] = sig(z[2 * H + k]);
          g[k] = Math.tanh(z[3 * H + k]);
          c[k] = f[k] * cp[k] + i[k] * g[k];
          h[k] = o[k] * Math.tanh(c[k]);
        }
        tr.c.push(c);
        tr.gates.push({ i, f, o, g });
      }
      tr.h.push(h);
      if (outAll || t === seq.length - 1) {
        const y = new Float64Array(O);
        let mx = -Infinity;
        for (let q = 0; q < O; q++) {
          let s = by[q];
          const off = q * H;
          for (let k = 0; k < H; k++) s += Wy[off + k] * h[k];
          y[q] = s;
          if (s > mx) mx = s;
        }
        let sum = 0;
        for (let q = 0; q < O; q++) sum += y[q] = Math.exp(y[q] - mx);
        for (let q = 0; q < O; q++) y[q] /= sum;
        tr.probs.push(y);
      }
    }
    return tr;
  }

  /** 한 순서의 손실과 기울기 누적. 반환: [손실 합, 맞힌 수, 예측 수] */
  private backward(seq: number[], label: number | undefined, gr: Params, rec?: number[]): [number, number, number] {
    const next = label === undefined && !rec;
    const inp = label === undefined && !rec ? seq.slice(0, -1) : seq;
    const tr = this.forward(inp, next);
    const { Wh, Wy } = this.p!;
    const H = this.H;
    const G = this.G;
    const V = this.p!.Wx.length / (G * H);
    const O = this.p!.by.length;
    let loss = 0;
    let correct = 0;
    const T = inp.length;
    const dys: (Float64Array | undefined)[] = new Array(T);
    const target = (t: number) => (next ? seq[t + 1] : label!);
    for (let t = 0; t < T; t++) {
      if (!next && t !== T - 1) continue;
      const pr = tr.probs[next ? t : 0];
      const y = rec && label === undefined ? argmax(pr) : target(t);
      loss += -Math.log(Math.max(pr[y], 1e-12));
      let bst = 0;
      for (let q = 1; q < O; q++) if (pr[q] > pr[bst]) bst = q;
      if (bst === y) correct++;
      const dy = Float64Array.from(pr);
      dy[y] -= 1;
      dys[t] = dy;
    }
    const count = next ? T : 1;
    let dhNext = new Float64Array(H);
    let dcNext = new Float64Array(H);
    for (let t = T - 1; t >= 0; t--) {
      const h = tr.h[t + 1];
      const hp = tr.h[t];
      const dh = Float64Array.from(dhNext);
      const dy = dys[t];
      if (dy) {
        for (let q = 0; q < O; q++) {
          const d = dy[q];
          gr.by[q] += d;
          const off = q * H;
          for (let k = 0; k < H; k++) {
            gr.Wy[off + k] += d * h[k];
            dh[k] += Wy[off + k] * d;
          }
        }
      }
      const dz = new Float64Array(G * H);
      if (G === 1) {
        for (let k = 0; k < H; k++) dz[k] = dh[k] * (1 - h[k] * h[k]);
      } else {
        const { i, f, o, g } = tr.gates[t];
        const c = tr.c[t + 1];
        const cp = tr.c[t];
        const dc = new Float64Array(H);
        for (let k = 0; k < H; k++) {
          const tc = Math.tanh(c[k]);
          dc[k] = dcNext[k] + dh[k] * o[k] * (1 - tc * tc);
          dz[k] = dc[k] * g[k] * i[k] * (1 - i[k]);
          dz[H + k] = dc[k] * cp[k] * f[k] * (1 - f[k]);
          dz[2 * H + k] = dh[k] * tc * o[k] * (1 - o[k]);
          dz[3 * H + k] = dc[k] * i[k] * (1 - g[k] * g[k]);
          dc[k] *= f[k];
        }
        dcNext = dc;
      }
      if (rec) {
        // t 시점 입력이 손실에 주는 영향 = 그 시점 (게이트) 입력 쪽 기울기 크기
        let nn = 0;
        for (let r = 0; r < G * H; r++) nn += dz[r] * dz[r];
        rec[t] = Math.sqrt(nn);
      }
      const x = inp[t];
      const nd = new Float64Array(H);
      for (let r = 0; r < G * H; r++) {
        const d = dz[r];
        if (d === 0) continue;
        gr.b[r] += d;
        gr.Wx[r * V + x] += d;
        const off = r * H;
        for (let k = 0; k < H; k++) {
          gr.Wh[off + k] += d * hp[k];
          nd[k] += Wh[off + k] * d;
        }
      }
      dhNext = nd;
    }
    return [loss, correct, count];
  }

  private update(gr: Params, count: number) {
    const lr = this.config.learningRate ?? RECURRENT_DEFAULTS.learningRate;
    const keys = ['Wx', 'Wh', 'b', 'Wy', 'by'] as const;
    let norm = 0;
    for (const k of keys) for (let i = 0; i < gr[k].length; i++) norm += (gr[k][i] /= count) ** 2;
    norm = Math.sqrt(norm);
    const scale = norm > RECURRENT_DEFAULTS.clip ? RECURRENT_DEFAULTS.clip / norm : 1;
    this.t++;
    const sgd = this.config.optimizer === 'sgd';
    const b1 = 0.9, b2 = 0.999, c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    for (const k of keys) {
      const P = this.p![k], M = this.m![k], Vv = this.v![k], g = gr[k];
      for (let i = 0; i < P.length; i++) {
        const gi = g[i] * scale;
        if (sgd) P[i] -= lr * gi;
        else {
          M[i] = b1 * M[i] + (1 - b1) * gi;
          Vv[i] = b2 * Vv[i] + (1 - b2) * gi * gi;
          P[i] -= (lr * (M[i] / c1)) / (Math.sqrt(Vv[i] / c2) + 1e-8);
        }
      }
    }
  }

  private measure(d: SequenceDataset) {
    let loss = 0, correct = 0, count = 0;
    d.sequences.forEach((s, n) => {
      const next = d.task === 'next';
      const inp = next ? s.slice(0, -1) : s;
      if (!inp.length) return;
      const tr = this.forward(inp, next);
      const targets = next ? s.slice(1) : [d.labels![n]];
      targets.forEach((y, t) => {
        const pr = tr.probs[t];
        loss += -Math.log(Math.max(pr[y], 1e-12));
        let bst = 0;
        for (let q = 1; q < pr.length; q++) if (pr[q] > pr[bst]) bst = q;
        if (bst === y) correct++;
        count++;
      });
    });
    return { loss: loss / (count || 1), accuracy: correct / (count || 1) };
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const d = this.bind(data, this.type === 'lstm' ? 'LSTM' : 'RNN');
    const order = this.rng.shuffle(d.sequences.map((_, i) => i));
    const bs = Math.max(1, this.config.batchSize ?? RECURRENT_DEFAULTS.batchSize);
    const V = d.vocab.length, O = this.outSize(d);
    for (let s = 0; s < order.length; s += bs) {
      const gr = this.zeros(V, O);
      let cnt = 0;
      for (const n of order.slice(s, s + bs)) {
        const seq = d.sequences[n];
        if (d.task === 'next' && seq.length < 2) continue;
        cnt += this.backward(seq, d.task === 'classify' ? d.labels![n] : undefined, gr)[2];
      }
      if (cnt) this.update(gr, cnt);
    }
    this.epoch++;
    const m = this.measure(d);
    const info: StepInfo = { epoch: this.epoch, loss: m.loss, accuracy: m.accuracy };
    if (!Number.isFinite(m.loss)) info.diverged = true;
    if (opts.validation) {
      const v = this.measure(this.bind(opts.validation, '검증'));
      info.valLoss = v.loss;
      info.valAccuracy = v.accuracy;
    }
    return info;
  }

  private trained() {
    if (!this.p || !this.data) throw new EngineError('NOT_TRAINED', '순환 모델을 먼저 학습시키세요.');
    return this.data;
  }

  private toIds(x: number[] | string): number[] {
    const d = this.trained();
    const ids = typeof x === 'string' ? encode(d, x) : x;
    if (!ids.length) throw new EngineError('BAD_INPUT', '글자를 하나 이상 넣어야 해요.');
    for (const i of ids) if (!Number.isInteger(i) || i < 0 || i >= d.vocab.length) throw new EngineError('BAD_INPUT', '글자 번호가 사전 범위를 벗어났어요.');
    return ids;
  }

  /** 분류: 순서의 클래스. 다음 글자: 마지막 다음에 올 글자 확률 */
  async predict(x: number[] | ImageInput | string): Promise<Prediction> {
    const d = this.trained();
    if (typeof x === 'object' && !Array.isArray(x)) throw new EngineError('BAD_INPUT', '순환 모델은 사진을 받을 수 없어요.');
    const ids = this.toIds(x as number[] | string);
    const pr = Array.from(this.forward(ids, false).probs[0]);
    let b = 0;
    for (let q = 1; q < pr.length; q++) if (pr[q] > pr[b]) b = q;
    return { value: b, probs: pr, label: d.task === 'next' ? d.vocab[b] : d.classNames?.[b] };
  }

  /** "다음 글자 [N]개 만들기": 시작 글자에 이어 n 글자를 뽑는다. temperature 0 이면 항상 가장 높은 글자. END 가 나오면 멈춤 */
  async generate(prompt: string, n: number, opts: { temperature?: number; seed?: number; stopAtEnd?: boolean } = {}): Promise<string> {
    const d = this.trained();
    if (d.task !== 'next') throw new EngineError('BAD_CONFIG', '글자 만들기는 다음 글자 맞히기로 학습한 모델에서만 돼요.');
    const ids = prompt ? this.toIds(prompt) : [0];
    const rng = new Rng(opts.seed ?? 7);
    const temp = opts.temperature ?? 0.8;
    const out: number[] = [];
    const seq = ids.slice();
    for (let k = 0; k < Math.min(500, Math.max(0, Math.round(n))); k++) {
      const pr = this.forward(seq, false).probs[0];
      let pick = 0;
      if (temp <= 0) for (let q = 1; q < pr.length; q++) pick = pr[q] > pr[pick] ? q : pick;
      else {
        const w = Array.from(pr, (p) => Math.pow(Math.max(p, 1e-12), 1 / temp));
        let r = rng.next() * w.reduce((a, b) => a + b, 0);
        while (pick < w.length - 1 && (r -= w[pick]) > 0) pick++;
      }
      if ((opts.stopAtEnd ?? true) && d.vocab[pick] === END) break;
      out.push(pick);
      seq.push(pick);
    }
    return decode(d, out);
  }

  /** 분류 과제는 길이별 정확도를 groups 에 담는다 (T10 거리별 비교) */
  async evaluate(data: Dataset): Promise<EvalResult & { loss: number; byDistance?: { distance: number; count: number; accuracy: number }[] }> {
    this.trained();
    const d = this.bind(data, '평가');
    const m = this.measure(d);
    if (d.task === 'next') return { count: d.sequences.reduce((s, q) => s + q.length - 1, 0), accuracy: m.accuracy, loss: m.loss };
    const preds = d.sequences.map((s) => {
      const pr = this.forward(s, false).probs[0];
      let b = 0;
      for (let q = 1; q < pr.length; q++) if (pr[q] > pr[b]) b = q;
      return { value: b, probs: Array.from(pr) };
    });
    const table: TabularDataset = {
      kind: 'table', name: d.name, features: [], label: '정답', task: 'classification', classNames: d.classNames,
      rows: d.sequences.map((s, i) => ({ x: [], y: d.labels![i], group: `길이 ${s.length}` })),
    };
    const ev = buildEval(table, preds, 'classification');
    ev.mistakes = ev.mistakes?.map((q) => ({ ...q, x: d.sequences[q.index!] }));
    // 거리별 정확도 (distances 가 없으면 길이)
    const dist = d.distances ?? d.sequences.map((s) => s.length);
    const by = new Map<number, { count: number; correct: number }>();
    dist.forEach((k, i) => {
      const e = by.get(k) ?? { count: 0, correct: 0 };
      e.count++;
      if (preds[i].value === d.labels![i]) e.correct++;
      by.set(k, e);
    });
    const byDistance = [...by.entries()].sort((a, b) => a[0] - b[0]).map(([distance, e]) => ({ distance, count: e.count, accuracy: e.correct / e.count }));
    return { ...ev, loss: m.loss, byDistance };
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: this.type as Inspection['type'], epoch: this.epoch };
    if (!this.p || !this.data) {
      out.architecture = [0, this.H, 0];
      return out;
    }
    const V = this.data.vocab.length;
    const O = this.p.by.length;
    out.architecture = [V, this.H, O];
    out.totalParams = this.p.Wx.length + this.p.Wh.length + this.p.b.length + this.p.Wy.length + this.p.by.length;
    out.vocab = this.data.vocab.slice();
    out.classNames = this.data.classNames;
    if (req.statesFor !== undefined) {
      const ids = this.toIds(req.statesFor);
      const tr = this.forward(ids, false);
      out.states = tr.h.slice(1).map((h) => Array.from(h));
      if (this.type === 'lstm') {
        out.cells = undefined;
        out.memory = tr.c.slice(1).map((c) => Array.from(c));
        out.gates = tr.gates.map((g) => ({ input: Array.from(g.i), forget: Array.from(g.f), output: Array.from(g.o) }));
      }
      out.nextProbs = Array.from(tr.probs[0]);
      // 시간을 거슬러 가는 기울기 크기: 마지막 시점 손실이 t 시점 입력까지 전하는 기울기 ‖∂L/∂z_t‖ (z = 그 시점 순환 층 입력합).
      // 정답이 있으면(classify) 그 정답, 없으면 모델이 고른 답 기준. RNN 은 멀수록 빠르게 0 에 가까워진다
      const rec: number[] = new Array(ids.length).fill(0);
      this.backward(ids, req.labelFor, this.zeros(V, O), rec);
      out.gradThroughTime = rec;
    }
    return out;
  }
}
