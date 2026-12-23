import { Rng } from '../core/rng';
import type { Activation } from '../types';

/**
 * 소형 완전연결 신경망 (순수 JS). MLP 모델과 전이학습 분류 머리가 같이 쓴다.
 * 분류: 마지막 층 소프트맥스 + 교차 엔트로피, 회귀: 마지막 층 항등 + MSE.
 */
export interface TrainOptions {
  learningRate: number;
  batchSize: number;
  optimizer: 'sgd' | 'adam';
  l2: number;
}

const act: Record<Activation, (v: number) => number> = {
  relu: (v) => (v > 0 ? v : 0),
  tanh: Math.tanh,
  sigmoid: (v) => 1 / (1 + Math.exp(-v)),
  linear: (v) => v,
};
/** 활성화 값 a 로부터 도함수 (a = f(z)) */
const dact: Record<Activation, (a: number) => number> = {
  relu: (a) => (a > 0 ? 1 : 0),
  tanh: (a) => 1 - a * a,
  sigmoid: (a) => a * (1 - a),
  linear: () => 1,
};

export class Network {
  /** W[l][o*in + i] */
  W: Float64Array[] = [];
  B: Float64Array[] = [];
  private mW: Float64Array[] = [];
  private vW: Float64Array[] = [];
  private mB: Float64Array[] = [];
  private vB: Float64Array[] = [];
  private t = 0;
  private rng: Rng;

  constructor(
    readonly sizes: number[],
    readonly acts: Activation[],
    readonly output: 'softmax' | 'linear',
    seed = 42,
    /** v0.4 잔차(지름길): 크기가 같은 은닉층 사이에서 a[l+1] = a[l] + f(z) */
    readonly shortcut = false,
  ) {
    this.rng = new Rng(seed);
    for (let l = 0; l < sizes.length - 1; l++) {
      const nin = sizes[l];
      const nout = sizes[l + 1];
      const a = l < acts.length ? acts[l] : 'linear';
      // He(ReLU) / Xavier(그 외) 초기화
      const scale = a === 'relu' ? Math.sqrt(2 / nin) : Math.sqrt(1 / nin);
      const w = new Float64Array(nin * nout);
      for (let i = 0; i < w.length; i++) w[i] = this.rng.normal() * scale;
      this.W.push(w);
      this.B.push(new Float64Array(nout));
      this.mW.push(new Float64Array(nin * nout));
      this.vW.push(new Float64Array(nin * nout));
      this.mB.push(new Float64Array(nout));
      this.vB.push(new Float64Array(nout));
    }
  }

  get layers() {
    return this.W.length;
  }

  /** 층 l 에 지름길이 붙는가 (은닉→은닉, 같은 크기) */
  skips(l: number) {
    return this.shortcut && l >= 1 && l < this.layers - 1 && this.sizes[l] === this.sizes[l + 1];
  }

  /** 마지막 1에폭 동안 층별 가중치 기울기 노름의 평균, 처음 학습한 배치(갱신 전)의 노름 */
  epochGradNorms: number[] = [];
  firstGradNorms?: number[];
  private fz: Float64Array[] = [];

  /** 순전파: 층별 출력 (0번 = 입력, 마지막 = 출력 확률/값) */
  forward(x: ArrayLike<number>): Float64Array[] {
    const out: Float64Array[] = [Float64Array.from(x)];
    for (let l = 0; l < this.layers; l++) {
      const nin = this.sizes[l];
      const nout = this.sizes[l + 1];
      const prev = out[l];
      const z = new Float64Array(nout);
      const W = this.W[l];
      for (let o = 0; o < nout; o++) {
        let s = this.B[l][o];
        const off = o * nin;
        for (let i = 0; i < nin; i++) s += W[off + i] * prev[i];
        z[o] = s;
      }
      const last = l === this.layers - 1;
      if (last && this.output === 'softmax') {
        let m = -Infinity;
        for (let o = 0; o < nout; o++) m = Math.max(m, z[o]);
        let sum = 0;
        for (let o = 0; o < nout; o++) sum += z[o] = Math.exp(z[o] - m);
        for (let o = 0; o < nout; o++) z[o] /= sum;
      } else if (!last) {
        const f = act[this.acts[l]];
        for (let o = 0; o < nout; o++) z[o] = f(z[o]);
        this.fz[l] = z;
        if (this.skips(l)) {
          const r = new Float64Array(nout);
          for (let o = 0; o < nout; o++) r[o] = z[o] + prev[o];
          out.push(r);
          continue;
        }
      }
      out.push(z);
    }
    return out;
  }

  /** 데이터 손실 (정규화 항 제외): 분류 = 평균 교차 엔트로피, 회귀 = MSE */
  loss(X: ArrayLike<number>[], Y: number[]): { loss: number; accuracy?: number } {
    let s = 0;
    let correct = 0;
    for (let n = 0; n < X.length; n++) {
      const o = this.forward(X[n])[this.layers];
      if (this.output === 'softmax') {
        s += -Math.log(Math.max(o[Y[n]], 1e-12));
        let b = 0;
        for (let k = 1; k < o.length; k++) if (o[k] > o[b]) b = k;
        if (b === Y[n]) correct++;
      } else s += (o[0] - Y[n]) ** 2;
    }
    const loss = s / (X.length || 1);
    return this.output === 'softmax' ? { loss, accuracy: correct / (X.length || 1) } : { loss };
  }

  /** 1에폭: 섞은 뒤 미니배치마다 역전파 + 가중치 갱신 */
  trainEpoch(X: ArrayLike<number>[], Y: number[], o: TrainOptions) {
    const idx = this.rng.shuffle(X.map((_, i) => i));
    const bs = Math.max(1, Math.min(o.batchSize, X.length));
    const sum = new Float64Array(this.layers);
    let nb = 0;
    for (let s = 0; s < idx.length; s += bs) {
      const g = this.trainBatch(idx.slice(s, s + bs), X, Y, o);
      for (let l = 0; l < g.length; l++) sum[l] += g[l];
      nb++;
    }
    this.epochGradNorms = Array.from(sum, (v) => v / Math.max(1, nb));
  }

  /** 한 배치의 평균 기울기 (갱신 없음) */
  gradients(batch: number[], X: ArrayLike<number>[], Y: number[]) {
    const L = this.layers;
    const gW = this.W.map((w) => new Float64Array(w.length));
    const gB = this.B.map((b) => new Float64Array(b.length));
    for (const n of batch) {
      const a = this.forward(X[n]);
      const fzs = this.fz.slice();
      let carry: Float64Array | undefined;
      // 출력층 오차 δ
      let delta = new Float64Array(this.sizes[L]);
      const out = a[L];
      if (this.output === 'softmax') {
        for (let k = 0; k < out.length; k++) delta[k] = out[k] - (k === Y[n] ? 1 : 0);
      } else delta[0] = 2 * (out[0] - Y[n]);
      // delta = ∂L/∂z[l], gA = ∂L/∂a[l] (지름길이 있으면 a[l] 로 바로 흘러가는 몫을 더함)
      for (let l = L - 1; l >= 0; l--) {
        const nin = this.sizes[l];
        const nout = this.sizes[l + 1];
        const prev = a[l];
        const W = this.W[l];
        for (let k = 0; k < nout; k++) {
          const d = delta[k];
          if (d === 0) continue;
          gB[l][k] += d;
          const off = k * nin;
          for (let i = 0; i < nin; i++) gW[l][off + i] += d * prev[i];
        }
        if (l > 0) {
          const gA = new Float64Array(nin);
          for (let i = 0; i < nin; i++) {
            let s = 0;
            for (let k = 0; k < nout; k++) s += W[k * nin + i] * delta[k];
            gA[i] = s;
          }
          if (this.skips(l)) for (let i = 0; i < nin; i++) gA[i] += carry![i];
          // 층 l-1 의 출력 a[l] 에서 f(z) 로: 지름길이면 그 값은 a[l] 이 아니라 fz
          const df = dact[this.acts[l - 1]];
          const f = this.skips(l - 1) ? fzs[l - 1] : prev;
          const nd = new Float64Array(nin);
          for (let i = 0; i < nin; i++) nd[i] = gA[i] * df(f[i]);
          carry = gA;
          delta = nd;
        }
      }
    }
    const m = batch.length;
    for (let l = 0; l < L; l++) {
      for (let i = 0; i < gW[l].length; i++) gW[l][i] /= m;
      for (let i = 0; i < gB[l].length; i++) gB[l][i] /= m;
    }
    return { gW, gB };
  }

  /** 층별 가중치 기울기 L2 노름 */
  static norms(gW: Float64Array[]) {
    return gW.map((g) => {
      let s = 0;
      for (let i = 0; i < g.length; i++) s += g[i] * g[i];
      return Math.sqrt(s);
    });
  }

  /**
   * v0.9 N33: 입력에 대한 손실 기울기 ∂L/∂x (FGSM 공격, 특징 강조 지도).
   * 분류는 정답 y 의 교차 엔트로피, 회귀는 (출력 − y)².
   */
  inputGradient(x: ArrayLike<number>, y: number): Float64Array {
    const L = this.layers;
    const a = this.forward(x);
    const fzs = this.fz.slice();
    let carry: Float64Array | undefined;
    let delta = new Float64Array(this.sizes[L]);
    const out = a[L];
    if (this.output === 'softmax') for (let k = 0; k < out.length; k++) delta[k] = out[k] - (k === y ? 1 : 0);
    else delta[0] = 2 * (out[0] - y);
    for (let l = L - 1; l >= 0; l--) {
      const nin = this.sizes[l];
      const nout = this.sizes[l + 1];
      const W = this.W[l];
      const gA = new Float64Array(nin);
      for (let i = 0; i < nin; i++) {
        let s = 0;
        for (let k = 0; k < nout; k++) s += W[k * nin + i] * delta[k];
        gA[i] = s;
      }
      if (this.skips(l)) for (let i = 0; i < nin; i++) gA[i] += carry![i];
      if (l === 0) return gA;
      const df = dact[this.acts[l - 1]];
      const f = this.skips(l - 1) ? fzs[l - 1] : a[l];
      const nd = new Float64Array(nin);
      for (let i = 0; i < nin; i++) nd[i] = gA[i] * df(f[i]);
      carry = gA;
      delta = nd;
    }
    return new Float64Array(this.sizes[0]);
  }

  /** v0.9 N33: 바깥에서 만든 기울기(예: 잘라 내고 노이즈를 더한 DP-SGD 기울기)로 한 걸음 */
  applyGradients(gW: Float64Array[], gB: Float64Array[], o: TrainOptions) {
    this.update(gW, gB, o);
  }

  /** v0.9 N33: 가중치 복사·평균 (연합학습) */
  getParams(): { W: Float64Array[]; B: Float64Array[] } {
    return { W: this.W.map((w) => Float64Array.from(w)), B: this.B.map((b) => Float64Array.from(b)) };
  }

  setParams(p: { W: ArrayLike<number>[]; B: ArrayLike<number>[] }) {
    p.W.forEach((w, l) => this.W[l].set(w));
    p.B.forEach((b, l) => this.B[l].set(b));
  }

  private trainBatch(batch: number[], X: ArrayLike<number>[], Y: number[], o: TrainOptions): number[] {
    const { gW, gB } = this.gradients(batch, X, Y);
    const norms = Network.norms(gW);
    if (!this.firstGradNorms) this.firstGradNorms = norms;
    this.update(gW, gB, o);
    return norms;
  }

  private update(gW: Float64Array[], gB: Float64Array[], o: TrainOptions) {
    const L = this.layers;
    const m = 1;
    this.t++;
    const lr = o.learningRate;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const c1 = 1 - Math.pow(b1, this.t);
    const c2 = 1 - Math.pow(b2, this.t);
    const upd = (p: Float64Array, g: Float64Array, mm: Float64Array, vv: Float64Array, l2: number) => {
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] / m + 2 * l2 * p[i];
        if (o.optimizer === 'adam') {
          mm[i] = b1 * mm[i] + (1 - b1) * gi;
          vv[i] = b2 * vv[i] + (1 - b2) * gi * gi;
          p[i] -= (lr * (mm[i] / c1)) / (Math.sqrt(vv[i] / c2) + eps);
        } else p[i] -= lr * gi;
      }
    };
    for (let l = 0; l < L; l++) {
      upd(this.W[l], gW[l], this.mW[l], this.vW[l], o.l2);
      upd(this.B[l], gB[l], this.mB[l], this.vB[l], 0);
    }
  }

  /** weights[층][출력뉴런][입력뉴런] */
  weights(): number[][][] {
    return this.W.map((w, l) => {
      const nin = this.sizes[l];
      return Array.from({ length: this.sizes[l + 1] }, (_, o) => Array.from(w.subarray(o * nin, (o + 1) * nin)));
    });
  }

  biases(): number[][] {
    return this.B.map((b) => Array.from(b));
  }

  isFinite(): boolean {
    return this.W.every((w) => w.every(Number.isFinite));
  }
}
