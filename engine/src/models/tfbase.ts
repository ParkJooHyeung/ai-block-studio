import type * as TF from '@tensorflow/tfjs';
import { Rng } from '../core/rng';
import type { ModelConfig } from '../types';
import { BaseModel } from './base';
import { getTf } from './cnn';

/**
 * v0.5 TF.js 모델 공통 (seq2seq, transformer, vit, unet, gan, vae, diffusion ...).
 * 변수를 이름으로 직접 들고, 손실 함수를 tf.variableGrads 로 미분해 Adam 으로 갱신한다.
 * 기울기 전체 노름을 clip 으로 자른다.
 */
let varCounter = 0;

export abstract class TfModel extends BaseModel {
  protected tf?: typeof TF;
  protected vars: Record<string, TF.Variable> = {};
  protected opt?: TF.Optimizer;
  protected rng: Rng;
  protected clip = 5;
  private optSig?: string;

  constructor(config: ModelConfig = {}) {
    super(config);
    this.rng = new Rng(config.seed ?? 42);
  }

  protected abstract defaultLr(): number;

  protected async ensureTf() {
    this.tf ??= await getTf();
    return this.tf;
  }

  /** 변수 만들기: scale = 표준편차 (0 이면 0, 'ones' 면 1) */
  param(name: string, shape: number[], scale?: number | 'ones') {
    const tf = this.tf!;
    const size = shape.reduce((a, b) => a * b, 1);
    const buf = new Float32Array(size);
    if (scale === 'ones') buf.fill(1);
    else {
      const s = typeof scale === 'number' ? scale : Math.sqrt(2 / (shape[0] + shape[shape.length - 1]));
      if (s !== 0) for (let i = 0; i < size; i++) buf[i] = this.rng.normal() * s;
    }
    this.vars[name] = tf.variable(tf.tensor(buf, shape), true, `${this.type}_${name}_${++varCounter}`);
    return this.vars[name];
  }

  /** 변수 전부를 이름 → {shape, 값(base64 float32)} 로 (미리 학습한 체크포인트 만들기용) */
  async exportVars(): Promise<Record<string, { shape: number[]; b64: string }>> {
    const out: Record<string, { shape: number[]; b64: string }> = {};
    for (const [k, v] of Object.entries(this.vars)) {
      const u8 = new Uint8Array(((await v.data()) as Float32Array).slice().buffer);
      let s = '';
      for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode(...u8.subarray(i, i + 0x8000));
      out[k] = { shape: v.shape.slice(), b64: btoa(s) };
    }
    return out;
  }

  /** exportVars 결과를 지금 변수에 덮어쓰기 (이름·모양이 같아야 함) */
  protected loadVars(w: Record<string, { shape: number[]; b64: string }>) {
    const tf = this.tf!;
    for (const [k, v] of Object.entries(this.vars)) {
      const e = w[k];
      if (!e || e.shape.join() !== v.shape.join()) throw new Error(`체크포인트에 ${k} (${v.shape.join('×')}) 가 없거나 모양이 달라요.`);
      const s = atob(e.b64);
      const u8 = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
      v.assign(tf.tensor(new Float32Array(u8.buffer), e.shape));
    }
  }

  protected optimizer() {
    const lr = this.config.learningRate ?? this.defaultLr();
    if (!this.opt) this.opt = this.tf!.train.adam(lr);
    else (this.opt as unknown as { learningRate: number }).learningRate = lr;
    return this.opt;
  }

  /** 한 배치 학습: 손실 값(숫자)을 돌려준다 */
  protected async trainOn(lossFn: () => TF.Scalar, vars?: TF.Variable[], opt?: TF.Optimizer): Promise<number> {
    const tf = this.tf!;
    const list = vars ?? Object.values(this.vars);
    const { value, grads } = tf.variableGrads(lossFn, list);
    const names = Object.keys(grads);
    const gl = names.map((n) => grads[n]);
    const clipped = tf.tidy(() => {
      const norm = tf.sqrt(tf.addN(gl.map((g) => tf.sum(tf.square(g)))));
      const f = tf.minimum(tf.scalar(1), tf.div(tf.scalar(this.clip), tf.add(norm, 1e-6)));
      const out: Record<string, TF.Tensor> = {};
      names.forEach((n, i) => (out[n] = tf.mul(gl[i], f)));
      return out;
    }) as Record<string, TF.Tensor>;
    if (!opt) {
      // TF.js Adam 은 변수의 "순서"로 모멘트를 기억한다. 학습할 변수 묶음이 바뀌면(얼리기·LoRA·분류 머리) 새로 만든다
      const sig = names.join('|');
      if (this.optSig !== undefined && this.optSig !== sig) {
        this.opt?.dispose();
        this.opt = undefined;
      }
      this.optSig = sig;
    }
    (opt ?? this.optimizer()).applyGradients(clipped as TF.NamedTensorMap);
    const v = (await value.data())[0];
    tf.dispose([value, ...gl, ...Object.values(clipped)]);
    return v;
  }

  protected timeInfo(t0: number) {
    return { ms: performance.now() - t0, backend: this.tf!.getBackend() };
  }

  totalParams() {
    return Object.values(this.vars).reduce((s, v) => s + v.size, 0) + this.layerModels().reduce((s, m) => s + m.countParams(), 0);
  }

  /** tf.layers 로 만든 하위 모델 (unet, gan 등) */
  protected layerModels(): TF.LayersModel[] {
    return [];
  }

  protected weightsOf(m: TF.LayersModel) {
    return m.trainableWeights.map((w) => (w as unknown as { val: TF.Variable }).val);
  }

  reset() {
    Object.values(this.vars).forEach((v) => v.dispose());
    this.vars = {};
    this.layerModels().forEach((m) => m.dispose());
    this.opt?.dispose();
    this.opt = undefined;
    this.optSig = undefined;
    this.epoch = 0;
    this.rng = new Rng(this.config.seed ?? 42);
    this.resetState();
  }

  protected resetState() {}

  dispose() {
    this.reset();
    super.dispose();
  }
}

// ===================== 트랜스포머 조각 (N19) =====================

export function layerNorm(tf: typeof TF, x: TF.Tensor, g: TF.Tensor, b: TF.Tensor) {
  const { mean, variance } = tf.moments(x, -1, true);
  return tf.add(tf.mul(tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, 1e-5))), g), b);
}

/**
 * 멀티헤드 셀프 어텐션. x [B, T, D] → out [B, T, D], att [B, H, T, T].
 * causal 이면 앞 글자만 본다 (GPT). keyMask [B, T] (1 = 볼 수 있음) 는 빈칸 가리기.
 */
export function selfAttention(
  tf: typeof TF,
  x: TF.Tensor3D,
  p: { Wq: TF.Tensor; Wk: TF.Tensor; Wv: TF.Tensor; Wo: TF.Tensor },
  heads: number,
  causal: boolean,
) {
  const [B, T, D] = x.shape;
  const hd = D / heads;
  const proj = (W: TF.Tensor) => tf.transpose(tf.reshape(tf.matMul(tf.reshape(x, [B * T, D]), W as TF.Tensor2D), [B, T, heads, hd]), [0, 2, 1, 3]) as TF.Tensor4D;
  const q = proj(p.Wq);
  const k = proj(p.Wk);
  const v = proj(p.Wv);
  let s = tf.div(tf.matMul(q, k, false, true), Math.sqrt(hd)) as TF.Tensor4D;
  if (causal) {
    const m = tf.linalg.bandPart(tf.ones([T, T]), -1, 0);
    s = tf.add(s, tf.mul(tf.sub(1, m), -1e9)) as TF.Tensor4D;
  }
  const att = tf.softmax(s, -1) as TF.Tensor4D;
  const o = tf.reshape(tf.transpose(tf.matMul(att, v), [0, 2, 1, 3]), [B * T, D]);
  return { out: tf.reshape(tf.matMul(o, p.Wo as TF.Tensor2D), [B, T, D]) as TF.Tensor3D, att };
}

/** 트랜스포머 층 (사전 정규화): x + 어텐션(LN(x)), 그다음 x + MLP(LN(x)) */
export function transformerBlock(tf: typeof TF, x: TF.Tensor3D, v: Record<string, TF.Tensor>, i: number, heads: number, causal: boolean) {
  const [B, T, D] = x.shape;
  const a = selfAttention(tf, layerNorm(tf, x, v[`ln1g${i}`], v[`ln1b${i}`]) as TF.Tensor3D, { Wq: v[`Wq${i}`], Wk: v[`Wk${i}`], Wv: v[`Wv${i}`], Wo: v[`Wo${i}`] }, heads, causal);
  const x1 = tf.add(x, a.out) as TF.Tensor3D;
  const h = tf.reshape(layerNorm(tf, x1, v[`ln2g${i}`], v[`ln2b${i}`]), [B * T, D]) as TF.Tensor2D;
  const m = tf.add(tf.matMul(tf.relu(tf.add(tf.matMul(h, v[`W1${i}`] as TF.Tensor2D), v[`b1${i}`])), v[`W2${i}`] as TF.Tensor2D), v[`b2${i}`]);
  return { x: tf.add(x1, tf.reshape(m, [B, T, D])) as TF.Tensor3D, att: a.att };
}

/** 트랜스포머 층 i 의 변수 만들기 */
export function makeBlockParams(m: { param: (n: string, s: number[], sc?: number | 'ones') => unknown }, i: number, D: number) {
  const s = Math.sqrt(1 / D);
  m.param(`ln1g${i}`, [D], 'ones');
  m.param(`ln1b${i}`, [D], 0);
  for (const k of ['Wq', 'Wk', 'Wv', 'Wo']) m.param(`${k}${i}`, [D, D], s);
  m.param(`ln2g${i}`, [D], 'ones');
  m.param(`ln2b${i}`, [D], 0);
  m.param(`W1${i}`, [D, 4 * D], s);
  m.param(`b1${i}`, [4 * D], 0);
  m.param(`W2${i}`, [4 * D, D], Math.sqrt(1 / (4 * D)));
  m.param(`b2${i}`, [D], 0);
}
