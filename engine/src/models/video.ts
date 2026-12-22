import type * as TF from '@tensorflow/tfjs';
import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { Dataset, EvalResult, InspectRequest, Inspection, ModelConfig, StepInfo } from '../types';
import { needNumber } from './base';
import { layerNorm, makeBlockParams, TfModel, transformerBlock } from './tfbase';

/** v0.7 T21 영상 데이터: frames 장 × size×size 흑백. rows[i].x = 프레임 순서대로 이어 붙인 값 */
export interface VideoDataset {
  kind: 'video';
  name: string;
  width: number;
  height: number;
  frames: number;
  channels: 1;
  classNames: string[];
  rows: { x: Float32Array; y: number }[];
}

/** 작은 네모 하나가 일정한 속도로 곧게 움직이는 영상 (화면 밖으로 나가지 않게 시작점·속도를 고른다) */
export function generateVideoShapes({
  n = 300,
  frames = 8,
  size = 16,
  seed = 1,
  square = 4,
}: {
  n?: number;
  frames?: number;
  size?: number;
  seed?: number;
  square?: number;
} = {}): VideoDataset {
  if (!(n >= 1 && n <= 5000)) throw new EngineError('BAD_CONFIG', '영상 개수는 1~5000 사이여야 해요.');
  if (!(frames >= 2 && frames <= 16)) throw new EngineError('BAD_CONFIG', '프레임 수는 2~16 사이여야 해요.');
  const S = Math.round(size);
  const rng = new Rng(seed);
  const rows: VideoDataset['rows'] = [];
  for (let i = 0; i < n; i++) {
    const x = new Float32Array(frames * S * S);
    let vx = 0;
    let vy = 0;
    let x0 = 0;
    let y0 = 0;
    for (let tries = 0; tries < 100; tries++) {
      vx = rng.int(5) - 2; // −2 ~ 2 픽셀/프레임
      vy = rng.int(5) - 2;
      if (!vx && !vy) continue;
      const lo = (v: number) => Math.max(0, -v * (frames - 1));
      const hi = (v: number) => Math.min(S - square, S - square - v * (frames - 1));
      if (hi(vx) < lo(vx) || hi(vy) < lo(vy)) continue;
      x0 = lo(vx) + rng.int(hi(vx) - lo(vx) + 1);
      y0 = lo(vy) + rng.int(hi(vy) - lo(vy) + 1);
      break;
    }
    for (let f = 0; f < frames; f++) for (let yy = 0; yy < square; yy++) for (let xx = 0; xx < square; xx++) x[f * S * S + (y0 + vy * f + yy) * S + (x0 + vx * f + xx)] = 1;
    rows.push({ x, y: 0 });
  }
  return {
    kind: 'video',
    name: `움직이는 네모 영상 ${n}개 (${S}×${S}, ${frames}프레임)`,
    width: S,
    height: S,
    frames,
    channels: 1,
    classNames: ['영상'],
    rows,
  };
}

/** 시공간 패치 수 = (H/p)·(W/p)·(T/t) */
export function spacetimePatches({ width, height, frames, patch = 4, tpatch = 2 }: { width: number; height: number; frames: number; patch?: number; tpatch?: number }) {
  if (width % patch || height % patch) throw new EngineError('BAD_CONFIG', `패치 크기 ${patch}로 ${width}×${height}를 나누어떨어지게 자를 수 없어요.`);
  if (frames % tpatch) throw new EngineError('BAD_CONFIG', `두께 ${tpatch}로 ${frames}프레임을 나누어떨어지게 자를 수 없어요.`);
  const gx = width / patch;
  const gy = height / patch;
  const gt = frames / tpatch;
  return {
    patchCount: gx * gy * gt,
    grid: [gt, gy, gx] as [number, number, number],
    patchValues: patch * patch * tpatch,
  };
}

/**
 * 움직임 일관성: 프레임마다 밝은 픽셀의 무게중심을 구하고, 이웃 프레임 사이 이동(속도)이 일정한지 본다.
 * (영상, 프레임) 3개씩마다 가속도(속도 변화)가 1.5픽셀 이하면 '이어짐'. 도형이 안 보이는 프레임은 '끊김'. 이어짐 비율.
 */
export function motionScore(videos: ArrayLike<number>[], { width, height, frames }: { width: number; height: number; frames: number }) {
  let ok = 0;
  let all = 0;
  for (const v of videos) {
    const c: ([number, number] | null)[] = [];
    for (let f = 0; f < frames; f++) {
      let s = 0;
      let sx = 0;
      let sy = 0;
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++) {
          const p = v[f * width * height + y * width + x];
          if (p > 0.5) {
            s += p;
            sx += p * x;
            sy += p * y;
          }
        }
      c.push(s >= 2 ? [sx / s, sy / s] : null);
    }
    for (let f = 2; f < frames; f++) {
      all++;
      const [a, b, d] = [c[f - 2], c[f - 1], c[f]];
      if (!a || !b || !d) continue;
      if (Math.hypot(d[0] - 2 * b[0] + a[0], d[1] - 2 * b[1] + a[1]) <= 1.5) ok++;
    }
  }
  return all ? ok / all : 0;
}

export function requireVideo(d: Dataset | undefined, who: string): VideoDataset {
  const v = d as unknown as VideoDataset;
  if (!v || v.kind !== 'video') throw new EngineError('BAD_INPUT', `${who}: 영상 데이터가 필요해요. ("영상 데이터" 블록)`);
  if (!v.rows.length) throw new EngineError('NO_DATA', `${who}: 영상이 하나도 없어요.`);
  return v;
}

/**
 * v0.7 T21 영상 디퓨전 원리판 (Sora 식): 영상을 시공간 패치(기본 4×4 크기, 2프레임 두께 → 16×16×8 이면 64개)로 잘라
 * 트랜스포머(dim = UNITS)가 노이즈 낀 패치들에서 깨끗한 영상을 예측한다.
 * joint: true 면 모든 패치가 서로 보고(프레임 함께), false 면 같은 시간 조각의 패치끼리만 본다(프레임 따로따로) → 시간 조각마다 따로 생성되어 움직임이 끊긴다.
 */
export class VideoDiffusionModel extends TfModel {
  readonly type = 'video_diffusion' as const;
  readonly task = 'generation' as const;
  private meta?: {
    width: number;
    height: number;
    frames: number;
    p: number;
    tp: number;
    grid: [number, number, number];
    N: number;
    P: number;
  };
  private abar: number[] = [];
  private mask?: TF.Tensor;

  protected defaultLr() {
    return 0.002;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.hidden, '유닛 수', 8, 256, true);
    needNumber(c.timesteps, '노이즈 단계', 2, 1000, true);
    needNumber(c.patch, '패치 크기', 1, 16, true);
    needNumber(c.tpatch, '패치 두께', 1, 16, true);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return ['hidden', 'timesteps', 'patch', 'tpatch', 'joint', 'seed'].some((k) => a[k as keyof ModelConfig] !== b[k as keyof ModelConfig]);
  }

  protected resetState() {
    this.meta = undefined;
    this.mask?.dispose();
    this.mask = undefined;
  }

  /** 기본 신경망: 완전연결, 은닉 4×UNITS 2층 (학생 기기에서 20에폭 안에 배운다). denoiser: 'transformer' = 시공간 패치 트랜스포머 (훨씬 오래 학습해야 함, 실험용) */
  private get useMlp() {
    return this.config.denoiser !== 'transformer';
  }

  private get T() {
    return this.config.timesteps ?? 50;
  }

  private bind(data: Dataset | undefined, who: string) {
    const d = requireVideo(data, who);
    if (this.meta) {
      if (this.meta.width !== d.width || this.meta.height !== d.height || this.meta.frames !== d.frames) throw new EngineError('DIM_MISMATCH', '영상 크기가 바뀌었어요. 처음부터 다시 실행하세요.');
      return d;
    }
    const tf = this.tf!;
    const p = this.config.patch ?? 4;
    const tp = this.config.tpatch ?? 2;
    const sp = spacetimePatches({
      width: d.width,
      height: d.height,
      frames: d.frames,
      patch: p,
      tpatch: tp,
    });
    this.meta = {
      width: d.width,
      height: d.height,
      frames: d.frames,
      p,
      tp,
      grid: sp.grid,
      N: sp.patchCount,
      P: sp.patchValues,
    };
    const D = this.config.hidden ?? 64;
    const T = this.T;
    const b0 = 0.1 / T;
    const b1 = 20 / T;
    let a0 = 1;
    this.abar = Array.from({ length: T }, (_, i) => (a0 *= 1 - Math.min(0.999, b0 + ((b1 - b0) * i) / Math.max(1, T - 1))));
    if (this.useMlp) {
      // 프레임 함께: 영상 전체를 한 번에. 프레임 따로: 시간 조각(tpatch 프레임)마다 같은 신경망을 따로 (조각 번호만 알려 줌)
      const G = d.frames / tp;
      const L = this.config.joint === false ? (d.frames / G) * d.width * d.height : d.frames * d.width * d.height;
      const extra = this.config.joint === false ? 8 + G : 8;
      this.param('M1', [L + extra, 4 * D], Math.sqrt(2 / L));
      this.param('m1', [4 * D], 0);
      this.param('M2', [4 * D, 4 * D], Math.sqrt(2 / (4 * D)));
      this.param('m2', [4 * D], 0);
      this.param('M3', [4 * D, L], Math.sqrt(1 / (4 * D)));
      this.param('m3', [L], 0);
    } else {
      this.param('Win', [sp.patchValues, D], Math.sqrt(1 / sp.patchValues));
      this.param('bin', [D], 0);
      this.param('pos', [sp.patchCount, D], 0.1);
      this.param('Wt', [8, D], 0.3);
      for (let i = 0; i < 2; i++) makeBlockParams(this, i, D);
      this.param('lnog', [D], 'ones');
      this.param('lnob', [D], 0);
      this.param('Wout', [D, sp.patchValues], Math.sqrt(1 / D));
      this.param('bout', [sp.patchValues], 0);
    }
    // 프레임 따로: 같은 시간 조각의 패치끼리만 (어텐션에 −1e9 더하기)
    if (this.config.joint === false && !this.useMlp) {
      const [, gy, gx] = sp.grid;
      const per = gy * gx;
      const m = new Float32Array(sp.patchCount * sp.patchCount);
      for (let i = 0; i < sp.patchCount; i++) for (let j = 0; j < sp.patchCount; j++) m[i * sp.patchCount + j] = Math.floor(i / per) === Math.floor(j / per) ? 0 : -1e9;
      this.mask = tf.tensor2d(m, [sp.patchCount, sp.patchCount]);
    }
    return d;
  }

  /** 영상 [B, F·H·W] → 패치 [B, N, P] (시간 조각 → 세로 → 가로 순) */
  private toPatches(x: TF.Tensor2D) {
    const tf = this.tf!;
    const { width: W, height: H, frames: F, p, tp } = this.meta!;
    const B = x.shape[0];
    const r = tf.reshape(x, [B, F / tp, tp, H / p, p, W / p, p]);
    return tf.reshape(tf.transpose(r, [0, 1, 3, 5, 2, 4, 6]), [B, this.meta!.N, this.meta!.P]) as TF.Tensor3D;
  }

  private fromPatches(z: TF.Tensor3D) {
    const tf = this.tf!;
    const { width: W, height: H, frames: F, p, tp } = this.meta!;
    const B = z.shape[0];
    const r = tf.reshape(z, [B, F / tp, H / p, W / p, tp, p, p]);
    return tf.reshape(tf.transpose(r, [0, 1, 4, 2, 5, 3, 6]), [B, F * H * W]) as TF.Tensor2D;
  }

  private timeFeat(t: number[]) {
    const tf = this.tf!;
    const T = this.T;
    const f = new Float32Array(t.length * 8);
    t.forEach((ti, b) => {
      const u = ti / T;
      for (let k = 0; k < 4; k++) {
        f[b * 8 + 2 * k] = Math.sin(u * Math.PI * 2 ** k);
        f[b * 8 + 2 * k + 1] = Math.cos(u * Math.PI * 2 ** k);
      }
    });
    return tf.tensor2d(f, [t.length, 8]);
  }

  /** 노이즈 낀 영상 → 깨끗한 영상 예측 (0~1 범위를 −1~1 로 다룬다) */
  private denoise(xt: TF.Tensor2D, tfeat: TF.Tensor2D) {
    const tf = this.tf!;
    const v = this.vars;
    const { N, P } = this.meta!;
    const B = xt.shape[0];
    const D = this.config.hidden ?? 64;
    if (this.useMlp) {
      const mlp = (z: TF.Tensor2D) => {
        const h1 = tf.relu(tf.add(tf.matMul(z, v.M1 as TF.Tensor2D), v.m1));
        const h2 = tf.relu(tf.add(tf.matMul(h1, v.M2 as TF.Tensor2D), v.m2));
        return tf.tanh(tf.add(tf.matMul(h2, v.M3 as TF.Tensor2D), v.m3)) as TF.Tensor2D;
      };
      if (this.config.joint !== false) return mlp(tf.concat([xt, tfeat], 1) as TF.Tensor2D);
      const G = this.meta!.frames / this.meta!.tp;
      const Ls = xt.shape[1] / G;
      const parts = tf.reshape(xt, [B * G, Ls]);
      const slot = tf.tile(tf.eye(G), [B, 1]);
      const tt = tf.reshape(tf.tile(tf.expandDims(tfeat, 1), [1, G, 1]), [B * G, 8]);
      return tf.reshape(mlp(tf.concat([parts, slot, tt], 1) as TF.Tensor2D), [B, G * Ls]) as TF.Tensor2D;
    }
    const pt = this.toPatches(xt);
    let h = tf.add(tf.reshape(tf.add(tf.matMul(tf.reshape(pt, [B * N, P]), v.Win as TF.Tensor2D), v.bin), [B, N, D]), v.pos) as TF.Tensor3D;
    h = tf.add(h, tf.expandDims(tf.matMul(tfeat, v.Wt as TF.Tensor2D), 1)) as TF.Tensor3D;
    for (let i = 0; i < 2; i++) h = this.mask ? this.maskedBlock(h, i) : transformerBlock(tf, h, v, i, 4, false).x;
    const o = tf.tanh(tf.add(tf.matMul(tf.reshape(layerNorm(tf, h, v.lnog, v.lnob), [B * N, D]) as TF.Tensor2D, v.Wout as TF.Tensor2D), v.bout));
    return this.fromPatches(tf.reshape(o, [B, N, P]) as TF.Tensor3D);
  }

  /** 프레임 따로 모드: 어텐션에 마스크를 더한 트랜스포머 층 */
  private maskedBlock(x: TF.Tensor3D, i: number) {
    const tf = this.tf!;
    const v = this.vars;
    const [B, T, D] = x.shape;
    const H = 4;
    const hd = D / H;
    const xn = layerNorm(tf, x, v[`ln1g${i}`], v[`ln1b${i}`]);
    const proj = (W: TF.Tensor) => tf.transpose(tf.reshape(tf.matMul(tf.reshape(xn, [B * T, D]), W as TF.Tensor2D), [B, T, H, hd]), [0, 2, 1, 3]);
    const s = tf.add(tf.div(tf.matMul(proj(v[`Wq${i}`]), proj(v[`Wk${i}`]), false, true), Math.sqrt(hd)), this.mask!);
    const o = tf.reshape(tf.transpose(tf.matMul(tf.softmax(s, -1), proj(v[`Wv${i}`])), [0, 2, 1, 3]), [B * T, D]);
    const x1 = tf.add(x, tf.reshape(tf.matMul(o, v[`Wo${i}`] as TF.Tensor2D), [B, T, D])) as TF.Tensor3D;
    const h = tf.reshape(layerNorm(tf, x1, v[`ln2g${i}`], v[`ln2b${i}`]), [B * T, D]) as TF.Tensor2D;
    const m = tf.add(tf.matMul(tf.relu(tf.add(tf.matMul(h, v[`W1${i}`] as TF.Tensor2D), v[`b1${i}`])), v[`W2${i}`] as TF.Tensor2D), v[`b2${i}`]);
    return tf.add(x1, tf.reshape(m, [B, T, D])) as TF.Tensor3D;
  }

  async step(data: Dataset): Promise<StepInfo> {
    this.alive();
    await this.ensureTf();
    const d = this.bind(data, '영상 디퓨전');
    const tf = this.tf!;
    const t0 = performance.now();
    const L = d.frames * d.width * d.height;
    const order = this.rng.shuffle(d.rows.map((_, i) => i));
    const bs = this.config.batchSize ?? 16;
    let sum = 0;
    let n = 0;
    for (let s = 0; s < order.length; s += bs) {
      const idx = order.slice(s, s + bs);
      const B = idx.length;
      const buf = new Float32Array(B * L);
      idx.forEach((i, b) => {
        const r = d.rows[i].x;
        for (let k = 0; k < L; k++) buf[b * L + k] = r[k] * 2 - 1;
      });
      const t = idx.map(() => this.rng.int(this.T));
      const x0 = tf.tensor2d(buf, [B, L]);
      const eps = tf.randomNormal([B, L], 0, 1, 'float32', this.rng.int(1e9));
      const sa = tf.tensor2d(
        t.map((i) => Math.sqrt(this.abar[i])),
        [B, 1],
      );
      const sb = tf.tensor2d(
        t.map((i) => Math.sqrt(1 - this.abar[i])),
        [B, 1],
      );
      const xt = tf.add(tf.mul(x0, sa), tf.mul(eps, sb)) as TF.Tensor2D;
      const tfeat = this.timeFeat(t);
      const loss = await this.trainOn(() => tf.mean(tf.square(tf.sub(this.denoise(xt, tfeat), x0))) as TF.Scalar);
      tf.dispose([x0, eps, sa, sb, xt, tfeat]);
      sum += loss * B;
      n += B;
      await new Promise((r) => setTimeout(r, 0));
    }
    this.epoch++;
    return {
      epoch: this.epoch,
      loss: sum / Math.max(1, n),
      ...this.timeInfo(t0),
    };
  }

  /** 순수 노이즈에서 steps 번 되돌려 영상 n 개 (DDIM, 결정적). videos[i] = 프레임 이어 붙인 0~1 값 */
  async sample(n = 4, { steps, seed = 7 }: { steps?: number; seed?: number } = {}) {
    if (!this.meta) throw new EngineError('NOT_TRAINED', '영상 디퓨전 모델을 먼저 학습시키세요.');
    const tf = this.tf!;
    const T = this.T;
    const S = Math.max(1, Math.min(T, steps ?? T));
    const ts = Array.from({ length: S }, (_, i) => Math.round(((T - 1) * (S - 1 - i)) / Math.max(1, S - 1)));
    const t00 = performance.now();
    const L = this.meta.frames * this.meta.width * this.meta.height;
    let x = tf.randomNormal([n, L], 0, 1, 'float32', seed) as TF.Tensor2D;
    for (let k = 0; k < ts.length; k++) {
      const t = ts[k];
      const a = this.abar[t];
      const aPrev = k + 1 < ts.length ? this.abar[ts[k + 1]] : 1;
      const next = tf.tidy(() => {
        const tf_ = this.timeFeat(new Array(n).fill(t));
        const x0 = tf.clipByValue(this.denoise(x, tf_), -1, 1);
        const eps = tf.div(tf.sub(x, tf.mul(x0, Math.sqrt(a))), Math.sqrt(1 - a));
        return tf.add(tf.mul(x0, Math.sqrt(aPrev)), tf.mul(eps, Math.sqrt(1 - aPrev))) as TF.Tensor2D;
      });
      x.dispose();
      x = next;
      await new Promise((r) => setTimeout(r, 0));
    }
    const arr = (await x.array()) as number[][];
    x.dispose();
    const videos = arr.map((v) => v.map((p) => Math.min(1, Math.max(0, (p + 1) / 2))));
    // images = 영상마다 프레임 이어 붙인 값 (화면은 frames 장으로 잘라 넘겨 보며 재생)
    return {
      images: videos,
      videos,
      frames: this.meta.frames,
      width: this.meta.width,
      height: this.meta.height,
      motionScore: motionScore(videos, this.meta),
      ms: performance.now() - t00,
    };
  }

  async predict(): Promise<never> {
    throw new EngineError('BAD_CONFIG', '영상 디퓨전은 예측 대신 "되돌려 만들기" 블록으로 영상을 만들어요.');
  }

  async evaluate(_data?: Dataset, { n = 16, steps }: { n?: number; steps?: number } = {}): Promise<EvalResult & { motionScore: number; patchCount: number }> {
    const s = await this.sample(n, { steps });
    return { count: n, motionScore: s.motionScore, patchCount: this.meta!.N };
  }

  async inspect(_req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'video_diffusion', epoch: this.epoch };
    if (!this.meta) return out;
    out.totalParams = this.totalParams();
    return out;
  }
}
