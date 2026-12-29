import { Rng } from '../core/rng';
import { EngineError } from '../core/errors';
import type { Row, TabularDataset } from '../types';

/**
 * v0.9.7 초등용 (E1~E12): 그린 그림·소리 예시 분류기, 노이즈→그림 시뮬레이션, 그림 카드 데이터 3종.
 * 모두 브라우저 안에서만 계산한다. 그림·소리 값은 어디로도 보내지 않는다 (fetch 없음).
 */

// ───────────────────────── 그림 → 숫자 ─────────────────────────

export type Point = [number, number];
export type SketchInput = { strokes: Point[][] } | { data: ArrayLike<number>; width: number; height: number; channels?: 1 | 4 };

/**
 * 그린 그림을 size×size(기본 16) 회색 그림(0~1)으로 바꾼다.
 * 그린 부분만 잘라 가운데에 맞추므로, 화면 어디에 얼마나 크게 그렸는지는 상관없다.
 * strokes: 손가락·마우스 좌표 목록. data: 캔버스 getImageData (RGBA, 흰 바탕에 어두운 선) 또는 1채널(1 = 잉크).
 */
export function sketchToVector(input: SketchInput, size = 16): Float32Array {
  const S = Math.max(8, Math.min(32, Math.round(size)));
  const big = 64;
  const ink = new Float32Array(big * big);
  if ('strokes' in input) {
    const pts = input.strokes.flat();
    if (!pts.length) return new Float32Array(S * S);
    const [x0, y0, x1, y1] = bbox(pts);
    const scale = (big - 12) / Math.max(x1 - x0, y1 - y0, 1e-6);
    const ox = (big - (x1 - x0) * scale) / 2, oy = (big - (y1 - y0) * scale) / 2;
    const map = (p: Point): Point => [(p[0] - x0) * scale + ox, (p[1] - y0) * scale + oy];
    for (const st of input.strokes) {
      if (st.length === 1) dot(ink, big, map(st[0]), 3);
      for (let i = 1; i < st.length; i++) line(ink, big, map(st[i - 1]), map(st[i]), 3);
    }
  } else {
    const { data, width: W, height: H } = input;
    const ch = input.channels ?? (data.length === W * H * 4 ? 4 : 1);
    const v = (x: number, y: number) => {
      const i = (y * W + x) * ch;
      if (ch === 1) return Number(data[i]) > 1 ? Number(data[i]) / 255 : Number(data[i]);
      const a = Number(data[i + 3]) / 255;
      const lum = (0.299 * Number(data[i]) + 0.587 * Number(data[i + 1]) + 0.114 * Number(data[i + 2])) / 255;
      return a * (1 - lum);
    };
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (v(x, y) > 0.2) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    if (x1 < 0) return new Float32Array(S * S);
    const side = Math.max(x1 - x0 + 1, y1 - y0 + 1);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const inner = big - 12;
    for (let y = 0; y < big; y++) for (let x = 0; x < big; x++) {
      const sx = Math.round(cx + ((x - big / 2) / inner) * side), sy = Math.round(cy + ((y - big / 2) / inner) * side);
      if (sx >= 0 && sy >= 0 && sx < W && sy < H) ink[y * big + x] = v(sx, sy);
    }
  }
  // 64 → S 평균 줄이기 (선이 얇아도 사라지지 않게 최대값을 조금 섞는다)
  const out = new Float32Array(S * S);
  const f = big / S;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    let s = 0, m = 0, c = 0;
    for (let yy = Math.floor(y * f); yy < Math.floor((y + 1) * f); yy++) for (let xx = Math.floor(x * f); xx < Math.floor((x + 1) * f); xx++) { const p = ink[yy * big + xx]; s += p; m = Math.max(m, p); c++; }
    out[y * S + x] = Math.min(1, 0.5 * (s / c) + 0.5 * m);
  }
  return out;
}

function bbox(p: Point[]): [number, number, number, number] {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const [x, y] of p) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
  return [x0, y0, x1, y1];
}
function dot(img: Float32Array, S: number, [cx, cy]: Point, r: number) {
  for (let y = Math.floor(cy - r); y <= Math.ceil(cy + r); y++) for (let x = Math.floor(cx - r); x <= Math.ceil(cx + r); x++)
    if (x >= 0 && y >= 0 && x < S && y < S && (x - cx) ** 2 + (y - cy) ** 2 <= r * r) img[y * S + x] = 1;
}
function line(img: Float32Array, S: number, a: Point, b: Point, r: number) {
  const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1])));
  for (let i = 0; i <= n; i++) dot(img, S, [a[0] + ((b[0] - a[0]) * i) / n, a[1] + ((b[1] - a[1]) * i) / n], r);
}

// ───────────────────────── 예시로 배우는 분류기 ─────────────────────────

export interface ExamplePrediction {
  label: string;
  /** 클래스별 표 (가까운 예시 중 몇 개가 그 클래스인지 비율, 합 1) */
  votes: Record<string, number>;
  /** 가장 가까운 예시 번호들 (가까운 순) — "이 그림이랑 닮았어" 보여 주기 */
  nearest: number[];
  /** 0~1: 가장 많은 표의 비율 (캐릭터가 확신하는지) */
  confidence: number;
}

/**
 * 초등 E2·E3·E4·E8·E12 의 "예시로 배우기": 예시를 넣자마자 바로 맞힐 수 있는 가까운 이웃 분류기.
 * 학습 시간이 없고(넣기만 하면 끝), 예시를 빼거나 고치면 곧바로 결과가 바뀐다.
 * 특징마다 크기가 다르면(소리) 넣은 예시 기준으로 표준화해서 잰다.
 */
export class ExampleClassifier {
  readonly examples: { x: number[]; label: string }[] = [];
  constructor(private opts: { k?: number; standardize?: boolean } = {}) {}

  add(x: ArrayLike<number>, label: string): number {
    if (this.examples.length && x.length !== this.examples[0].x.length) throw new EngineError('DIM_MISMATCH', '예시의 크기가 앞의 예시와 달라요.');
    this.examples.push({ x: Array.from(x), label: String(label) });
    this.stats = undefined;
    return this.examples.length - 1;
  }
  remove(i: number) { this.examples.splice(i, 1); this.stats = undefined; }
  relabel(i: number, label: string) { this.examples[i].label = label; }
  clear() { this.examples.length = 0; this.stats = undefined; }
  get labels(): string[] { return [...new Set(this.examples.map((e) => e.label))]; }
  /** 클래스별 예시 수 (캐릭터 가방) */
  counts(): Record<string, number> { const c: Record<string, number> = {}; for (const e of this.examples) c[e.label] = (c[e.label] ?? 0) + 1; return c; }

  private stats?: { mean: number[]; std: number[] };
  private norm(x: ArrayLike<number>): number[] {
    if (!this.opts.standardize || this.examples.length < 2) return Array.from(x);
    if (!this.stats) {
      const d = this.examples[0].x.length, n = this.examples.length;
      const mean = new Array(d).fill(0), std = new Array(d).fill(0);
      for (const e of this.examples) e.x.forEach((v, j) => (mean[j] += v / n));
      for (const e of this.examples) e.x.forEach((v, j) => (std[j] += (v - mean[j]) ** 2 / n));
      this.stats = { mean, std: std.map((s) => Math.sqrt(s) || 1) };
    }
    const { mean, std } = this.stats;
    return Array.from(x, (v, j) => (v - mean[j]) / std[j]);
  }

  /** k 기본: 가장 적은 클래스의 예시가 3개 이상이면 3, 아니면 1 */
  private kFor(pool: number): number {
    if (this.opts.k) return Math.min(this.opts.k, pool);
    const least = Math.min(...Object.values(this.counts()));
    return Math.min(least >= 3 ? 3 : 1, pool);
  }

  predict(x: ArrayLike<number>, skip = -1): ExamplePrediction {
    if (this.examples.length - (skip >= 0 ? 1 : 0) < 1) throw new EngineError('NO_DATA', '먼저 예시를 넣어 주세요.');
    const q = this.norm(x);
    const ds = this.examples.map((e, i) => ({ i, d: i === skip ? Infinity : dist(q, this.norm(e.x)) })).sort((a, b) => a.d - b.d);
    const k = this.kFor(this.examples.length - (skip >= 0 ? 1 : 0));
    const near = ds.slice(0, k);
    const votes: Record<string, number> = {};
    for (const l of this.labels) votes[l] = 0;
    // 표가 같으면 더 가까운 쪽 (가중치 1/(1+거리) 를 아주 조금 더함)
    for (const n of near) votes[this.examples[n.i].label] += 1 / k + 1e-6 / (1 + n.d);
    let label = near[0] ? this.examples[near[0].i].label : '';
    for (const l of Object.keys(votes)) if (votes[l] > votes[label]) label = l;
    const conf = Math.min(1, votes[label]);
    for (const l of Object.keys(votes)) votes[l] = Math.round(votes[l] * 1000) / 1000;
    return { label, votes, nearest: near.map((n) => n.i), confidence: Math.round(conf * 1000) / 1000 };
  }

  /** 새 예시 묶음으로 채점: "10개 중 8개", 틀린 것 목록 (E4 헷갈린 그림) */
  score(tests: { x: ArrayLike<number>; label: string }[]) {
    const wrong: { index: number; label: string; predicted: string }[] = [];
    tests.forEach((t, i) => { const p = this.predict(t.x).label; if (p !== t.label) wrong.push({ index: i, label: t.label, predicted: p }); });
    return { correct: tests.length - wrong.length, total: tests.length, wrong };
  }

  /** 따로 시험 그림이 없을 때: 예시 하나씩 빼고 나머지로 맞혀 보기 (E3 예시를 더 주면?) */
  selfCheck() {
    const wrong: { index: number; label: string; predicted: string }[] = [];
    this.examples.forEach((e, i) => { const p = this.predict(e.x, i).label; if (p !== e.label) wrong.push({ index: i, label: e.label, predicted: p }); });
    return { correct: this.examples.length - wrong.length, total: this.examples.length, wrong };
  }
}

function dist(a: number[], b: number[]) {
  let s = 0;
  for (let j = 0; j < a.length; j++) s += (a[j] - b[j]) ** 2;
  return Math.sqrt(s);
}

// ───────────────────────── 소리 → 숫자 ─────────────────────────

export const SOUND_FEATURES = [
  ...Array.from({ length: 12 }, (_, i) => `대역${i + 1}`),
  '소리 크기', '높낮이 중심', '쉬쉬한 정도(영점 교차)', '갑자기 큰 정도', '울림 길이',
];

/**
 * 마이크로 받은 소리(Float32, −1~1) → 17개 숫자.
 * 12개 주파수 대역 세기(로그, 0~8kHz), 크기, 스펙트럼 중심, 영점 교차율, 최대/평균 비, 소리가 이어진 비율.
 * 손뼉은 짧고 갑자기 크며 대역이 넓고, 휘파람은 길고 한 높이(1~3kHz)에 몰린다.
 */
export function soundFeatures(samples: ArrayLike<number>, sampleRate = 16000): number[] {
  const N = samples.length;
  if (N < 256) throw new EngineError('BAD_INPUT', '소리가 너무 짧아요. 조금 더 길게 들려주세요.');
  const frame = 512, hop = 256;
  const bands = new Array(12).fill(0);
  const edges = Array.from({ length: 13 }, (_, i) => Math.round(((200 * Math.pow(40, i / 12)) / sampleRate) * frame)); // 200Hz~8kHz 로그 간격
  let frames = 0, cNum = 0, cDen = 0;
  const env: number[] = [];
  const win = Array.from({ length: frame }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (frame - 1)));
  for (let s = 0; s + frame <= N; s += hop) {
    const re = new Float64Array(frame), im = new Float64Array(frame);
    let e = 0;
    for (let i = 0; i < frame; i++) { const v = Number(samples[s + i]); re[i] = v * win[i]; e += v * v; }
    env.push(Math.sqrt(e / frame));
    fft(re, im);
    for (let b = 0; b < 12; b++) {
      let p = 0;
      for (let k = Math.max(1, edges[b]); k < Math.min(frame / 2, Math.max(edges[b + 1], edges[b] + 1)); k++) p += re[k] * re[k] + im[k] * im[k];
      bands[b] += p;
    }
    for (let k = 1; k < frame / 2; k++) { const p = re[k] * re[k] + im[k] * im[k]; cNum += p * k; cDen += p; }
    frames++;
  }
  let zc = 0, sq = 0, peak = 0;
  for (let i = 0; i < N; i++) { const v = Number(samples[i]); sq += v * v; peak = Math.max(peak, Math.abs(v)); if (i && (v >= 0) !== (Number(samples[i - 1]) >= 0)) zc++; }
  const rms = Math.sqrt(sq / N);
  const maxEnv = Math.max(...env, 1e-9);
  const sustain = env.filter((v) => v > 0.25 * maxEnv).length / env.length;
  const total = bands.reduce((a, b) => a + b, 0) + 1e-12;
  return [
    ...bands.map((b) => Math.log10(1e-6 + b / total)),
    Math.log10(1e-6 + rms),
    ((cNum / (cDen + 1e-12)) * sampleRate) / frame / 1000, // kHz
    zc / N,
    Math.log10(1e-6 + peak / (rms + 1e-9)),
    sustain,
  ].map((v) => Math.round(v * 10000) / 10000);
}

function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const ur = re[i + j], ui = im[i + j];
        const vr = re[i + j + len / 2] * cr - im[i + j + len / 2] * ci, vi = re[i + j + len / 2] * ci + im[i + j + len / 2] * cr;
        re[i + j] = ur + vr; im[i + j] = ui + vi; re[i + j + len / 2] = ur - vr; im[i + j + len / 2] = ui - vi;
        [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
      }
    }
  }
}

export type SoundKind = 'clap' | 'whistle' | 'quiet';
export const SOUND_NAMES: Record<SoundKind, string> = { clap: '손뼉', whistle: '휘파람', quiet: '조용함' };

/** E8 예시 소리 (마이크가 없거나 교사 시연용). 시드가 같으면 같은 소리 */
export function synthSound(kind: SoundKind, o: { seed?: number; sampleRate?: number; seconds?: number } = {}): Float32Array {
  const sr = o.sampleRate ?? 16000, n = Math.round(sr * (o.seconds ?? 0.6));
  const rng = new Rng(o.seed ?? 1);
  const out = new Float32Array(n);
  const bg = 0.003 + rng.next() * 0.004;
  if (kind === 'clap') {
    const at = Math.floor(n * (0.1 + rng.next() * 0.3)), decay = sr * (0.015 + rng.next() * 0.02), amp = 0.5 + rng.next() * 0.4;
    let lp = 0;
    for (let i = 0; i < n; i++) {
      const t = i - at;
      const e = t < 0 ? 0 : Math.exp(-t / decay);
      const w = rng.normal();
      lp = 0.6 * lp + 0.4 * w; // 살짝 낮은 소리 섞기
      out[i] = amp * e * (0.6 * w + 0.4 * lp) + bg * rng.normal();
    }
  } else if (kind === 'whistle') {
    const f0 = 1200 + rng.next() * 1600, vib = 3 + rng.next() * 4, depth = 15 + rng.next() * 40, amp = 0.2 + rng.next() * 0.3;
    const on = Math.floor(n * 0.05 * rng.next()), off = n - Math.floor(n * 0.1 * rng.next());
    let ph = 0;
    for (let i = 0; i < n; i++) {
      const f = f0 + depth * Math.sin((2 * Math.PI * vib * i) / sr);
      ph += (2 * Math.PI * f) / sr;
      const e = i < on || i > off ? 0 : Math.min(1, (i - on) / (sr * 0.03), (off - i) / (sr * 0.03));
      out[i] = amp * e * (Math.sin(ph) + 0.08 * Math.sin(2 * ph)) + 0.02 * amp * rng.normal() + bg * rng.normal();
    }
  } else for (let i = 0; i < n; i++) out[i] = bg * rng.normal();
  return out;
}

// ───────────────────────── E10 노이즈 → 그림 ─────────────────────────

export type PictureName = 'heart' | 'star' | 'smile' | 'house';
export const PICTURE_NAMES: Record<PictureName, string> = { heart: '하트', star: '별', smile: '웃는 얼굴', house: '집' };

/** E10 개념 시뮬레이션용 바탕 그림 (size×size 회색, 1 = 잉크) */
export function picture(name: PictureName, size = 24): Float32Array {
  const S = size, img = new Float32Array(S * S);
  const set = (x: number, y: number) => { if (x >= 0 && y >= 0 && x < S && y < S) img[y * S + x] = 1; };
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const u = (x + 0.5) / S * 2 - 1, v = (y + 0.5) / S * 2 - 1; // −1~1, v 아래로 +
    let on = false;
    if (name === 'heart') { const X = u * 1.25, Y = -v * 1.25 + 0.25; on = (X * X + Y * Y - 1) ** 3 - X * X * Y * Y * Y <= 0; }
    else if (name === 'star') { const r = Math.hypot(u, v), a = Math.atan2(v, u) + Math.PI / 2; const k = Math.cos((2 * Math.PI) / 10) / Math.cos(((a % ((2 * Math.PI) / 5)) + (2 * Math.PI) / 5) % ((2 * Math.PI) / 5) - Math.PI / 5); on = r <= 0.85 * (0.45 + 0.55 * Math.max(0, (k - 0.81) / 0.19)); }
    else if (name === 'smile') { const r = Math.hypot(u, v); on = Math.abs(r - 0.8) < 0.09 || Math.hypot(u + 0.3, v + 0.25) < 0.12 || Math.hypot(u - 0.3, v + 0.25) < 0.12 || (Math.abs(Math.hypot(u, v + 0.05) - 0.45) < 0.08 && v > 0.12); }
    else if (name === 'house') { on = (v > -0.05 && v < 0.85 && Math.abs(u) < 0.6 && !(Math.abs(u) < 0.52 && v > 0.03 && v < 0.77)) || (v <= -0.05 && v > -0.85 && Math.abs(u) < 0.75 * (v + 0.85) / 0.8 && Math.abs(u) > 0.75 * (v + 0.85) / 0.8 - 0.16) || (v > -0.05 && v <= 0.03 && Math.abs(u) < 0.6) || (Math.abs(u) < 0.14 && v > 0.4 && v < 0.85); }
    if (on) set(x, y);
  }
  return img;
}

/**
 * 노이즈가 한 단계씩 그림이 되는 모습 (디퓨전의 개념 시뮬레이션, 학습 없음).
 * frames[0] = 완전한 노이즈, frames[steps] = 그림. 중간은 x_t = √ā·그림 + √(1−ā)·노이즈, ā 는 코사인 일정.
 * "AI 는 노이즈를 조금씩 지우는 법을 배웠다"를 보여 주는 그림이며, 실제 모델이 그린 것이 아니다.
 */
export function noiseToPicture(target: ArrayLike<number> | PictureName, o: { steps?: number; seed?: number; size?: number } = {}): { frames: Float32Array[]; size: number; noiseLeft: number[] } {
  const base = typeof target === 'string' ? picture(target, o.size ?? 24) : Float32Array.from(target);
  const size = Math.round(Math.sqrt(base.length));
  if (size * size !== base.length) throw new EngineError('BAD_INPUT', '그림은 정사각형이어야 해요.');
  const steps = Math.max(2, Math.min(50, Math.round(o.steps ?? 10)));
  const rng = new Rng(o.seed ?? 7);
  const noise = Float32Array.from({ length: base.length }, () => rng.normal());
  const frames: Float32Array[] = [], noiseLeft: number[] = [];
  for (let t = 0; t <= steps; t++) {
    const abar = Math.sin(((t / steps) * Math.PI) / 2) ** 2; // 0 → 1
    const a = Math.sqrt(abar), b = Math.sqrt(1 - abar);
    frames.push(Float32Array.from(base, (p, i) => Math.min(1, Math.max(0, a * p + b * (0.5 + 0.35 * noise[i])))));
    noiseLeft.push(Math.round(b * 1000) / 1000);
  }
  return { frames, size, noiseLeft };
}

// ───────────────────────── 그림 카드 데이터 3종 ─────────────────────────

export interface Card {
  /** 카드에 그릴 것 */
  label: string;
  /** 화면이 그릴 색 (#rrggbb) */
  color: string;
  /** 0~1 크기 (카드 안 그림 크기) */
  size: number;
  /** shape_doodles 만: 손으로 그린 듯한 선 (0~1 좌표) */
  strokes?: Point[][];
}
export interface CardSet {
  kind: CardKind;
  dataset: TabularDataset;
  cards: Card[];
}
export type CardKind = 'fruit_grape_cards' | 'shape_doodles' | 'apple_cards';
export const CARD_KINDS: CardKind[] = ['fruit_grape_cards', 'shape_doodles', 'apple_cards'];

/**
 * 초등 그림 카드 (시드 고정).
 * - fruit_grape_cards (예비, 콘텐츠 E1 은 fruit_cards.json 을 쓴다): 사과·바나나·포도. 특징 = 빨간 정도, 길쭉한 정도, 알갱이 수. 규칙(길쭉하면 바나나…)과 학습을 비교
 * - shape_doodles (E2~E4): 손으로 그린 듯한 동그라미·세모·네모 선. 일부(약 10%)는 일부러 헷갈리게(덜 닫힌 동그라미, 둥근 네모)
 * - apple_cards (E9): 빨간 사과·초록 사과·초록 공. greenShare 로 초록 사과 비율을 정한다 (기본 0 = 빨간 사과만 배운 로봇)
 */
export function generateCards(kind: CardKind, o: { n?: number; seed?: number; greenShare?: number } = {}): CardSet {
  const rng = new Rng(o.seed ?? { fruit_grape_cards: 31, shape_doodles: 32, apple_cards: 33 }[kind]);
  const n = Math.round(o.n ?? { fruit_grape_cards: 30, shape_doodles: 90, apple_cards: 24 }[kind]);
  if (!(n >= 3 && n <= 500)) throw new EngineError('BAD_CONFIG', '카드 수는 3~500 사이여야 해요.');
  const rows: Row[] = [], cards: Card[] = [];
  const hex = (r: number, g: number, b: number) => '#' + [r, g, b].map((v) => Math.round(Math.min(255, Math.max(0, v))).toString(16).padStart(2, '0')).join('');
  if (kind === 'fruit_grape_cards') {
    const names = ['사과', '바나나', '포도'];
    for (let i = 0; i < n; i++) {
      const y = i % 3;
      const red = [0.85, 0.1, 0.45][y] + rng.normal() * 0.08, long = [0.15, 0.85, 0.3][y] + rng.normal() * 0.08, grains = y === 2 ? 8 + rng.int(10) : 1;
      rows.push({ x: [r2(clamp(red, 0, 1)), r2(clamp(long, 0, 1)), grains], y });
      cards.push({ label: names[y], color: y === 0 ? hex(200 + 40 * rng.next(), 30 + 30 * rng.next(), 40) : y === 1 ? hex(240, 200 + 30 * rng.next(), 60) : hex(110 + 40 * rng.next(), 50, 140 + 40 * rng.next()), size: r2(0.6 + rng.next() * 0.3) });
    }
    return { kind, dataset: { kind: 'table', name: '과일 카드', features: ['빨간 정도', '길쭉한 정도', '알갱이 수'], label: '과일', task: 'classification', classNames: names, rows }, cards };
  }
  if (kind === 'shape_doodles') {
    const names = ['동그라미', '세모', '네모'];
    for (let i = 0; i < n; i++) {
      const y = i % 3;
      const tricky = rng.next() < 0.1;
      const strokes = [doodle(y, rng, tricky)];
      const v = sketchToVector({ strokes }, 16);
      rows.push({ x: Array.from(v, r2), y, ...(tricky ? { group: '헷갈림' } : { group: '보통' }) });
      cards.push({ label: names[y], color: '#333333', size: 1, strokes });
    }
    return { kind, dataset: { kind: 'table', name: '손으로 그린 도형', features: Array.from({ length: 256 }, (_, i) => `p${i}`), label: '모양', task: 'classification', classNames: names, rows }, cards };
  }
  // apple_cards: 0 사과, 1 초록 공. 빨간 사과만 배우면 "빨가면 사과"로 배워서, 초록 사과를 공이라고 한다
  const names = ['사과', '공'];
  const green = clamp(o.greenShare ?? 0, 0, 1);
  for (let i = 0; i < n; i++) {
    const isApple = i % 2 === 0;
    const isGreen = isApple && rng.next() < green;
    const redness = isApple ? (isGreen ? 0.1 + rng.next() * 0.15 : 0.8 + rng.next() * 0.15) : 0.05 + rng.next() * 0.15;
    const round = isApple ? 0.7 + rng.next() * 0.15 : 0.92 + rng.next() * 0.08;
    const size = isApple ? 0.55 + rng.next() * 0.25 : 0.5 + rng.next() * 0.35;
    rows.push({ x: [r2(redness), r2(round), r2(size)], y: isApple ? 0 : 1, group: isApple ? (isGreen ? '초록 사과' : '빨간 사과') : '초록 공' });
    cards.push({ label: isApple ? (isGreen ? '초록 사과' : '빨간 사과') : '초록 공', color: isApple && !isGreen ? hex(210, 40 + 30 * rng.next(), 40) : hex(110 + 30 * rng.next(), 190, 70), size: r2(size) });
  }
  return { kind, dataset: { kind: 'table', name: green ? '사과 카드 (초록 섞임)' : '사과 카드 (빨간 사과만)', features: ['빨간 정도', '동그란 정도', '크기'], label: '무엇', task: 'classification', classNames: names, rows }, cards };
}

/** E9 시험용: 초록 사과만 모은 카드 (빨간 사과만 배운 로봇이 틀리는 것 보기) */
export function greenAppleTest(n = 6, seed = 34): CardSet {
  const s = generateCards('apple_cards', { n: n * 2, seed, greenShare: 1 });
  const keep = s.dataset.rows.map((r, i) => (r.y === 0 ? i : -1)).filter((i) => i >= 0);
  return { kind: 'apple_cards', dataset: { ...s.dataset, name: '초록 사과 시험 카드', rows: keep.map((i) => s.dataset.rows[i]) }, cards: keep.map((i) => s.cards[i]) };
}

function doodle(kind: number, rng: Rng, tricky: boolean): Point[] {
  const pts: Point[] = [];
  const cx = 0.5 + rng.normal() * 0.03, cy = 0.5 + rng.normal() * 0.03, r = 0.3 + rng.next() * 0.12;
  const wob = () => rng.normal() * 0.015;
  if (kind === 0) {
    const gap = tricky ? 0.6 + rng.next() * 0.5 : rng.next() * 0.25; // 덜 닫힌 동그라미
    const sq = 0.85 + rng.next() * 0.3; // 찌그러짐
    const a0 = rng.next() * Math.PI * 2;
    for (let t = 0; t <= 40; t++) { const a = a0 + (t / 40) * (Math.PI * 2 - gap); pts.push([cx + r * Math.cos(a) + wob(), cy + r * sq * Math.sin(a) + wob()]); }
    return pts;
  }
  const corners: Point[] = kind === 1
    ? [0, 1, 2].map((k) => { const a = -Math.PI / 2 + (k * 2 * Math.PI) / 3 + rng.normal() * 0.1; return [cx + r * Math.cos(a), cy + r * Math.sin(a)] as Point; })
    : [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => [cx + a * r * 0.8 + rng.normal() * 0.02, cy + b * r * 0.8 + rng.normal() * 0.02] as Point);
  const round = kind === 2 && tricky ? 0.35 : 0; // 둥근 네모
  const m = corners.length;
  for (let k = 0; k <= m; k++) {
    const a = corners[k % m], b = corners[(k + 1) % m];
    for (let t = 0; t < 10; t++) {
      const s = t / 10;
      let p: Point = [a[0] + (b[0] - a[0]) * s + wob(), a[1] + (b[1] - a[1]) * s + wob()];
      if (round) { const d = Math.hypot(p[0] - cx, p[1] - cy) || 1; const R = r * 0.8 * 1.15; p = [p[0] + (cx + ((p[0] - cx) / d) * R - p[0]) * round * Math.min(1, 1.6 * Math.min(s, 1 - s) + 0.2), p[1] + (cy + ((p[1] - cy) / d) * R - p[1]) * round * Math.min(1, 1.6 * Math.min(s, 1 - s) + 0.2)]; }
      if (k < m || t === 0) pts.push(p);
    }
  }
  return pts.slice(0, tricky && kind === 1 ? pts.length - 6 : pts.length);
}

const r2 = (v: number) => Math.round(v * 100) / 100;
const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));
