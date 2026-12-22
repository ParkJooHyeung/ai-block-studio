/**
 * 모델 역사 트랙(v0.4)용 가짜 엔진. 실제 엔진에 v0.4 함수가 들어오기 전까지 화면 개발·자동 테스트용으로 쓴다.
 * 합성 데이터(손글씨풍 숫자, 도형, 기억 과제)는 여기서 직접 만들고, cnn·yolo·rnn·lstm 은 TF.js 로 학습한다.
 * rnn·lstm 의 은닉 상태와 게이트 값은 학습된 가중치로 JS 에서 직접 다시 계산해 보여 준다(화이트박스).
 */
import * as tf from '@tensorflow/tfjs';
import type {
  Box, Dataset, EvalResult, ImageInput, Inspection, InspectRequest, LayerBlock, ModelConfig, ModelHandle, ModelType,
  PixelDataset, PixelRow, Prediction, SequenceDataset, StepInfo, FitOptions, TabularDataset,
} from './types';

// ---------- 난수 ----------
export function rng(seed = 1) {
  let a = seed >>> 0 || 1;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const shuffleIdx = (n: number, r: () => number) => {
  const a = [...Array(n).keys()];
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
};

// ---------- 손글씨풍 숫자 (28×28) ----------
/** 숫자별 획(0~1 좌표의 꺾은선). 사람 손글씨 대신 모양을 흔들어 만든다 */
const DIGIT_STROKES: number[][][][] = [
  [[[0.5, 0], [0.82, 0.15], [0.9, 0.5], [0.8, 0.85], [0.5, 1], [0.2, 0.85], [0.1, 0.5], [0.18, 0.15], [0.5, 0]]],
  [[[0.35, 0.18], [0.55, 0], [0.55, 1]]],
  [[[0.12, 0.22], [0.35, 0.02], [0.7, 0.02], [0.85, 0.25], [0.7, 0.55], [0.12, 1], [0.9, 1]]],
  [[[0.12, 0.08], [0.75, 0.05], [0.42, 0.42], [0.8, 0.58], [0.82, 0.85], [0.5, 1], [0.12, 0.9]]],
  [[[0.7, 1], [0.7, 0], [0.08, 0.68], [0.95, 0.68]]],
  [[[0.85, 0.02], [0.2, 0.02], [0.15, 0.45], [0.6, 0.4], [0.88, 0.65], [0.7, 0.98], [0.12, 0.92]]],
  [[[0.78, 0.05], [0.35, 0.25], [0.15, 0.65], [0.3, 0.97], [0.7, 0.97], [0.85, 0.7], [0.6, 0.5], [0.18, 0.62]]],
  [[[0.1, 0.03], [0.9, 0.03], [0.45, 1]], [[0.3, 0.5], [0.75, 0.5]]],
  [[[0.5, 0.48], [0.2, 0.3], [0.25, 0.05], [0.75, 0.05], [0.8, 0.3], [0.5, 0.48], [0.15, 0.7], [0.3, 0.98], [0.7, 0.98], [0.85, 0.7], [0.5, 0.48]]],
  [[[0.82, 0.38], [0.5, 0.52], [0.18, 0.35], [0.3, 0.03], [0.7, 0.03], [0.82, 0.38], [0.75, 0.98]]],
];

function segDist(px: number, py: number, ax: number, ay: number, bx: number, by: number) {
  const dx = bx - ax, dy = by - ay;
  const l2 = dx * dx + dy * dy || 1e-9;
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / l2));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function drawDigit(d: number, r: () => number, size = 28): Float32Array {
  const img = new Float32Array(size * size);
  const rot = (r() - 0.5) * 0.4, shear = (r() - 0.5) * 0.4;
  const sx = 0.75 + r() * 0.35, sy = 0.85 + r() * 0.2;
  const box = size * 0.68; // MNIST 처럼 가운데 20×20 안쪽
  const thick = 1.1 + r() * 1.3;
  const cos = Math.cos(rot), sin = Math.sin(rot);
  const segs: number[][] = [];
  for (const stroke of DIGIT_STROKES[d]) {
    const pts = stroke.map(([x, y]) => {
      const jx = x + (r() - 0.5) * 0.12, jy = y + (r() - 0.5) * 0.1;
      let u = (jx - 0.5) * sx, v = (jy - 0.5) * sy;
      u += shear * v;
      const ru = u * cos - v * sin, rv = u * sin + v * cos;
      return [size / 2 + ru * box, size / 2 + rv * box];
    });
    for (let i = 0; i + 1 < pts.length; i++) segs.push([...pts[i], ...pts[i + 1]]);
  }
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    let m = 1e9;
    for (const s of segs) m = Math.min(m, segDist(x + 0.5, y + 0.5, s[0], s[1], s[2], s[3]));
    const v = Math.max(0, Math.min(1, (thick + 0.6 - m) / 1.2));
    img[y * size + x] = v;
  }
  return img;
}

export function makeDigits(n: number, seed = 7): PixelDataset {
  const r = rng(seed);
  const rows: PixelRow[] = [];
  for (let i = 0; i < n; i++) { const y = i % 10; rows.push({ x: drawDigit(y, r), y }); }
  const order = shuffleIdx(n, r);
  return { kind: 'pixels', name: '손글씨 숫자', width: 28, height: 28, channels: 1, classNames: [...'0123456789'], rows: order.map((i) => rows[i]) };
}

/** 그림 내용을 상하좌우로 최대 px 만큼 무작위로 밀기 */
export function shiftPixels(ds: PixelDataset, px: number, seed = 3): PixelDataset {
  const r = rng(seed);
  const { width: W, height: H, channels: C } = ds;
  const rows = ds.rows.map((row) => {
    const dx = Math.round((r() * 2 - 1) * px), dy = Math.round((r() * 2 - 1) * px);
    const out = new Float32Array(W * H * C);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const sx = x - dx, sy = y - dy;
      if (sx < 0 || sy < 0 || sx >= W || sy >= H) continue;
      for (let c = 0; c < C; c++) out[(y * W + x) * C + c] = row.x[(sy * W + sx) * C + c];
    }
    return { ...row, x: out };
  });
  return { ...ds, name: `${ds.name} (±${px}px 밀림)`, rows };
}

// ---------- 도형 ----------
const SHAPES = ['원', '네모', '세모'];
function inShape(kind: number, x: number, y: number, cx: number, cy: number, s: number) {
  const dx = x - cx, dy = y - cy, h = s / 2;
  if (kind === 0) return dx * dx + dy * dy <= h * h;
  if (kind === 1) return Math.abs(dx) <= h * 0.85 && Math.abs(dy) <= h * 0.85;
  // 세모: 위 꼭짓점
  const top = cy - h, bot = cy + h * 0.8;
  if (y < top || y > bot) return false;
  const t = (y - top) / (bot - top);
  return Math.abs(dx) <= t * h;
}
function paint(img: Float32Array, W: number, kind: number, cx: number, cy: number, s: number, v: number) {
  const H = img.length / W;
  for (let y = Math.max(0, Math.floor(cy - s)); y < Math.min(H, cy + s); y++) for (let x = Math.max(0, Math.floor(cx - s)); x < Math.min(W, cx + s); x++) {
    if (inShape(kind, x + 0.5, y + 0.5, cx, cy, s)) img[y * W + x] = v;
  }
}
const noisy = (img: Float32Array, r: () => number, amt: number) => { for (let i = 0; i < img.length; i++) img[i] = Math.min(1, img[i] + r() * amt); return img; };

/** 16×16 조각: 원·네모·세모·배경 (배경에는 가장자리에 걸친 도형 조각이 있기도 하다) */
export function makeShapeCrops(n: number, seed = 5, size = 16, noise = 0.15): PixelDataset {
  const r = rng(seed);
  const rows: PixelRow[] = [];
  for (let i = 0; i < n; i++) {
    const y = i % 4;
    const img = new Float32Array(size * size);
    if (y < 3) {
      const s = size * (0.55 + r() * 0.4);
      paint(img, size, y, size / 2 + (r() - 0.5) * size * 0.2, size / 2 + (r() - 0.5) * size * 0.2, s, 0.7 + r() * 0.3);
    } else if (r() < 0.6) {
      // 가장자리에 조금 걸친 도형
      const side = Math.floor(r() * 4), s = size * (0.5 + r() * 0.4);
      const off = size * 0.55 + s * 0.2;
      const cx = side === 0 ? -off + size / 2 : side === 1 ? off + size / 2 : size / 2 + (r() - 0.5) * size;
      const cy = side === 2 ? -off + size / 2 : side === 3 ? off + size / 2 : size / 2 + (r() - 0.5) * size;
      paint(img, size, Math.floor(r() * 3), cx, cy, s, 0.7 + r() * 0.3);
    }
    rows.push({ x: noisy(img, r, noise), y });
  }
  const order = shuffleIdx(n, r);
  return { kind: 'pixels', name: '도형 조각', width: size, height: size, channels: 1, classNames: [...SHAPES, '배경'], rows: order.map((i) => rows[i]) };
}

/** 64×64 장면: 도형 1~maxObjects 개 + 정답 상자 (0~1 좌표) */
export function makeScenes(n: number, seed = 11, size = 64, maxObjects = 3): PixelDataset {
  const r = rng(seed);
  const rows: PixelRow[] = [];
  for (let i = 0; i < n; i++) {
    const img = new Float32Array(size * size);
    const boxes: Box[] = [];
    const k = 1 + Math.floor(r() * maxObjects);
    let tries = 0;
    while (boxes.length < k && tries++ < 40) {
      const s = 12 + r() * 14;
      const cx = s / 2 + 1 + r() * (size - s - 2), cy = s / 2 + 1 + r() * (size - s - 2);
      const b: Box = { x: (cx - s / 2) / size, y: (cy - s / 2) / size, w: s / size, h: s / size, cls: Math.floor(r() * 3) };
      if (boxes.some((o) => iou(o, b) > 0.05)) continue;
      paint(img, size, b.cls, cx, cy, s, 0.7 + r() * 0.3);
      boxes.push(b);
    }
    rows.push({ x: noisy(img, r, 0.15), y: -1, boxes });
  }
  return { kind: 'pixels', name: '도형 장면', width: size, height: size, channels: 1, classNames: SHAPES.slice(), rows };
}

// ---------- 상자 유틸 ----------
export function iou(a: Box, b: Box) {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const u = a.w * a.h + b.w * b.h - inter;
  return u > 0 ? inter / u : 0;
}
export function nms(boxes: Box[], opts: { iou?: number; score?: number; perClass?: boolean } = {}) {
  const th = opts.iou ?? 0.5, min = opts.score ?? 0;
  const sorted = boxes.filter((b) => (b.score ?? 1) >= min).sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
  const keep: Box[] = [];
  for (const b of sorted) if (!keep.some((k) => (!opts.perClass || k.cls === b.cls) && iou(k, b) > th)) keep.push(b);
  return keep;
}

// ---------- 글자 순서 데이터 ----------
export const KO_SENTENCES = [
  '가는 말이 고와야 오는 말이 곱다', '낮말은 새가 듣고 밤말은 쥐가 듣는다', '세 살 버릇 여든까지 간다', '하늘이 무너져도 솟아날 구멍이 있다',
  '천 리 길도 한 걸음부터', '고래 싸움에 새우 등 터진다', '아니 땐 굴뚝에 연기 날까', '원숭이도 나무에서 떨어진다',
  '티끌 모아 태산', '등잔 밑이 어둡다', '백지장도 맞들면 낫다', '소 잃고 외양간 고친다', '빈 수레가 요란하다',
  '오늘 날씨가 맑고 바람이 시원하다', '내일은 비가 오고 바람이 분다', '아침에는 흐리고 오후에는 맑다', '주말에는 눈이 오고 춥다',
  '우리 반은 오늘 인공지능을 배운다', '신경망은 데이터를 보고 배운다', '학습률이 크면 손실이 튄다', '모델은 순서를 기억하며 글자를 만든다',
  '시작이 반이다', '구슬이 서 말이라도 꿰어야 보배', '발 없는 말이 천 리 간다', '돌다리도 두들겨 보고 건너라', '우물 안 개구리',
];

export function textToSequences(text: string | string[], opts: { window?: number; name?: string } = {}): SequenceDataset {
  const lines = (Array.isArray(text) ? text : text.split(/\n+/)).map((l) => l.trim()).filter(Boolean);
  const vocab = ['␀', ...[...new Set(lines.join('\n').split(''))].sort()];
  const idx = new Map(vocab.map((c, i) => [c, i]));
  const W = opts.window ?? 12;
  const sequences: number[][] = [];
  for (const l of lines) {
    const t = [...`${l}\n`].map((c) => idx.get(c) ?? 0);
    // 앞을 채워 문장 첫 글자부터 배우게 한다
    const padded = [...Array(W - 1).fill(0), ...t];
    for (let i = 0; i + W < padded.length; i++) sequences.push(padded.slice(i, i + W + 1));
  }
  return { kind: 'sequence', name: opts.name ?? '짧은 한국어 문장', vocab, task: 'next', sequences, text: lines.join('\n') };
}

/** remember_first: 첫 글자 A/B 를 length 뒤에 맞히기. 길이는 2~length 고르게 섞는다. brackets: 괄호 짝 */
export function sequenceTask(kind: 'remember_first' | 'brackets', o: { n: number; length: number; seed?: number }): SequenceDataset {
  const r = rng(o.seed ?? 9);
  const L = Math.max(2, o.length);
  if (kind === 'remember_first') {
    const vocab = ['␀', 'A', 'B', ...'cdefgh'];
    const sequences: number[][] = [], labels: number[] = [], distances: number[] = [];
    for (let i = 0; i < o.n; i++) {
      const len = 2 + Math.floor(r() * (L - 1));
      const y = Math.floor(r() * 2);
      const s = [1 + y, ...Array.from({ length: len - 1 }, () => 3 + Math.floor(r() * 6))];
      sequences.push([...Array(L - len).fill(0), ...s]); labels.push(y); distances.push(len - 1);
    }
    return { kind: 'sequence', name: `첫 글자 기억하기 (길이 ~${L})`, vocab, task: 'classify', sequences, labels, classNames: ['A', 'B'], distances };
  }
  const vocab = ['␀', '(', ')'];
  const sequences: number[][] = [], labels: number[] = [], distances: number[] = [];
  for (let i = 0; i < o.n; i++) {
    const len = 2 * (1 + Math.floor(r() * Math.max(1, Math.floor(L / 2))));
    // 짝이 맞는 괄호를 만들고, 절반은 한 글자를 뒤집어 깨뜨린다
    const s: number[] = []; let open = 0;
    for (let k = 0; k < len; k++) {
      const left = len - k;
      if (open > 0 && (open >= left || r() < 0.5)) { s.push(2); open--; } else { s.push(1); open++; }
    }
    let y = 1;
    if (r() < 0.5) { const j = Math.floor(r() * len); s[j] = 3 - s[j]; y = balanced(s) ? 1 : 0; }
    sequences.push([...Array(Math.max(0, L - len)).fill(0), ...s].slice(-Math.max(L, len))); labels.push(y); distances.push(len);
  }
  return { kind: 'sequence', name: `괄호 짝 맞추기 (길이 ~${L})`, vocab, task: 'classify', sequences, labels, classNames: ['안 맞음', '맞음'], distances };
}
function balanced(s: number[]) { let o = 0; for (const t of s) { o += t === 1 ? 1 : -1; if (o < 0) return false; } return o === 0; }

export function splitAny<T extends PixelDataset | SequenceDataset>(ds: T, ratio: number, seed = 42): { train: T; test: T } {
  const r = rng(seed);
  if (ds.kind === 'pixels') {
    const order = shuffleIdx(ds.rows.length, r), cut = Math.round(ds.rows.length * ratio);
    return { train: { ...ds, rows: order.slice(0, cut).map((i) => ds.rows[i]) }, test: { ...ds, rows: order.slice(cut).map((i) => ds.rows[i]) } };
  }
  const s = ds as SequenceDataset;
  const order = shuffleIdx(s.sequences.length, r), cut = Math.round(s.sequences.length * ratio);
  const pick = (ix: number[]) => ({ ...s, sequences: ix.map((i) => s.sequences[i]), labels: s.labels && ix.map((i) => s.labels![i]), distances: s.distances && ix.map((i) => s.distances![i]) });
  return { train: pick(order.slice(0, cut)) as T, test: pick(order.slice(cut)) as T };
}

// ---------- 공통 ----------
const LAYER_KO: Record<string, string> = { conv2d: '합성곱', max_pooling2d: '풀링', average_pooling2d: '풀링', flatten: '펼치기', dense: '완전연결', dropout: '드롭아웃', add: '더하기(지름길)', activation: '활성화' };
const koName = (cls: string) => LAYER_KO[cls] ?? cls;
const toPixels = (x: number[] | Float32Array | ImageInput | PixelRow, W: number, H: number, C: number): Float32Array => {
  const a = x as ImageInput;
  if (a && typeof a === 'object' && 'width' in a && 'data' in a) {
    // RGBA → 흑백, 크기 맞추기
    const out = new Float32Array(W * H * C);
    for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
      const sx = Math.floor((xx / W) * a.width), sy = Math.floor((y / H) * a.height), k = (sy * a.width + sx) * 4;
      if (C === 1) out[y * W + xx] = (a.data[k] + a.data[k + 1] + a.data[k + 2]) / 765;
      else for (let c = 0; c < 3; c++) out[(y * W + xx) * 3 + c] = a.data[k + c] / 255;
    }
    return out;
  }
  const row = x as PixelRow;
  if (row && typeof row === 'object' && 'x' in row && !Array.isArray(row)) return Float32Array.from(row.x);
  return Float32Array.from(x as number[]);
};
const l2norm = (t: tf.Tensor) => tf.tidy(() => tf.sqrt(tf.sum(tf.square(t))).dataSync()[0]);

// ---------- CNN (T1, T3, T5 분류기) ----------
class ConvNetModel implements ModelHandle {
  readonly type: ModelType = 'cnn';
  config: ModelConfig;
  private model?: tf.LayersModel;
  private opt?: tf.Optimizer;
  private epoch = 0;
  private lastGrad: { layer: string; norm: number }[] = [];
  private gradHistory: number[][] = [];
  private firstGrad?: { layer: string; norm: number }[];
  /** 그림: [h, w, c], 표: [특징 수] */
  private shape?: number[];
  private classes = 0;
  private classNamesList: string[] = [];
  constructor(cfg: ModelConfig) { this.config = { ...cfg }; }
  configure(p: Partial<ModelConfig>) { this.config = { ...this.config, ...p }; this.opt = undefined; }

  private build(ds: PixelDataset | TabularDataset) {
    if (this.model) return;
    this.shape = ds.kind === 'pixels' ? [ds.height, ds.width, ds.channels] : [ds.features.length];
    this.classes = ds.classNames?.length ?? 2;
    this.classNamesList = ds.classNames?.slice() ?? [];
    const input = tf.input({ shape: this.shape });
    let x: tf.SymbolicTensor = input;
    let n = 0;
    const nm = (k: string) => `${k}_${++n}`;
    const is3d = () => (x.shape.length === 4);
    for (const b of this.config.blocks ?? []) {
      if (b.kind === 'conv') {
        if (!is3d()) throw new Error('합성곱 층은 펼치기·완전연결 층보다 앞에 있어야 해요.');
        x = tf.layers.conv2d({ name: nm('conv'), filters: b.filters, kernelSize: b.kernel, strides: b.stride ?? 1, padding: 'same', activation: (b.activation ?? 'relu') as 'relu', kernelInitializer: 'heNormal' }).apply(x) as tf.SymbolicTensor;
      } else if (b.kind === 'pool') {
        if (!is3d()) throw new Error('풀링 층은 펼치기·완전연결 층보다 앞에 있어야 해요.');
        x = (b.mode === 'avg' ? tf.layers.averagePooling2d({ name: nm('pool'), poolSize: b.size }) : tf.layers.maxPooling2d({ name: nm('pool'), poolSize: b.size })).apply(x) as tf.SymbolicTensor;
      } else if (b.kind === 'flatten') {
        if (is3d()) x = tf.layers.flatten({ name: nm('flatten') }).apply(x) as tf.SymbolicTensor;
      } else if (b.kind === 'dense') {
        if (is3d()) x = tf.layers.flatten({ name: nm('flatten') }).apply(x) as tf.SymbolicTensor;
        x = tf.layers.dense({ name: nm('dense'), units: b.units, activation: (b.activation ?? 'relu') as 'relu', kernelInitializer: 'heNormal' }).apply(x) as tf.SymbolicTensor;
      } else if (b.kind === 'dropout') {
        x = tf.layers.dropout({ name: nm('dropout'), rate: b.rate }).apply(x) as tf.SymbolicTensor;
      } else if (b.kind === 'residual' && !is3d()) {
        // 표 데이터(1차원): 완전연결 2층 + 지름길
        for (let i = 0; i < (b.repeat ?? 1); i++) {
          let y = tf.layers.dense({ name: nm('dense'), units: b.filters, activation: 'tanh', kernelInitializer: 'glorotNormal' }).apply(x) as tf.SymbolicTensor;
          y = tf.layers.dense({ name: nm('dense'), units: b.filters, activation: b.shortcut ? 'linear' : 'tanh', kernelInitializer: 'glorotNormal' }).apply(y) as tf.SymbolicTensor;
          if (b.shortcut) {
            let sc = x;
            if (x.shape[1] !== b.filters) sc = tf.layers.dense({ name: nm('dense'), units: b.filters }).apply(x) as tf.SymbolicTensor;
            // 지름길: 출력 = 입력 + F(입력). 더한 뒤 활성화를 하지 않아 기울기가 그대로 앞으로 전해진다
            y = tf.layers.add({ name: nm('add') }).apply([y, sc]) as tf.SymbolicTensor;
          }
          x = y;
        }
      } else if (b.kind === 'residual') {
        for (let i = 0; i < (b.repeat ?? 1); i++) {
          const k = b.kernel ?? 3;
          let y = tf.layers.conv2d({ name: nm('conv'), filters: b.filters, kernelSize: k, padding: 'same', activation: 'relu', kernelInitializer: 'heNormal' }).apply(x) as tf.SymbolicTensor;
          y = tf.layers.conv2d({ name: nm('conv'), filters: b.filters, kernelSize: k, padding: 'same', activation: b.shortcut ? 'linear' : 'relu', kernelInitializer: 'heNormal' }).apply(y) as tf.SymbolicTensor;
          if (b.shortcut) {
            let sc = x;
            if (x.shape[3] !== b.filters) sc = tf.layers.conv2d({ name: nm('conv'), filters: b.filters, kernelSize: 1, padding: 'same', kernelInitializer: 'heNormal' }).apply(x) as tf.SymbolicTensor;
            y = tf.layers.add({ name: nm('add') }).apply([y, sc]) as tf.SymbolicTensor;
            y = tf.layers.activation({ name: nm('activation'), activation: 'relu' }).apply(y) as tf.SymbolicTensor;
          }
          x = y;
        }
      }
    }
    if (is3d()) x = tf.layers.flatten({ name: nm('flatten') }).apply(x) as tf.SymbolicTensor;
    const out = tf.layers.dense({ name: 'output', units: this.classes, activation: 'softmax' }).apply(x) as tf.SymbolicTensor;
    this.model = tf.model({ inputs: input, outputs: out });
  }
  private optimizer() { return (this.opt ??= tf.train.adam(this.config.learningRate && this.config.learningRate < 0.05 ? this.config.learningRate : 0.003)); }
  private tensors(ds: PixelDataset | TabularDataset) {
    const N = ds.rows.length, P = this.shape!.reduce((a, b) => a * b, 1);
    const buf = new Float32Array(N * P);
    ds.rows.forEach((r, i) => buf.set(r.x as Float32Array, i * P));
    return { x: tf.tensor(buf, [N, ...this.shape!]), y: tf.oneHot(tf.tensor1d(ds.rows.map((r) => r.y), 'int32'), this.classes) };
  }
  private gradLayers() {
    // 가중치가 있는 층만, 입력 쪽부터
    return this.model!.layers.filter((l) => l.trainableWeights.length);
  }
  private layerLabel(name: string) {
    const ls = this.gradLayers();
    const i = ls.findIndex((l) => l.name === name);
    const l = ls[i];
    if (l.name === 'output') return '출력';
    const kind = koName(l.getClassName().toLowerCase().replace('conv2d', 'conv2d'));
    const same = ls.slice(0, i + 1).filter((x) => x.getClassName() === l.getClassName() && x.name !== 'output').length;
    return `${kind} ${same}`;
  }

  async step(data: Dataset): Promise<StepInfo> {
    const ds = data as PixelDataset | TabularDataset;
    if (ds.kind !== 'pixels' && ds.kind !== 'table') throw new Error('이 신경망은 그림이나 표 데이터를 써요.');
    if (ds.kind === 'table' && ds.task !== 'classification') throw new Error('이 신경망은 분류 데이터에 써요.');
    this.build(ds);
    const t0 = performance.now();
    const { x, y } = this.tensors(ds);
    const bs = this.config.batchSize ?? 32, N = ds.rows.length;
    const order = tf.util.createShuffledIndices(N);
    let lossSum = 0, correct = 0;
    const vars = this.model!.trainableWeights.map((w) => (w as unknown as { val: tf.Variable }).val);
    const opt = this.optimizer();
    for (let i = 0; i < N; i += bs) {
      const idx = tf.tensor1d(Array.from(order.slice(i, i + bs)), 'int32');
      const xb = tf.gather(x, idx), yb = tf.gather(y, idx);
      const last = i + bs >= N;
      let accT: tf.Tensor | undefined;
      const { value, grads } = tf.variableGrads(() => {
        const p = this.model!.apply(xb, { training: true }) as tf.Tensor;
        accT = tf.keep(p.argMax(-1).equal(yb.argMax(-1)).cast('float32').sum());
        return tf.losses.softmaxCrossEntropy(yb, tf.log(tf.clipByValue(p, 1e-7, 1))) as tf.Scalar;
      }, vars);
      correct += accT!.dataSync()[0]; accT!.dispose();
      lossSum += value.dataSync()[0] * idx.shape[0];
      if (last) {
        const norms = this.gradLayers().map((l) => {
          const ns = l.trainableWeights.map((w) => grads[(w as unknown as { val: tf.Variable }).val.name]).filter(Boolean).map((g) => l2norm(g) ** 2);
          return { layer: this.layerLabel(l.name), norm: Math.sqrt(ns.reduce((s, v) => s + v, 0)) };
        });
        this.lastGrad = norms;
        if (!this.firstGrad) this.firstGrad = norms;
        this.gradHistory.push(norms.map((n) => n.norm));
      }
      opt.applyGradients(grads as Record<string, tf.Tensor>);
      tf.dispose([idx, xb, yb, value, ...Object.values(grads)]);
      await tf.nextFrame();
    }
    tf.dispose([x, y]);
    this.epoch++;
    return { epoch: this.epoch, loss: lossSum / N, accuracy: correct / N, gradNorms: this.lastGrad, ms: performance.now() - t0 } as StepInfo;
  }

  async fit(data: Dataset, opts: FitOptions = {}) {
    let st: StepInfo = { epoch: this.epoch };
    for (let e = 0; e < (opts.epochs ?? 5); e++) {
      if (opts.signal?.aborted) break;
      st = await this.step(data);
      if (opts.validation && ['pixels', 'table'].includes((opts.validation as PixelDataset).kind)) {
        const v = await this.evaluate(opts.validation);
        st = { ...st, valAccuracy: v.accuracy };
      }
      opts.onStep?.(st);
    }
    return st;
  }
  async predict(x: number[] | ImageInput | Float32Array): Promise<Prediction> {
    if (!this.model || !this.shape) throw new Error('먼저 학습해야 해요.');
    const px = this.shape.length === 3 ? toPixels(x as number[], this.shape[1], this.shape[0], this.shape[2]) : Float32Array.from(x as number[]);
    const probs = tf.tidy(() => Array.from((this.model!.predict(tf.tensor(px, [1, ...this.shape!])) as tf.Tensor).dataSync()));
    return { value: probs.indexOf(Math.max(...probs)), probs };
  }
  async predictBatch(rows: ArrayLike<number>[]): Promise<number[][]> {
    const P = this.shape!.reduce((a, b) => a * b, 1);
    const buf = new Float32Array(rows.length * P);
    rows.forEach((r, i) => buf.set(r, i * P));
    return tf.tidy(() => (this.model!.predict(tf.tensor(buf, [rows.length, ...this.shape!])) as tf.Tensor).arraySync() as number[][]);
  }
  inputShape() { return this.shape; }
  async evaluate(data: Dataset): Promise<EvalResult> {
    const ds = data as PixelDataset;
    if (!this.model) throw new Error('먼저 학습해야 해요.');
    const K = this.classes;
    const confusion = Array.from({ length: K }, () => Array(K).fill(0));
    const mistakeIndices: { index: number; y: number; predicted: number }[] = [];
    let correct = 0;
    for (let i = 0; i < ds.rows.length; i += 256) {
      const probs = await this.predictBatch(ds.rows.slice(i, i + 256).map((r) => r.x as Float32Array));
      probs.forEach((p, j) => {
        const pred = p.indexOf(Math.max(...p)), y = ds.rows[i + j].y;
        confusion[y][pred]++;
        if (pred === y) correct++; else if (mistakeIndices.length < 24) mistakeIndices.push({ index: i + j, y, predicted: pred });
      });
    }
    return { accuracy: correct / Math.max(1, ds.rows.length), confusion, count: ds.rows.length, classNames: ds.classNames, mistakeIndices: ds.kind === 'pixels' ? mistakeIndices : undefined };
  }
  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const ins: Inspection = { type: 'cnn' };
    if (!this.model) return ins;
    ins.layers = this.model.layers.filter((l) => l.getClassName() !== 'InputLayer').map((l) => ({
      name: l.name === 'output' ? '출력' : koName(l.getClassName().toLowerCase().replace(/^maxpooling2d$/, 'max_pooling2d').replace(/^averagepooling2d$/, 'average_pooling2d')),
      kind: l.getClassName(), outputShape: (l.outputShape as number[]).slice(1), params: l.countParams(),
    }));
    ins.totalParams = this.model.countParams();
    ins.classNames = this.classNamesList;
    ins.gradNorms = this.lastGrad;
    ins.gradHistory = this.gradHistory;
    ins.firstGradNorms = this.firstGrad;
    if (req.grid && this.shape?.length === 1 && this.shape[0] === 2) {
      const { xMin, xMax, yMin, yMax, resolution: R } = req.grid;
      const pts: number[][] = [];
      for (let iy = 0; iy < R; iy++) for (let ix = 0; ix < R; ix++) pts.push([xMin + ((ix + 0.5) / R) * (xMax - xMin), yMax - ((iy + 0.5) / R) * (yMax - yMin)]);
      const pr = await this.predictBatch(pts);
      ins.grid = []; ins.gridProb = [];
      for (let iy = 0; iy < R; iy++) {
        ins.grid.push([]); ins.gridProb.push([]);
        for (let ix = 0; ix < R; ix++) { const p = pr[iy * R + ix]; const k = p.indexOf(Math.max(...p)); ins.grid[iy].push(k); ins.gridProb[iy].push(p[k]); }
      }
    }
    const conv = this.model.layers.find((l) => l.getClassName() === 'Conv2D');
    if (conv) {
      const k = conv.getWeights()[0]; // [kh, kw, in, out]
      if (k.shape.length !== 4) return ins;
      const a = k.arraySync() as number[][][][];
      const F = Math.min(16, k.shape[3] ?? 1);
      ins.filters = Array.from({ length: F }, (_, f) => a.map((row) => row.map((col) => col[0][f])));
    }
    if (req.featureMapsFor && this.shape?.length === 3) {
      const [H, W, C] = this.shape;
      const outs = this.model.layers.filter((l) => ['Conv2D', 'MaxPooling2D', 'AveragePooling2D', 'Activation', 'Add'].includes(l.getClassName()));
      if (outs.length) {
        const sub = tf.model({ inputs: this.model.inputs, outputs: outs.map((l) => l.output as tf.SymbolicTensor) });
        const res = tf.tidy(() => {
          const r = sub.predict(tf.tensor4d(Float32Array.from(req.featureMapsFor!), [1, H, W, C]));
          return (Array.isArray(r) ? r : [r]).map((t) => t.arraySync() as number[][][][]);
        });
        let ci = 0, pi = 0;
        ins.featureMaps = res.map((t, i) => {
          const cls = outs[i].getClassName();
          const label = cls === 'Conv2D' ? `합성곱 ${++ci}` : cls.includes('Pooling') ? `풀링 ${++pi}` : cls === 'Add' ? '더하기' : '활성화';
          const m = t[0]; const ch = Math.min(16, m[0][0].length);
          return { layer: label, maps: Array.from({ length: ch }, (_, c) => m.map((row) => row.map((v) => v[c]))) };
        });
      }
    }
    return ins;
  }
  reset() { this.model?.dispose(); this.model = undefined; this.opt = undefined; this.epoch = 0; this.gradHistory = []; }
  dispose() { this.model?.dispose(); }
}

// ---------- 초소형 YOLO (T7 ②) ----------
class TinyYolo implements ModelHandle {
  readonly type: ModelType = 'yolo';
  config: ModelConfig;
  private model?: tf.LayersModel;
  private opt?: tf.Optimizer;
  private epoch = 0;
  private S = 4;
  private C = 3;
  private size = 64;
  constructor(cfg: ModelConfig) { this.config = { ...cfg }; this.S = cfg.grid ?? 4; }
  configure(p: Partial<ModelConfig>) { this.config = { ...this.config, ...p }; this.opt = undefined; }
  private build(ds: PixelDataset) {
    if (this.model) return;
    this.size = ds.width; this.C = ds.classNames.length;
    const input = tf.input({ shape: [ds.height, ds.width, ds.channels] });
    let x: tf.SymbolicTensor = input;
    let s = ds.width, f = 8;
    while (s > this.S) {
      x = tf.layers.conv2d({ filters: f, kernelSize: 3, padding: 'same', activation: 'relu', kernelInitializer: 'heNormal' }).apply(x) as tf.SymbolicTensor;
      x = tf.layers.maxPooling2d({ poolSize: 2 }).apply(x) as tf.SymbolicTensor;
      s /= 2; f = Math.min(48, f * 2);
    }
    x = tf.layers.conv2d({ filters: 48, kernelSize: 3, padding: 'same', activation: 'relu', kernelInitializer: 'heNormal' }).apply(x) as tf.SymbolicTensor;
    const out = tf.layers.conv2d({ filters: 5 + this.C, kernelSize: 1, padding: 'same' }).apply(x) as tf.SymbolicTensor;
    this.model = tf.model({ inputs: input, outputs: out });
  }
  private targets(ds: PixelDataset) {
    const S = this.S, C = this.C, N = ds.rows.length;
    const t = new Float32Array(N * S * S * (5 + C));
    ds.rows.forEach((r, n) => {
      for (const b of r.boxes ?? []) {
        const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
        const col = Math.min(S - 1, Math.floor(cx * S)), row = Math.min(S - 1, Math.floor(cy * S));
        const o = ((n * S + row) * S + col) * (5 + C);
        t[o] = 1; t[o + 1] = cx * S - col; t[o + 2] = cy * S - row; t[o + 3] = Math.sqrt(b.w); t[o + 4] = Math.sqrt(b.h); t[o + 5 + b.cls] = 1;
      }
    });
    return tf.tensor4d(t, [N, S, S, 5 + C]);
  }
  private loss(pred: tf.Tensor, tgt: tf.Tensor) {
    const C = this.C;
    const [po, pxy, pwh, pc] = tf.split(pred, [1, 2, 2, C], -1);
    const [to, txy, twh, tc] = tf.split(tgt, [1, 2, 2, C], -1);
    const objL = tf.losses.sigmoidCrossEntropy(to, po, tf.add(tf.mul(to, 4), 0.5));
    const coordL = tf.div(tf.sum(tf.mul(to, tf.add(tf.sum(tf.square(tf.sub(tf.sigmoid(pxy), txy)), -1, true), tf.sum(tf.square(tf.sub(tf.sigmoid(pwh), twh)), -1, true)))), tf.add(tf.sum(to), 1));
    const clsL = tf.div(tf.sum(tf.mul(tf.squeeze(to, [-1]), tf.losses.softmaxCrossEntropy(tc, pc, undefined, undefined, tf.Reduction.NONE))), tf.add(tf.sum(to), 1));
    return tf.add(tf.add(objL, tf.mul(coordL, 5)), clsL) as tf.Scalar;
  }
  private xs(ds: PixelDataset) {
    const N = ds.rows.length, P = ds.width * ds.height * ds.channels;
    const buf = new Float32Array(N * P); ds.rows.forEach((r, i) => buf.set(r.x as Float32Array, i * P));
    return tf.tensor4d(buf, [N, ds.height, ds.width, ds.channels]);
  }
  async step(data: Dataset): Promise<StepInfo> {
    const ds = data as PixelDataset;
    if (ds.kind !== 'pixels' || !ds.rows[0]?.boxes) throw new Error('YOLO 모델은 정답 상자가 있는 도형 장면 데이터를 써요.');
    this.build(ds);
    const t0 = performance.now();
    const x = this.xs(ds), y = this.targets(ds);
    const lr = this.config.learningRate && this.config.learningRate < 0.05 ? this.config.learningRate : 0.003;
    // 12 에폭 뒤에는 학습률을 낮춰 마무리한다
    if (this.epoch === 12 && this.opt) { this.opt.dispose(); this.opt = undefined; }
    const opt = (this.opt ??= tf.train.adam(this.epoch >= 12 ? lr / 3 : lr));
    const bs = this.config.batchSize ?? 32, N = ds.rows.length;
    const order = tf.util.createShuffledIndices(N);
    let sum = 0;
    for (let i = 0; i < N; i += bs) {
      const idx = tf.tensor1d(Array.from(order.slice(i, i + bs)), 'int32');
      const xb = tf.gather(x, idx), yb = tf.gather(y, idx);
      // 기울기 전체 크기를 5 이하로 잘라 학습이 튀지 않게 한다
      const { value: l, grads } = tf.variableGrads(() => this.loss(this.model!.apply(xb, { training: true }) as tf.Tensor, yb));
      const gn = Math.sqrt(Object.values(grads).reduce((acc, g) => acc + tf.tidy(() => tf.sum(tf.square(g)).dataSync()[0]), 0));
      const k = gn > 5 ? 5 / gn : 1;
      const clipped = Object.fromEntries(Object.entries(grads).map(([n, g]) => [n, k < 1 ? tf.mul(g, k) : g]));
      opt.applyGradients(clipped as Record<string, tf.Tensor>);
      sum += l.dataSync()[0] * idx.shape[0];
      tf.dispose([idx, xb, yb, l, ...Object.values(grads), ...(k < 1 ? Object.values(clipped) : [])]);
      await tf.nextFrame();
    }
    tf.dispose([x, y]);
    this.epoch++;
    return { epoch: this.epoch, loss: sum / N, ms: performance.now() - t0 };
  }
  async fit(data: Dataset, opts: FitOptions = {}) {
    let st: StepInfo = { epoch: this.epoch };
    for (let e = 0; e < (opts.epochs ?? 10); e++) { if (opts.signal?.aborted) break; st = await this.step(data); opts.onStep?.(st); }
    return st;
  }
  private cellsFor(px: Float32Array) {
    const S = this.S, C = this.C;
    const out = tf.tidy(() => (this.model!.predict(tf.tensor4d(px, [1, this.size, this.size, 1])) as tf.Tensor).arraySync() as number[][][][])[0];
    const sig = (v: number) => 1 / (1 + Math.exp(-v));
    return out.map((row, r) => row.map((v, c) => {
      const cls = v.slice(5, 5 + C); const mx = Math.max(...cls); const ex = cls.map((q) => Math.exp(q - mx)); const z = ex.reduce((s, q) => s + q, 0);
      const probs = ex.map((q) => q / z); const k = probs.indexOf(Math.max(...probs));
      const cx = (c + sig(v[1])) / S, cy = (r + sig(v[2])) / S, w = sig(v[3]) ** 2, h = sig(v[4]) ** 2;
      const obj = sig(v[0]);
      return { obj, cls: k, box: { x: cx - w / 2, y: cy - h / 2, w, h, cls: k, score: obj * probs[k] } as Box };
    }));
  }
  async detect(image: number[] | Float32Array, opts: { score?: number; iou?: number; nms?: boolean } = {}) {
    if (!this.model) throw new Error('먼저 학습해야 해요.');
    const cells = this.cellsFor(Float32Array.from(image));
    const all = cells.flat().map((c) => c.box).filter((b) => (b.score ?? 0) >= (opts.score ?? 0.3));
    return opts.nms === false ? all : nms(all, { iou: opts.iou ?? 0.5 });
  }
  async predict(): Promise<Prediction> { throw new Error('YOLO 모델은 탐지 블록으로 써요.'); }
  async evaluate(data: Dataset): Promise<EvalResult> {
    const ds = data as PixelDataset;
    let tp = 0, fp = 0, gt = 0, iouSum = 0;
    for (const r of ds.rows) {
      const pred = await this.detect(r.x as Float32Array, { score: 0.5, iou: 0.5 });
      const used = new Set<number>();
      for (const g of r.boxes ?? []) {
        gt++;
        let best = 0, bi = -1;
        pred.forEach((p, i) => { if (used.has(i) || p.cls !== g.cls) return; const v = iou(p, g); if (v > best) { best = v; bi = i; } });
        if (best >= 0.5) { tp++; used.add(bi); iouSum += best; }
      }
      fp += pred.length - used.size;
    }
    return { count: ds.rows.length, meanIoU: tp ? iouSum / tp : 0, precision: tp / Math.max(1, tp + fp), recall: tp / Math.max(1, gt) };
  }
  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const ins: Inspection = { type: 'yolo' };
    if (!this.model) return ins;
    ins.totalParams = this.model.countParams();
    ins.layers = this.model.layers.filter((l) => l.getClassName() !== 'InputLayer').map((l) => ({ name: koName(l.getClassName() === 'Conv2D' ? 'conv2d' : 'max_pooling2d'), kind: l.getClassName(), outputShape: (l.outputShape as number[]).slice(1), params: l.countParams() }));
    if (req.gridFor) ins.cells = this.cellsFor(Float32Array.from(req.gridFor));
    return ins;
  }
  reset() { this.model?.dispose(); this.model = undefined; this.epoch = 0; }
  dispose() { this.model?.dispose(); }
}

// ---------- RNN / LSTM (T9, T10) ----------
class SeqModel implements ModelHandle {
  readonly type: ModelType;
  config: ModelConfig;
  private model?: tf.LayersModel;
  private opt?: tf.Optimizer;
  private epoch = 0;
  private V = 0;
  private out = 0;
  private task: 'next' | 'classify' = 'next';
  private vocab: string[] = [];
  private E = 16;
  constructor(type: 'rnn' | 'lstm', cfg: ModelConfig) { this.type = type; this.config = { ...cfg }; }
  configure(p: Partial<ModelConfig>) { this.config = { ...this.config, ...p }; this.opt = undefined; }
  private build(ds: SequenceDataset) {
    if (this.model) return;
    this.V = ds.vocab.length; this.vocab = ds.vocab; this.task = ds.task;
    this.out = ds.task === 'next' ? this.V : (ds.classNames?.length ?? 2);
    const H = this.config.hidden ?? 32;
    const m = tf.sequential();
    m.add(tf.layers.embedding({ inputDim: this.V, outputDim: this.E, inputLength: ds.sequences[0].length - (ds.task === 'next' ? 1 : 0), name: 'embed' }));
    const rs = ds.task === 'next';
    m.add(this.type === 'lstm'
      ? tf.layers.lstm({ units: H, returnSequences: rs, recurrentActivation: 'sigmoid', name: 'cell' })
      : tf.layers.simpleRNN({ units: H, returnSequences: rs, name: 'cell' }));
    m.add(tf.layers.dense({ units: this.out, activation: 'softmax', name: 'out' }));
    this.model = m;
  }
  private tensors(ds: SequenceDataset) {
    if (ds.task === 'next') {
      const xs = ds.sequences.map((s) => s.slice(0, -1)), ys = ds.sequences.map((s) => s.slice(1));
      return { x: tf.tensor2d(xs, undefined, 'float32'), y: tf.oneHot(tf.tensor2d(ys, undefined, 'int32'), this.V) };
    }
    return { x: tf.tensor2d(ds.sequences, undefined, 'float32'), y: tf.oneHot(tf.tensor1d(ds.labels!, 'int32'), this.out) };
  }
  async step(data: Dataset): Promise<StepInfo> {
    const ds = data as SequenceDataset;
    if (ds.kind !== 'sequence') throw new Error('순환 모델은 글자 순서 데이터를 써요.');
    this.build(ds);
    const t0 = performance.now();
    const { x, y } = this.tensors(ds);
    const opt = (this.opt ??= tf.train.adam(this.config.learningRate && this.config.learningRate < 0.1 ? this.config.learningRate : 0.01));
    const bs = this.config.batchSize ?? 64, N = x.shape[0];
    const order = tf.util.createShuffledIndices(N);
    let sum = 0, correct = 0, total = 0;
    for (let i = 0; i < N; i += bs) {
      const idx = tf.tensor1d(Array.from(order.slice(i, i + bs)), 'int32');
      const xb = tf.gather(x, idx), yb = tf.gather(y, idx);
      let accT: tf.Tensor | undefined;
      const l = opt.minimize(() => {
        const p = this.model!.apply(xb, { training: true }) as tf.Tensor;
        accT = tf.keep(p.argMax(-1).equal(yb.argMax(-1)).cast('float32').sum());
        return tf.losses.softmaxCrossEntropy(yb, tf.log(tf.clipByValue(p, 1e-7, 1))) as tf.Scalar;
      }, true) as tf.Scalar;
      const acc = accT!.dataSync()[0]; accT!.dispose();
      const cnt = this.task === 'next' ? idx.shape[0] * (xb.shape[1] ?? 1) : idx.shape[0];
      correct += acc; total += cnt;
      sum += l.dataSync()[0] * idx.shape[0];
      tf.dispose([idx, xb, yb, l]);
      await tf.nextFrame();
    }
    tf.dispose([x, y]);
    this.epoch++;
    return { epoch: this.epoch, loss: sum / N, accuracy: correct / Math.max(1, total), ms: performance.now() - t0 };
  }
  async fit(data: Dataset, opts: FitOptions = {}) {
    let st: StepInfo = { epoch: this.epoch };
    for (let e = 0; e < (opts.epochs ?? 10); e++) {
      if (opts.signal?.aborted) break;
      st = await this.step(data);
      if (opts.validation && (opts.validation as SequenceDataset).kind === 'sequence' && this.task === 'classify') st = { ...st, valAccuracy: (await this.evaluate(opts.validation)).accuracy };
      opts.onStep?.(st);
    }
    return st;
  }
  /** 학습된 가중치로 JS 에서 직접 순전파: 시간별 은닉 상태와 (lstm) 게이트 */
  private forward(tokens: number[]) {
    const m = this.model!;
    const emb = m.getLayer('embed').getWeights()[0].arraySync() as number[][];
    const [K, U, B] = m.getLayer('cell').getWeights().map((w) => w.arraySync()) as [number[][], number[][], number[]];
    const H = this.config.hidden ?? 32;
    let h = Array(H).fill(0), c = Array(H).fill(0);
    const states: number[][] = [], gates: { input: number[]; forget: number[]; output: number[] }[] = [];
    const sig = (v: number) => 1 / (1 + Math.exp(-v));
    for (const t of tokens) {
      const x = emb[t] ?? emb[0];
      const G = this.type === 'lstm' ? 4 * H : H;
      const z = Array(G).fill(0).map((_, j) => B[j] + x.reduce((s, v, i) => s + v * K[i][j], 0) + h.reduce((s, v, i) => s + v * U[i][j], 0));
      if (this.type === 'lstm') {
        const ig = z.slice(0, H).map(sig), fg = z.slice(H, 2 * H).map(sig), cc = z.slice(2 * H, 3 * H).map(Math.tanh), og = z.slice(3 * H).map(sig);
        c = c.map((cv, j) => fg[j] * cv + ig[j] * cc[j]);
        h = c.map((cv, j) => og[j] * Math.tanh(cv));
        gates.push({ input: ig, forget: fg, output: og });
      } else h = z.map(Math.tanh);
      states.push(h.slice());
    }
    const [Wd, bd] = m.getLayer('out').getWeights().map((w) => w.arraySync()) as [number[][], number[]];
    const logits = bd.map((b, j) => b + h.reduce((s, v, i) => s + v * Wd[i][j], 0));
    const mx = Math.max(...logits); const ex = logits.map((v) => Math.exp(v - mx)); const zs = ex.reduce((s, v) => s + v, 0);
    return { states, gates, probs: ex.map((v) => v / zs), logits };
  }
  async generate(prompt: string, n: number, opts: { temperature?: number; seed?: number } = {}) {
    if (!this.model) throw new Error('먼저 학습해야 해요.');
    const r = rng(opts.seed ?? 1);
    const T = opts.temperature ?? 1;
    const idx = new Map(this.vocab.map((c, i) => [c, i]));
    const W = (this.model.inputs[0].shape[1] as number) || 12;
    const toks = [...Array(W).fill(0), ...[...prompt].map((ch) => idx.get(ch) ?? 0).filter((t) => t > 0)];
    let out = '';
    for (let k = 0; k < n; k++) {
      const { logits } = this.forward(toks.slice(-W));
      const mx = Math.max(...logits); const ex = logits.map((v) => Math.exp((v - mx) / Math.max(0.05, T))); const z = ex.reduce((s, v) => s + v, 0);
      let u = r() * z, t = 0;
      for (; t < ex.length - 1; t++) { u -= ex[t]; if (u <= 0) break; }
      if (t === 0) continue;
      const ch = this.vocab[t];
      if (ch === '\n') break;
      out += ch; toks.push(t);
    }
    return prompt + out;
  }
  async predict(x: number[]): Promise<Prediction> {
    const { probs } = this.forward(x);
    return { value: probs.indexOf(Math.max(...probs)), probs };
  }
  async evaluate(data: Dataset): Promise<EvalResult> {
    const ds = data as SequenceDataset;
    if (!this.model) throw new Error('먼저 학습해야 해요.');
    const { x, y } = this.tensors(ds);
    const p = tf.tidy(() => (this.model!.predict(x) as tf.Tensor).argMax(-1).arraySync() as number[] | number[][]);
    const t = tf.tidy(() => y.argMax(-1).arraySync() as number[] | number[][]);
    tf.dispose([x, y]);
    if (ds.task === 'next') {
      const pf = (p as number[][]).flat(), tf2 = (t as number[][]).flat();
      return { accuracy: pf.filter((v, i) => v === tf2[i]).length / Math.max(1, pf.length), count: pf.length };
    }
    const pp = p as number[], tt = t as number[];
    const K = ds.classNames?.length ?? 2;
    const confusion = Array.from({ length: K }, () => Array(K).fill(0));
    pp.forEach((v, i) => confusion[tt[i]][v]++);
    const byD = new Map<number, { c: number; n: number }>();
    if (ds.distances) pp.forEach((v, i) => {
      // 거리를 묶어서 본다 (1~5, 6~10 …)
      const d = Math.ceil(ds.distances![i] / 5) * 5;
      const e = byD.get(d) ?? { c: 0, n: 0 }; e.n++; if (v === tt[i]) e.c++; byD.set(d, e);
    });
    return {
      accuracy: pp.filter((v, i) => v === tt[i]).length / Math.max(1, pp.length), confusion, count: pp.length, classNames: ds.classNames,
      byDistance: [...byD.entries()].sort((a, b) => a[0] - b[0]).map(([distance, e]) => ({ distance, accuracy: e.c / e.n, count: e.n })),
    };
  }
  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const ins: Inspection = { type: this.type };
    if (!this.model) return ins;
    ins.totalParams = this.model.countParams();
    ins.layers = this.model.layers.map((l) => ({ name: l.name === 'embed' ? '글자 → 벡터' : l.name === 'cell' ? (this.type === 'lstm' ? 'LSTM 층' : '순환 층') : '출력', kind: l.getClassName(), outputShape: (l.outputShape as number[]).slice(1), params: l.countParams() }));
    if (req.statesFor) {
      const f = this.forward(req.statesFor);
      ins.states = f.states; ins.nextProbs = f.probs;
      if (this.type === 'lstm') ins.gates = f.gates;
    }
    return ins;
  }
  reset() { this.model?.dispose(); this.model = undefined; this.epoch = 0; }
  dispose() { this.model?.dispose(); }
}

export function createTrackModel(type: ModelType, cfg: ModelConfig): ModelHandle | undefined {
  if (type === 'cnn') return new ConvNetModel(cfg);
  if (type === 'yolo') return new TinyYolo(cfg);
  if (type === 'rnn' || type === 'lstm') return new SeqModel(type, cfg);
  return undefined;
}

/** 분류 모델로 창 훑기 (가짜 엔진) */
export async function scanWindows(model: ModelHandle, image: ImageInput | PixelRow, opts: { window: number; stride: number; targetClass: number; score?: number; size?: number }) {
  const t0 = performance.now();
  const cm = model as unknown as ConvNetModel;
  const shape = cm.inputShape?.() ?? [16, 16, 1];
  if (typeof cm.predictBatch !== 'function') {
    // 실제 엔진의 모델: 한 장씩 예측
    (cm as unknown as { predictBatch: (r: Float32Array[]) => Promise<number[][]> }).predictBatch = async (rows) => Promise.all(rows.map(async (r) => (await model.predict(r as unknown as number[])).probs ?? []));
  }
  const [h, w] = shape;
  const S = opts.size ?? 64;
  const src = toPixels(image as PixelRow, S, S, 1);
  const crops: Float32Array[] = [], pos: [number, number][] = [];
  for (let y = 0; y + opts.window <= S; y += opts.stride) for (let x = 0; x + opts.window <= S; x += opts.stride) {
    const c = new Float32Array(h * w);
    for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) c[yy * w + xx] = src[(y + Math.floor((yy / h) * opts.window)) * S + x + Math.floor((xx / w) * opts.window)];
    crops.push(c); pos.push([x, y]);
  }
  const probs = crops.length ? await cm.predictBatch(crops) : [];
  const cols = Math.floor((S - opts.window) / opts.stride) + 1;
  const heat: number[][] = [];
  const boxes: Box[] = [];
  probs.forEach((p, i) => {
    const [x, y] = pos[i];
    const r = Math.floor(i / cols);
    (heat[r] ??= []).push(p[opts.targetClass]);
    if (p[opts.targetClass] >= (opts.score ?? 0.5)) boxes.push({ x: x / S, y: y / S, w: opts.window / S, h: opts.window / S, cls: opts.targetClass, score: p[opts.targetClass] });
  });
  return { boxes, heat, ms: performance.now() - t0, checked: crops.length };
}
