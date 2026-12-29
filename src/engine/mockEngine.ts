/**
 * 가짜 엔진: 실제 엔진이 오기 전까지 화면을 돌리기 위한 작은 구현.
 * types.ts 의 MLEngine 계약을 그대로 따른다. 성능·정밀도보다 단순함 우선.
 */
import { loadDigitSprite } from './spriteLoader';
import { createTrackModel, iou, makeDigits, makeScenes, makeShapeCrops, nms, scanWindows, sequenceTask, shiftPixels, splitAny, textToSequences } from './mockTrack';
import type { LayerBlock,
  Dataset, EvalResult, FitOptions, GeneratorKind, ImageDataset, ImageInput, Inspection,
  InspectRequest, MLEngine, ModelConfig, ModelHandle, ModelType, Prediction, Row, SampleName,
  StepInfo, TabularDataset,
} from './types';

import { addProduct, featureStats, gate, makeKMeans, makeLinearClassifier, makeTree, minmax } from './mockExtra';

// ---------- 유틸 ----------
function rng(seed = 42) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13; s >>>= 0; s ^= s >> 17; s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}
function gauss(r: () => number) {
  const u = Math.max(r(), 1e-9), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function shuffle<T>(a: T[], r: () => number): T[] {
  const b = a.slice();
  for (let i = b.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [b[i], b[j]] = [b[j], b[i]];
  }
  return b;
}
const tick = () => new Promise<void>((res) => setTimeout(res, 0));
function asTable(d: Dataset): TabularDataset {
  if (d.kind !== 'table') throw new Error('표 데이터가 필요해요');
  return d;
}
function nClasses(d: TabularDataset) {
  return d.classNames?.length ?? Math.max(...d.rows.map((r) => r.y)) + 1;
}

// ---------- 데이터 ----------
function sampleFruit(): TabularDataset {
  const r = rng(7);
  const rows: Row[] = [];
  for (let i = 0; i < 60; i++) rows.push({ x: [150 + gauss(r) * 25, 12 + gauss(r) * 1.5], y: 0 });
  for (let i = 0; i < 60; i++) rows.push({ x: [95 + gauss(r) * 18, 10 + gauss(r) * 1.5], y: 1 });
  const classNames = ['사과', '귤'];
  return {
    kind: 'table', name: '과일', features: ['무게', '당도'], label: '과일', task: 'classification', classNames, rows,
    raw: { columns: ['무게', '당도', '과일'], records: rows.map((p) => [+p.x[0].toFixed(1), +p.x[1].toFixed(1), classNames[p.y]]) },
  };
}
function sampleStudy(): TabularDataset {
  const r = rng(11);
  const rows: Row[] = [];
  for (let i = 0; i < 40; i++) {
    const h = r() * 10;
    rows.push({ x: [h], y: 30 + 6 * h + gauss(r) * 6 });
  }
  return {
    kind: 'table', name: '공부 시간-점수', features: ['공부 시간'], label: '점수', task: 'regression', rows,
    raw: { columns: ['공부 시간', '점수'], records: rows.map((p) => [+p.x[0].toFixed(2), +p.y.toFixed(1)]) },
  };
}
function generate(kind: GeneratorKind, n: number, noise: number, seed = 1): TabularDataset {
  const r = rng(seed);
  const rows: Row[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    let x = 0, y = 0;
    if (kind === 'spiral') {
      const t = (i / n) * 2 * 3.0 + 0.3;
      const rad = t / 6.3;
      const a = t + c * Math.PI;
      x = rad * Math.cos(a); y = rad * Math.sin(a);
    } else if (kind === 'circles') {
      const rad = c === 0 ? r() * 0.4 : 0.6 + r() * 0.35;
      const a = r() * Math.PI * 2;
      x = rad * Math.cos(a); y = rad * Math.sin(a);
    } else if (kind === 'xor') {
      x = r() * 2 - 1; y = r() * 2 - 1;
      rows.push({ x: [x + gauss(r) * noise * 0.3, y + gauss(r) * noise * 0.3], y: x * y > 0 ? 0 : 1 });
      continue;
    } else if (kind === 'moons') {
      const a = r() * Math.PI;
      x = c === 0 ? Math.cos(a) * 0.6 - 0.3 : 0.3 - Math.cos(a) * 0.6;
      y = c === 0 ? Math.sin(a) * 0.6 - 0.15 : 0.15 - Math.sin(a) * 0.6;
    } else {
      x = (c === 0 ? -0.45 : 0.45) + gauss(r) * 0.25; y = (c === 0 ? -0.3 : 0.3) + gauss(r) * 0.25;
    }
    rows.push({ x: [x + gauss(r) * noise * 0.3, y + gauss(r) * noise * 0.3], y: c });
  }
  const names: Record<string, string> = { spiral: '나선', circles: '동심원', xor: 'XOR', blobs: '두 덩어리', moons: '반달' };
  return { kind: 'table', name: names[kind], features: ['x1', 'x2'], label: '색', task: 'classification', classNames: ['파랑', '주황'], rows };
}
function parseCSV(text: string, name = 'CSV', label?: string): TabularDataset {
  const lines = text.replace(/\r/g, '').split('\n').filter((l) => l.trim());
  if (lines.length < 2) throw new Error('CSV에 데이터가 부족해요');
  const columns = lines[0].split(',').map((s) => s.trim());
  const records = lines.slice(1).map((l) => l.split(',').map((s) => {
    const t = s.trim();
    return t !== '' && !isNaN(+t) ? +t : t;
  }));
  return buildFromRaw(name, { columns, records }, columns.filter((c) => c !== (label ?? columns[columns.length - 1])), label ?? columns[columns.length - 1]);
}
function buildFromRaw(name: string, raw: NonNullable<TabularDataset['raw']>, features: string[], label: string): TabularDataset {
  const fi = features.map((f) => {
    const i = raw.columns.indexOf(f);
    if (i < 0) throw new Error(`'${f}' 열이 없어요`);
    return i;
  });
  const li = raw.columns.indexOf(label);
  if (li < 0) throw new Error(`'${label}' 열이 없어요`);
  const labelVals = raw.records.map((r) => r[li]);
  const numeric = labelVals.every((v) => typeof v === 'number');
  const distinct = [...new Set(labelVals.map(String))];
  const classification = !numeric || distinct.length <= 10;
  const classNames = classification ? distinct : undefined;
  const rows: Row[] = [];
  for (const rec of raw.records) {
    const x = fi.map((i) => Number(rec[i]));
    if (x.some((v) => Number.isNaN(v))) continue; // 결측·문자 특징은 건너뜀
    rows.push({ x, y: classification ? classNames!.indexOf(String(rec[li])) : Number(rec[li]) });
  }
  return { kind: 'table', name, features, label, task: classification ? 'classification' : 'regression', classNames, rows, raw };
}

// ---------- 정규화 도우미 ----------
function stats(d: TabularDataset) {
  const m = d.features.length;
  const mean = Array(m).fill(0), std = Array(m).fill(0);
  for (const r of d.rows) r.x.forEach((v, i) => (mean[i] += v / d.rows.length));
  for (const r of d.rows) r.x.forEach((v, i) => (std[i] += (v - mean[i]) ** 2 / d.rows.length));
  return { mean, std: std.map((s) => Math.sqrt(s) || 1) };
}

// ---------- KNN ----------
function makeKNN(config: ModelConfig): ModelHandle {
  let train: TabularDataset | null = null;
  const cfg = { k: 3, ...config };
  const norm = (x: number[]) => x;
  let pts: { x: number[]; y: number }[] = [];
  const predictSync = (x: number[]): Prediction => {
    if (!train) throw new Error('먼저 학습해야 해요');
    const q = norm(x);
    const d = pts.map((p) => ({ d: p.x.reduce((s, v, i) => s + (v - q[i]) ** 2, 0), y: p.y }));
    d.sort((a, b) => a.d - b.d);
    const k = Math.min(cfg.k, d.length);
    const nc = nClasses(train);
    const votes = Array(nc).fill(0);
    for (let i = 0; i < k; i++) votes[d[i].y]++;
    const value = votes.indexOf(Math.max(...votes));
    return { value, probs: votes.map((v) => v / k) };
  };
  const h: ModelHandle = {
    type: 'knn', config: cfg,
    configure: (p) => Object.assign(cfg, p),
    async fit(data) {
      train = asTable(data);
      pts = train.rows.map((r) => ({ x: norm(r.x), y: r.y }));
      const ev = await h.evaluate(train);
      return { epoch: 1, accuracy: ev.accuracy };
    },
    step(data) { return h.fit(data); },
    async predict(x) { return predictSync(x as number[]); },
    evaluate: async (data) => evalWith(asTable(data), predictSync),
    async inspect(req) {
      const out: Inspection = { type: 'knn', k: cfg.k };
      if (req?.grid) Object.assign(out, gridWith(req.grid, predictSync));
      if (req?.neighborsFor && train) {
        const q = req.neighborsFor;
        out.neighbors = train.rows.map((p) => ({ x: p.x, y: p.y, distance: Math.sqrt(p.x.reduce((s, v, i) => s + (v - q[i]) ** 2, 0)) }))
          .sort((a, b) => a.distance - b.distance).slice(0, cfg.k);
      }
      return out;
    },
    dispose() {},
  };
  return h;
}

function evalWith(d: TabularDataset, pred: (x: number[]) => Prediction): EvalResult {
  if (d.task === 'regression') {
    const mse = d.rows.reduce((s, r) => s + (pred(r.x).value - r.y) ** 2, 0) / Math.max(1, d.rows.length);
    return { mse, count: d.rows.length };
  }
  const nc = nClasses(d);
  const confusion = Array.from({ length: nc }, () => Array(nc).fill(0));
  let ok = 0;
  for (const r of d.rows) {
    const p = pred(r.x).value;
    confusion[r.y][p] = (confusion[r.y][p] ?? 0) + 1;
    if (p === r.y) ok++;
  }
  return { accuracy: ok / Math.max(1, d.rows.length), confusion, count: d.rows.length };
}
function gridWith(g: NonNullable<InspectRequest['grid']>, pred: (x: number[]) => Prediction) {
  const grid: number[][] = [], gridProb: number[][] = [];
  for (let iy = 0; iy < g.resolution; iy++) {
    const row: number[] = [], prow: number[] = [];
    const y = g.yMin + ((iy + 0.5) / g.resolution) * (g.yMax - g.yMin);
    for (let ix = 0; ix < g.resolution; ix++) {
      const x = g.xMin + ((ix + 0.5) / g.resolution) * (g.xMax - g.xMin);
      const p = pred([x, y]);
      row.push(p.value); prow.push(p.probs ? p.probs[p.value] : 1);
    }
    grid.push(row); gridProb.push(prow);
  }
  return { grid, gridProb };
}

// ---------- 선형회귀 + 경사하강법 (특징 1개) ----------
function makeLinear(config: ModelConfig): ModelHandle {
  const cfg: ModelConfig = { learningRate: 0.05, loss: 'mse', ...config };
  let w = 0, b = 0, epoch = 0;
  const path: { w: number; b: number; loss: number }[] = [];
  // 특징·정답 스케일을 맞춰 학습(등고선이 보기 좋게). 화면에는 원래 단위의 w,b 를 보여준다
  let sx = 1, sy = 1;
  const scaleOf = (d: TabularDataset) => {
    sx = Math.max(...d.rows.map((r) => Math.abs(r.x[0]))) || 1;
    sy = Math.max(...d.rows.map((r) => Math.abs(r.y))) || 1;
  };
  let scaled = false;
  const lossAt = (d: TabularDataset, ww: number, bb: number) =>
    d.rows.reduce((s, r) => s + ((ww * r.x[0] / sx + bb) - r.y / sy) ** 2, 0) / d.rows.length;
  const params = () => ({ w: (w * sy) / sx, b: b * sy });
  const doStep = (d: TabularDataset, val?: TabularDataset): StepInfo => {
    if (!scaled) { scaleOf(d); scaled = true; }
    let gw = 0, gb = 0;
    for (const r of d.rows) {
      const e = w * r.x[0] / sx + b - r.y / sy;
      gw += (2 * e * r.x[0] / sx) / d.rows.length; gb += (2 * e) / d.rows.length;
    }
    const lr = cfg.learningRate ?? 0.05;
    if (!path.length) path.push({ w, b, loss: lossAt(d, w, b) });
    w -= lr * gw; b -= lr * gb; epoch++;
    path.push({ w, b, loss: lossAt(d, w, b) });
    return { epoch, loss: lossAt(d, w, b), valLoss: val ? lossAt(val, w, b) : undefined, params: params() };
  };
  const predictSync = (x: number[]): Prediction => ({ value: params().w * x[0] + params().b });
  const h: ModelHandle = {
    type: 'linear', config: cfg,
    configure: (p) => Object.assign(cfg, p),
    async fit(data, opts?: FitOptions) {
      const d = asTable(data);
      let s: StepInfo = { epoch };
      for (let i = 0; i < (opts?.epochs ?? 50); i++) {
        if (opts?.signal?.aborted) break;
        s = doStep(d, opts?.validation as TabularDataset | undefined);
        opts?.onStep?.(s);
        if (i % 5 === 0) await tick();
      }
      return s;
    },
    async step(data, opts) { return doStep(asTable(data), opts?.validation as TabularDataset | undefined); },
    async predict(x) { return predictSync(x as number[]); },
    evaluate: async (data) => evalWith(asTable(data), predictSync),
    async inspect(req) {
      const out: Inspection = { type: 'linear', params: { w, b }, path: path.slice() };
      if (req?.lossSurface) {
        const L = req.lossSurface; const d = L.data;
        if (!scaled) { scaleOf(d); scaled = true; }
        out.lossSurface = [];
        for (let iy = 0; iy < L.resolution; iy++) {
          const row: number[] = [];
          const bb = L.bMin + (iy / (L.resolution - 1)) * (L.bMax - L.bMin);
          for (let ix = 0; ix < L.resolution; ix++) {
            const ww = L.wMin + (ix / (L.resolution - 1)) * (L.wMax - L.wMin);
            row.push(lossAt(d, ww, bb));
          }
          out.lossSurface.push(row);
        }
      }
      return out;
    },
    dispose() {},
  };
  return h;
}

// ---------- 소형 MLP ----------
const act = {
  relu: (v: number) => Math.max(0, v), reluD: (o: number) => (o > 0 ? 1 : 0),
  tanh: Math.tanh, tanhD: (o: number) => 1 - o * o,
  sigmoid: (v: number) => 1 / (1 + Math.exp(-v)), sigmoidD: (o: number) => o * (1 - o),
};
function makeMLP(config: ModelConfig): ModelHandle {
  const cfg: ModelConfig = { learningRate: 0.03, l2: 0, loss: 'crossentropy', layers: [{ units: 8, activation: 'relu' }], ...config };
  let W: number[][][] = [], B: number[][] = [], arch: number[] = [];
  let epoch = 0;
  let st = { mean: [0, 0], std: [1, 1] };
  const r = rng(cfg.seed ?? 3);
  const init = (d: TabularDataset) => {
    st = stats(d);
    arch = [d.features.length, ...(cfg.layers ?? []).map((l) => l.units), nClasses(d)];
    W = []; B = [];
    for (let l = 1; l < arch.length; l++) {
      const s = Math.sqrt(2 / arch[l - 1]);
      W.push(Array.from({ length: arch[l] }, () => Array.from({ length: arch[l - 1] }, () => gauss(r) * s)));
      B.push(Array(arch[l]).fill(0));
    }
  };
  const forward = (x: number[]) => {
    const outs: number[][] = [x.map((v, i) => (v - st.mean[i]) / st.std[i])];
    for (let l = 0; l < W.length; l++) {
      const prev = outs[l];
      const z = W[l].map((row, j) => row.reduce((s, w, i) => s + w * prev[i], B[l][j]));
      if (l === W.length - 1) {
        const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0);
        outs.push(e.map((v) => v / s));
      } else {
        const a = cfg.layers![l].activation;
        outs.push(z.map(act[a]));
      }
    }
    return outs;
  };
  const lossOf = (d: TabularDataset) => {
    let L = 0;
    for (const row of d.rows) L -= Math.log(Math.max(forward(row.x).at(-1)![row.y], 1e-9));
    return L / Math.max(1, d.rows.length);
  };
  const predictSync = (x: number[]): Prediction => {
    const p = forward(x).at(-1)!;
    return { value: p.indexOf(Math.max(...p)), probs: p };
  };
  const doEpoch = (d: TabularDataset, val?: TabularDataset): StepInfo => {
    if (!W.length) init(d);
    const lr = cfg.learningRate ?? 0.03, l2 = cfg.l2 ?? 0;
    const order = shuffle(d.rows, r);
    const bs = 16;
    for (let s0 = 0; s0 < order.length; s0 += bs) {
      const gW = W.map((m) => m.map((row) => row.map(() => 0)));
      const gB = B.map((v) => v.map(() => 0));
      const batch = order.slice(s0, s0 + bs);
      for (const row of batch) {
        const outs = forward(row.x);
        let delta = outs.at(-1)!.map((p, j) => p - (j === row.y ? 1 : 0));
        for (let l = W.length - 1; l >= 0; l--) {
          const prev = outs[l];
          for (let j = 0; j < W[l].length; j++) {
            gB[l][j] += delta[j];
            for (let i = 0; i < prev.length; i++) gW[l][j][i] += delta[j] * prev[i];
          }
          if (l > 0) {
            const a = cfg.layers![l - 1].activation;
            const dfn = act[`${a}D` as 'reluD'];
            delta = prev.map((o, i) => W[l].reduce((s, wr, j) => s + wr[i] * delta[j], 0) * dfn(o));
          }
        }
      }
      for (let l = 0; l < W.length; l++)
        for (let j = 0; j < W[l].length; j++) {
          B[l][j] -= (lr * gB[l][j]) / batch.length;
          for (let i = 0; i < W[l][j].length; i++) W[l][j][i] -= lr * (gW[l][j][i] / batch.length + l2 * W[l][j][i]);
        }
    }
    epoch++;
    const tr = evalWith(d, predictSync);
    const out: StepInfo = { epoch, loss: lossOf(d), accuracy: tr.accuracy };
    if (val) { out.valLoss = lossOf(val); out.valAccuracy = evalWith(val, predictSync).accuracy; }
    return out;
  };
  const h: ModelHandle = {
    type: 'mlp', config: cfg,
    configure: (p) => Object.assign(cfg, p),
    async fit(data, opts) {
      const d = asTable(data);
      let s: StepInfo = { epoch };
      for (let i = 0; i < (opts?.epochs ?? 50); i++) {
        if (opts?.signal?.aborted) break;
        s = doEpoch(d, opts?.validation as TabularDataset | undefined);
        opts?.onStep?.(s);
        await tick();
      }
      return s;
    },
    async step(data, opts) { return doEpoch(asTable(data), opts?.validation as TabularDataset | undefined); },
    async predict(x) { return predictSync(x as number[]); },
    evaluate: async (data) => evalWith(asTable(data), predictSync),
    async inspect(req) {
      const out: Inspection = { type: 'mlp', architecture: arch.length ? arch : undefined, weights: W };
      if (req?.grid && W.length) Object.assign(out, gridWith(req.grid, predictSync));
      if (req?.activationsFor && W.length) out.activations = forward(req.activationsFor);
      return out;
    },
    dispose() {},
  };
  return h;
}

// ---------- 이미지 전이학습 (가짜: 축소 픽셀 + 색 히스토그램 특징 → 최근접 중심) ----------
function features(img: ImageInput): number[] {
  const g = 6, f: number[] = [];
  for (let gy = 0; gy < g; gy++)
    for (let gx = 0; gx < g; gx++) {
      let rr = 0, gg = 0, bb = 0, n = 0;
      for (let y = Math.floor((gy * img.height) / g); y < Math.floor(((gy + 1) * img.height) / g); y += 2)
        for (let x = Math.floor((gx * img.width) / g); x < Math.floor(((gx + 1) * img.width) / g); x += 2) {
          const i = (y * img.width + x) * 4;
          rr += img.data[i]; gg += img.data[i + 1]; bb += img.data[i + 2]; n++;
        }
      f.push(rr / n / 255, gg / n / 255, bb / n / 255);
    }
  return f;
}
function makeTransfer(config: ModelConfig): ModelHandle {
  let centers: number[][] = [];
  let names: string[] = [];
  const predictSync = (img: ImageInput): Prediction => {
    if (!centers.length) throw new Error('먼저 학습해야 해요');
    const f = features(img);
    const d = centers.map((c) => Math.sqrt(c.reduce((s, v, i) => s + (v - f[i]) ** 2, 0)));
    const sc = d.map((v) => Math.exp(-v * 4));
    const s = sc.reduce((a, b) => a + b, 0);
    const probs = sc.map((v) => v / s);
    return { value: probs.indexOf(Math.max(...probs)), probs };
  };
  const h: ModelHandle = {
    type: 'transfer', config: { ...config },
    configure: () => {},
    async fit(data, opts) {
      const d = data as ImageDataset;
      if (d.kind !== 'image') throw new Error('사진 데이터가 필요해요');
      const usable = d.classes.filter((c) => c.samples.length);
      if (usable.length < 2) throw new Error('사진이 있는 분류가 2개 이상 필요해요');
      names = usable.map((c) => c.name);
      centers = usable.map((c) => {
        const fs = c.samples.map(features);
        return fs[0].map((_, i) => fs.reduce((s, v) => s + v[i], 0) / fs.length);
      });
      let ok = 0, n = 0;
      usable.forEach((c, ci) => c.samples.forEach((s) => { n++; if (predictSync(s).value === ci) ok++; }));
      const s: StepInfo = { epoch: 1, accuracy: ok / n, loss: 1 - ok / n };
      opts?.onStep?.(s);
      return s;
    },
    step(data) { return h.fit(data); },
    async predict(x) { return predictSync(x as ImageInput); },
    async evaluate() { return { count: 0 }; },
    async inspect() { return { type: 'transfer', architecture: [names.length] }; },
    dispose() {},
  };
  return h;
}

export const mockEngine: MLEngine = {
  name: 'mock',
  async loadSample(name: SampleName) {
    if (name === 'fruit') return sampleFruit();
    if (name === 'study') return sampleStudy();
    // 그 밖의 예제는 콘텐츠 파일을 그대로 읽는다
    const j = await (await fetch(`${import.meta.env.BASE_URL}content/${['pets', 'foot_height', 'walk_steps', 'sleep_habits', 'lunch_waste', 'snack_weather', 'menu_survey'].includes(name) ? 'middle' : ['fruit_cards', 'animal_cards', 'apples_red_only', 'apples_mixed', 'icecream_days', 'noise_story'].includes(name) ? 'elementary' : 'high'}/datasets/${name}.json`)).json();
    const classes: string[] | undefined = j.classes;
    return { kind: 'table', name: j.title ?? name, features: j.features, label: j.label, task: classes ? 'classification' : 'regression', classNames: classes,
      rows: j.rows.map((r: { x: number[]; y: number | string }) => ({ x: r.x, y: typeof r.y === 'string' ? classes!.indexOf(r.y) : r.y })) } as TabularDataset;
  },
  async generate(kind, o) {
    if (kind.startsWith('gate_')) return gate(kind as 'gate_and');
    return generate(kind, o.n, o.noise, o.seed);
  },
  async minmax(ds, st) { return minmax(ds, st); },
  async addProductFeature(ds, a, b) { return addProduct(ds, a, b); },
  featureStats,
  async parseCSV(text, o) { return parseCSV(text, o?.name, o?.label); },
  async selectFeatures(ds, feats, label) {
    if (!ds.raw) {
      const idx = feats.map((f) => ds.features.indexOf(f));
      if (idx.some((i) => i < 0)) throw new Error('없는 특징 이름이 있어요');
      return { ...ds, features: feats, rows: ds.rows.map((r) => ({ x: idx.map((i) => r.x[i]), y: r.y })) };
    }
    return buildFromRaw(ds.name, ds.raw, feats, label ?? ds.label);
  },
  async split(ds, ratio, seed = 5) {
    const s = shuffle(ds.rows, rng(seed));
    const k = Math.round(s.length * ratio);
    return { train: { ...ds, rows: s.slice(0, k) }, test: { ...ds, rows: s.slice(k) } };
  },
  async normalize(ds, given) {
    const st = given ?? stats(ds);
    return { stats: st, data: { ...ds, rows: ds.rows.map((r) => ({ x: r.x.map((v, i) => (v - st.mean[i]) / st.std[i]), y: r.y })) } };
  },
  async take(ds, n, seed = 9) {
    return { ...ds, rows: shuffle(ds.rows, rng(seed)).slice(0, Math.max(2, n)) };
  },
  async subsample(ds, ratio, seed = 9) {
    const s = shuffle(ds.rows, rng(seed));
    return { ...ds, rows: s.slice(0, Math.max(2, Math.round(s.length * ratio))) };
  },
  async createModel(type: ModelType, config: ModelConfig) {
    if (type === 'knn') return makeKNN(config);
    if (type === 'linear') return makeLinear(config);
    if (type === 'mlp' && config.shortcut === undefined) return makeMLP(config);
    if (type === 'tree') return makeTree(config);
    if (type === 'perceptron' || type === 'logistic') return makeLinearClassifier(type, config);
    if (type === 'kmeans') return makeKMeans(config);
    if (type === 'mlp' && config.shortcut !== undefined) {
      // T3 (표 데이터 + 지름길): 엔진은 mlp 에 shortcut 을 켜고, 가짜 엔진은 층 블록 신경망으로 흉내 낸다
      const [first, ...rest] = config.layers ?? [];
      const blocks: LayerBlock[] = first ? [{ kind: 'dense', units: first.units, activation: first.activation }] : [];
      for (const l of rest) {
        const last = blocks[blocks.length - 1];
        if (last?.kind === 'residual' && last.filters === l.units) last.repeat = (last.repeat ?? 1) + 1;
        else blocks.push({ kind: 'residual', filters: l.units, shortcut: !!config.shortcut, repeat: 1 });
      }
      return createTrackModel('cnn', { ...config, blocks })!;
    }
    const t = createTrackModel(type, config);
    if (t) return t;
    return makeTransfer(config);
  },

  // ---------- v0.4 모델 역사 트랙 ----------
  async generatePixels(_kind, o) { return makeShapeCrops(o.n, o.seed, o.size ?? 16, o.noise ?? 0.15); },
  async generateDetection(o) { return makeScenes(o.n, o.seed, o.size ?? 64, o.maxObjects ?? 3); },
  async loadPixels(name) {
    if (name === 'digits') return (await loadDigitSprite().catch((e) => { console.warn('손글씨 파일을 못 읽어 합성 숫자로', e); return undefined; })) ?? makeDigits(3000);
    if (name === 'shapes') return makeScenes(600);
    throw new Error(`'${name}' 이미지 데이터가 없어요.`);
  },
  async textToSequences(text, o) { return textToSequences(text, o); },
  async generateSequenceTask(kind, o) { return sequenceTask(kind, o); },
  async splitAny(ds, ratio, seed) { return splitAny(ds, ratio, seed); },
  async shiftPixels(ds, px, seed) { return shiftPixels(ds, px, seed); },
  iou,
  nms,
  async scanWindows(model, image, o) { return scanWindows(model, image, o); },
};
