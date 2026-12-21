/**
 * 1순위 확장용 가짜 모델 (계약 v0.3): 결정트리, 퍼셉트론, k-평균, 로지스틱 회귀, minmax, 특징 곱, 논리 게이트.
 * 실제 엔진이 이 모델을 아직 모를 때 engine/index.ts 가 대신 쓴다.
 */
import type {
  Dataset, EvalResult, FeatureStat, InspectRequest, Inspection, ModelConfig, ModelHandle, Prediction, StepInfo, TabularDataset, TreeNode,
} from './types';

const tick = () => new Promise<void>((r) => setTimeout(r, 0));
function table(d: Dataset): TabularDataset {
  if (d.kind !== 'table') throw new Error('표 데이터가 필요해요');
  if (!d.rows.length) throw new Error('데이터가 비어 있어요');
  return d;
}
const nCls = (d: TabularDataset) => d.classNames?.length ?? Math.max(...d.rows.map((r) => r.y)) + 1;

function evalWith(d: TabularDataset, pred: (x: number[]) => Prediction): EvalResult {
  const nc = nCls(d);
  const confusion = Array.from({ length: nc }, () => Array(nc).fill(0));
  let ok = 0;
  for (const r of d.rows) { const p = pred(r.x).value; confusion[r.y][p]++; if (p === r.y) ok++; }
  return { accuracy: ok / d.rows.length, confusion, count: d.rows.length, classNames: d.classNames };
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

// ---------- 결정트리 (지니) ----------
export function makeTree(config: ModelConfig): ModelHandle {
  const cfg: ModelConfig = { maxDepth: 3, ...config };
  let root: TreeNode | null = null;
  let nc = 2;
  const gini = (c: number[], n: number) => 1 - c.reduce((s, v) => s + (v / n) ** 2, 0);
  const counts = (rows: TabularDataset['rows']) => { const c = Array(nc).fill(0); rows.forEach((r) => c[r.y]++); return c; };
  const build = (rows: TabularDataset['rows'], depth: number): TreeNode => {
    const c = counts(rows);
    const node: TreeNode = { gini: gini(c, rows.length), samples: rows.length, counts: c, prediction: c.indexOf(Math.max(...c)) };
    if (depth >= (cfg.maxDepth ?? 3) || node.gini === 0 || rows.length < 2) return node;
    let best = { g: node.gini, f: -1, t: 0 };
    for (let f = 0; f < rows[0].x.length; f++) {
      const vals = [...new Set(rows.map((r) => r.x[f]))].sort((a, b) => a - b);
      for (let i = 0; i < vals.length - 1; i++) {
        const t = (vals[i] + vals[i + 1]) / 2;
        const L = rows.filter((r) => r.x[f] <= t), R = rows.filter((r) => r.x[f] > t);
        const g = (L.length * gini(counts(L), L.length) + R.length * gini(counts(R), R.length)) / rows.length;
        if (g < best.g - 1e-12) best = { g, f, t };
      }
    }
    if (best.f < 0) return node;
    node.feature = best.f; node.threshold = best.t;
    node.left = build(rows.filter((r) => r.x[best.f] <= best.t), depth + 1);
    node.right = build(rows.filter((r) => r.x[best.f] > best.t), depth + 1);
    return node;
  };
  const predictSync = (x: number[]): Prediction => {
    if (!root) throw new Error('먼저 학습해야 해요');
    let n = root;
    while (n.feature !== undefined) n = x[n.feature] <= n.threshold! ? n.left! : n.right!;
    return { value: n.prediction, probs: n.counts.map((v) => v / n.samples) };
  };
  const h: ModelHandle = {
    type: 'tree', config: cfg,
    configure: (p) => Object.assign(cfg, p),
    async fit(data) {
      const d = table(data); nc = nCls(d);
      root = build(d.rows, 0);
      const s: StepInfo = { epoch: 1, accuracy: evalWith(d, predictSync).accuracy };
      return s;
    },
    step(data) { return h.fit(data); },
    async predict(x) { return predictSync(x as number[]); },
    evaluate: async (d) => evalWith(table(d), predictSync),
    async inspect(req) {
      const out: Inspection = { type: 'tree', tree: root ?? undefined };
      if (req?.grid && root) Object.assign(out, gridWith(req.grid, predictSync));
      return out;
    },
    dispose() {},
  };
  return h;
}

// ---------- 퍼셉트론 / 로지스틱 회귀 (z = w·x + b) ----------
export function makeLinearClassifier(kind: 'perceptron' | 'logistic', config: ModelConfig): ModelHandle {
  const cfg: ModelConfig = { learningRate: 0.1, ...config };
  let w: number[] | null = config.weights ? [...config.weights] : null;
  let b = config.bias ?? 0;
  let epoch = 0;
  const sig = (z: number) => 1 / (1 + Math.exp(-z));
  const z = (x: number[]) => x.reduce((s, v, i) => s + v * (w?.[i] ?? 0), b);
  const predictSync = (x: number[]): Prediction => {
    const zz = z(x);
    if (kind === 'perceptron') { const v = zz > 0 ? 1 : 0; return { value: v, probs: v ? [0, 1] : [1, 0] }; }
    const p = sig(zz);
    return { value: p >= 0.5 ? 1 : 0, probs: [1 - p, p] };
  };
  const lossOf = (d: TabularDataset) => kind === 'perceptron'
    ? d.rows.filter((r) => predictSync(r.x).value !== r.y).length / d.rows.length
    : d.rows.reduce((s, r) => { const p = Math.min(1 - 1e-9, Math.max(1e-9, sig(z(r.x)))); return s - (r.y ? Math.log(p) : Math.log(1 - p)); }, 0) / d.rows.length;
  const doEpoch = (d: TabularDataset, val?: TabularDataset): StepInfo => {
    if (nCls(d) > 2) throw new Error(kind === 'perceptron' ? '퍼셉트론은 두 종류만 나눌 수 있어요.' : '이 모델은 두 종류를 나누는 데 써요.');
    if (!w) w = Array(d.features.length).fill(0);
    const lr = cfg.learningRate ?? 0.1;
    if (kind === 'perceptron') {
      for (const r of d.rows) { const e = r.y - predictSync(r.x).value; if (e) { w = w.map((v, i) => v + lr * e * r.x[i]); b += lr * e; } }
    } else {
      const gw = Array(w.length).fill(0); let gb = 0;
      for (const r of d.rows) { const e = sig(z(r.x)) - r.y; r.x.forEach((v, i) => (gw[i] += e * v / d.rows.length)); gb += e / d.rows.length; }
      w = w.map((v, i) => v - lr * gw[i]); b -= lr * gb;
    }
    epoch++;
    const s: StepInfo = { epoch, loss: lossOf(d), accuracy: evalWith(d, predictSync).accuracy };
    if (val) { s.valLoss = lossOf(val); s.valAccuracy = evalWith(val, predictSync).accuracy; }
    return s;
  };
  const h: ModelHandle = {
    type: kind, config: cfg,
    configure(p) { Object.assign(cfg, p); if (p.weights) w = [...p.weights]; if (p.bias !== undefined) b = p.bias; },
    async fit(data, opts) {
      const d = table(data);
      let s: StepInfo = { epoch };
      for (let i = 0; i < (opts?.epochs ?? 50); i++) {
        if (opts?.signal?.aborted) break;
        s = doEpoch(d, opts?.validation as TabularDataset | undefined);
        opts?.onStep?.(s);
        if (i % 5 === 0) await tick();
      }
      return s;
    },
    async step(data, opts) { return doEpoch(table(data), opts?.validation as TabularDataset | undefined); },
    async predict(x) { return predictSync(x as number[]); },
    evaluate: async (d) => { const t = table(d); if (!w) w = Array(t.features.length).fill(0); return evalWith(t, predictSync); },
    async inspect(req) {
      const out: Inspection = { type: kind, linearModel: { weights: [...(w ?? [])], bias: b } };
      if (req?.grid && w) Object.assign(out, gridWith(req.grid, predictSync));
      return out;
    },
    dispose() {},
  };
  return h;
}

// ---------- k-평균 ----------
export function makeKMeans(config: ModelConfig): ModelHandle {
  const cfg: ModelConfig = { clusters: 3, seed: 7, ...config };
  let C: number[][] = [];
  let A: number[] = [];
  const path: number[][][] = [];
  let epoch = 0;
  const d2 = (a: number[], b: number[]) => a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0);
  const nearest = (x: number[]) => { let bi = 0, bd = Infinity; C.forEach((c, i) => { const d = d2(x, c); if (d < bd) { bd = d; bi = i; } }); return bi; };
  const init = (d: TabularDataset) => {
    let s = cfg.seed ?? 7;
    const r = () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
    const k = Math.min(cfg.clusters ?? 3, d.rows.length);
    const idx = new Set<number>();
    while (idx.size < k) idx.add(Math.floor(r() * d.rows.length));
    C = [...idx].map((i) => [...d.rows[i].x]);
    A = d.rows.map((row) => nearest(row.x));
    path.length = 0; path.push(C.map((c) => [...c]));
  };
  const inertia = (d: TabularDataset) => d.rows.reduce((s, row, i) => s + d2(row.x, C[A[i]]), 0);
  const doStep = (d: TabularDataset): StepInfo => {
    if (!C.length) init(d);
    const before = JSON.stringify(C);
    A = d.rows.map((row) => nearest(row.x));
    C = C.map((c, k) => {
      const mem = d.rows.filter((_, i) => A[i] === k);
      return mem.length ? c.map((_, j) => mem.reduce((s, m) => s + m.x[j], 0) / mem.length) : c;
    });
    A = d.rows.map((row) => nearest(row.x));
    path.push(C.map((c) => [...c]));
    epoch++;
    return { epoch, loss: inertia(d), converged: before === JSON.stringify(C) };
  };
  const h: ModelHandle = {
    type: 'kmeans', config: cfg,
    configure: (p) => Object.assign(cfg, p),
    async fit(data, opts) {
      const d = table(data);
      let s: StepInfo = { epoch };
      for (let i = 0; i < (opts?.epochs ?? 20); i++) { s = doStep(d); opts?.onStep?.(s); if (s.converged) break; }
      return s;
    },
    async step(data) { return doStep(table(data)); },
    async predict(x) { return { value: nearest(x as number[]) }; },
    async evaluate(d) {
      const t = table(d);
      // 정답이 있으면 군집마다 가장 많은 정답으로 맞춘 비율(참고용)
      const k = C.length, nc = nCls(t);
      const cnt = Array.from({ length: k }, () => Array(nc).fill(0));
      t.rows.forEach((r) => cnt[nearest(r.x)][r.y]++);
      const ok = cnt.reduce((s, row) => s + Math.max(...row), 0);
      return { accuracy: ok / t.rows.length, count: t.rows.length };
    },
    async inspect() {
      return { type: 'kmeans', centroids: C.map((c) => [...c]), assignments: [...A], centroidPath: path.map((p) => p.map((c) => [...c])) };
    },
    dispose() {},
  };
  return h;
}

// ---------- 데이터 ----------
export function gate(kind: 'gate_and' | 'gate_or' | 'gate_nand' | 'gate_xor'): TabularDataset {
  const f = { gate_and: (a: number, b: number) => a & b, gate_or: (a: number, b: number) => a | b, gate_nand: (a: number, b: number) => 1 - (a & b), gate_xor: (a: number, b: number) => a ^ b }[kind];
  const rows = [[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b]) => ({ x: [a, b], y: f(a, b) }));
  const name = { gate_and: 'AND', gate_or: 'OR', gate_nand: 'NAND', gate_xor: 'XOR' }[kind];
  return { kind: 'table', name: `${name} 진리표`, features: ['입력1', '입력2'], label: '출력', task: 'classification', classNames: ['0', '1'], rows };
}

export function minmax(ds: TabularDataset, given?: { min: number[]; max: number[] }) {
  const m = ds.features.length;
  const st = given ?? {
    min: Array.from({ length: m }, (_, i) => Math.min(...ds.rows.map((r) => r.x[i]))),
    max: Array.from({ length: m }, (_, i) => Math.max(...ds.rows.map((r) => r.x[i]))),
  };
  return { stats: st, data: { ...ds, rows: ds.rows.map((r) => ({ ...r, x: r.x.map((v, i) => (v - st.min[i]) / ((st.max[i] - st.min[i]) || 1)) })) } };
}

export function addProduct(ds: TabularDataset, a: string, b: string): TabularDataset {
  const ia = ds.features.indexOf(a), ib = ds.features.indexOf(b);
  if (ia < 0 || ib < 0) throw new Error(`'${ia < 0 ? a : b}' 특징이 없어요`);
  return { ...ds, raw: undefined, features: [...ds.features, `${a}×${b}`], rows: ds.rows.map((r) => ({ ...r, x: [...r.x, r.x[ia] * r.x[ib]] })) };
}

export function featureStats(ds: TabularDataset): FeatureStat[] {
  return ds.features.map((name, i) => {
    const v = ds.rows.map((r) => r.x[i]);
    const mean = v.reduce((s, x) => s + x, 0) / v.length;
    const std = Math.sqrt(v.reduce((s, x) => s + (x - mean) ** 2, 0) / v.length);
    return { name, mean, std, min: Math.min(...v), max: Math.max(...v) };
  });
}
