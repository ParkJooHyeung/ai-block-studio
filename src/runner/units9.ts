/**
 * 9단원 프로젝트 블록 + H8(필터)·H14(교차검증): 문제 정의 카드, 기준 모델, 정밀도·재현율·F1, 가중,
 * 교차검증, 시드/값 반복, 결과 표, 회귀 오차, 보고서, 데모 화면, 그림판·필터.
 */
import type { EvalResult, ModelHandle, Prediction, StepInfo, TabularDataset } from '../engine/types';
import type { PlanStep } from './plan';
import type { TrackCtx, TrackHooks } from './track';

export interface PlanCard { problem: string; user: string; metric: string; target: number; value?: number }
export interface RecordRow { name: string; mean: number; std: number; runs: number; scores: number[] }
export interface DemoState { features: string[]; classNames?: string[]; task: string; note?: string; plan?: PlanCard; defaults: number[]; ranges: [number, number][]; title: string; normalized: boolean }
export interface Units9Result {
  plan?: PlanCard;
  metricsPRF?: { precision: number; recall: number; f1: number; accuracy: number; positive: string; tp: number; fp: number; fn: number; tn: number };
  regression?: { rows: { name: string; mae: number; rmse: number }[] };
  cv?: { folds: number; scores: number[]; mean: number; std: number; model: string };
  records?: RecordRow[];
  showRecords?: boolean;
  report?: { format: 'html' | 'pdf'; html: string; name: string };
  demo?: DemoState;
  filter?: { image: number[]; w: number[]; out: number[]; size: number };
  drawPad?: boolean;
}

/** 그림판에 그린 그림 (28×28, 0~1). 비어 있으면 기본 그림 */
export const drawStore: { image?: number[] } = {};
/** 데모 화면이 쓰는 마지막 모델 */
export const demoStore: { model?: ModelHandle } = {};

interface U9 {
  plan?: PlanCard;
  spec?: { type: 'knn' | 'tree' | 'linear' | 'dummy'; config: Record<string, unknown>; label: string };
  raw?: TabularDataset;
  normalize?: boolean;
  seed?: number;
  lastCv?: { scores: number[]; mean: number; std: number };
  records: Map<string, number[]>;
  note?: string;
  regRows: { name: string; mae: number; rmse: number }[];
  filterW?: number[];
  image?: number[];
}
type Ctx = TrackCtx & { u9?: U9; data?: TabularDataset; train?: TabularDataset; test?: TabularDataset; val?: TabularDataset; model?: ModelHandle; normalized?: boolean; history?: StepInfo[] };

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / (a.length || 1);
const std = (a: number[]) => { const m = mean(a); return Math.sqrt(mean(a.map((x) => (x - m) ** 2))); };
function rng(seed: number) {
  let t = (seed + 0x6d2b79f5) >>> 0;
  return () => { t = (t + 0x6d2b79f5) >>> 0; let r = Math.imul(t ^ (t >>> 15), 1 | t); r ^= r + Math.imul(r ^ (r >>> 7), 61 | r); return ((r ^ (r >>> 14)) >>> 0) / 4294967296; };
}
const withRows = (d: TabularDataset, rows: TabularDataset['rows']): TabularDataset => ({ ...d, rows });

/** 표 데이터용 간단한 모델: 기준(늘 같은 답)과 여러 특징 최소제곱 직선 */
export class LocalModel {
  readonly type: string;
  config: Record<string, unknown>;
  private w: number[] = [];
  private b = 0;
  private constant = 0;
  private cls = 0;
  task = 'regression';
  constructor(kind: 'dummy' | 'ols', private answer = 'mean') {
    this.type = kind === 'dummy' ? 'dummy' : 'linear';
    this.config = { answer };
  }
  async fit(d: TabularDataset): Promise<StepInfo> {
    this.task = d.task;
    if (this.type === 'dummy') {
      if (d.task === 'regression') this.constant = mean(d.rows.map((r) => r.y));
      else {
        const names = d.classNames ?? [];
        let k = names.indexOf(this.answer);
        if (k < 0) { const c = new Array(Math.max(names.length, 2)).fill(0); d.rows.forEach((r) => c[r.y]++); k = c.indexOf(Math.max(...c)); }
        this.cls = k;
      }
    } else {
      const p = d.features.length + 1;
      const A = Array.from({ length: p }, () => new Array(p + 1).fill(0));
      for (const r of d.rows) { const z = [...r.x, 1]; for (let i = 0; i < p; i++) { for (let j = 0; j < p; j++) A[i][j] += z[i] * z[j]; A[i][p] += z[i] * r.y; } }
      for (let i = 0; i < p; i++) A[i][i] += 1e-9;
      for (let c = 0; c < p; c++) {
        let piv = c;
        for (let r = c + 1; r < p; r++) if (Math.abs(A[r][c]) > Math.abs(A[piv][c])) piv = r;
        [A[c], A[piv]] = [A[piv], A[c]];
        for (let r = 0; r < p; r++) { if (r === c) continue; const f = A[r][c] / A[c][c]; for (let k = c; k <= p; k++) A[r][k] -= f * A[c][k]; }
      }
      const sol = A.map((row, i) => row[p] / row[i]);
      this.w = sol.slice(0, -1);
      this.b = sol[p - 1];
    }
    const mse = d.task === 'regression' ? mean(d.rows.map((r) => (this.raw(r.x) - r.y) ** 2)) : undefined;
    return { epoch: 1, loss: mse ?? 0 };
  }
  private raw(x: number[]) { return this.type === 'dummy' ? (this.task === 'regression' ? this.constant : this.cls) : x.reduce((s, v, i) => s + v * this.w[i], this.b); }
  async predict(x: number[]): Promise<Prediction> { return { value: this.raw(x) }; }
  async step(d: TabularDataset) { return this.fit(d); }
  async evaluate(d: TabularDataset): Promise<EvalResult> {
    if (d.task === 'regression') return { mse: mean(d.rows.map((r) => (this.raw(r.x) - r.y) ** 2)), count: d.rows.length };
    const n = d.classNames?.length ?? 2;
    const conf = Array.from({ length: n }, () => new Array(n).fill(0));
    d.rows.forEach((r) => conf[r.y][this.cls]++);
    return { accuracy: d.rows.filter((r) => r.y === this.cls).length / (d.rows.length || 1), confusion: conf, count: d.rows.length, classNames: d.classNames };
  }
  async inspect() { return { weights: this.w, bias: this.b, params: { w: this.w[0] ?? 0, b: this.b }, path: [{ w: this.w[0] ?? 0, b: this.b, loss: 0 }] }; }
  configure() {}
  dispose() {}
}

/** VAR 바꾸기: 이름이 VAR 인 칸은 값으로, 글자 칸의 {VAR} 는 값으로 */
function substitute(steps: PlanStep[], v: string, val: number): PlanStep[] {
  return steps.map((s) => ({
    ...s,
    args: Object.fromEntries(Object.entries(s.args).map(([k, x]) => [k, k === v ? val : typeof x === 'string' && x.includes(`{${v}}`) ? (x.trim() === `{${v}}` ? val : x.split(`{${v}}`).join(String(val))) : x])),
    body: s.body ? Object.fromEntries(Object.entries(s.body).map(([k, b]) => [k, substitute(b, v, val)])) : s.body,
  }));
}

export async function execU9(s: PlanStep, c: Ctx, h: TrackHooks & { runBody?: (steps: PlanStep[]) => Promise<void> }): Promise<boolean> {
  const a = s.args;
  const u: U9 = (c.u9 ??= { records: new Map(), regRows: [] });
  const m = c.trackMetrics;
  const e = h.engine;
  const tableOf = () => c.data ?? h.fail(s, '먼저 데이터를 불러와야 해요.');
  const positiveOf = (d: TabularDataset) => {
    const names = d.classNames ?? ['0', '1'];
    const cnt = new Array(names.length).fill(0);
    (c.data ?? d).rows.forEach((r) => cnt[r.y]++);
    return cnt.indexOf(Math.min(...cnt)); // 드문 클래스 = 양성
  };
  const updatePlan = (metric: string, v: number) => {
    if (u.plan && u.plan.metric === metric) {
      u.plan.value = v;
      h.panel((p) => ({ ...p, plan: { ...u.plan! } }));
    }
  };

  switch (s.op) {
    // ---------- 데이터 흐름 추적 (원래 처리로 넘김) ----------
    case 'data_sample': case 'data_csv': case 'data_generate':
      Object.assign(u, { raw: undefined, normalize: false, spec: undefined });
      return false;
    case 'data_features':
      u.raw = undefined;
      return false;
    case 'data_normalize':
      if (!c.train && c.data && !c.normalized) { u.raw = c.data; u.normalize = true; }
      return false;
    case 'model_knn':
      u.spec = { type: 'knn', config: { k: Number(a.K) }, label: `KNN K=${a.K}` };
      return false;
    case 'model_tree':
      u.spec = { type: 'tree', config: { maxDepth: Number(a.DEPTH) }, label: `트리 깊이 ${a.DEPTH}` };
      return false;
    case 'model_linear': {
      const d = tableOf();
      u.spec = { type: 'linear', config: {}, label: '선형 회귀' };
      if (d.task === 'regression' && d.features.length > 1) {
        c.model = new LocalModel('ols') as unknown as ModelHandle;
        c.history = [];
        return true;
      }
      return false;
    }

    // ---------- 9단원 ----------
    case 'plan_problem': {
      u.plan = { problem: String(a.PROBLEM), user: String(a.USER), metric: String(a.METRIC), target: Number(a.TARGET) };
      h.panel((p) => ({ ...p, plan: { ...u.plan! } }));
      return true;
    }
    case 'model_dummy': {
      tableOf();
      const ans = String(a.CLASS ?? 'mean').trim();
      c.model = new LocalModel('dummy', ans) as unknown as ModelHandle;
      c.history = [];
      u.spec = { type: 'dummy', config: { answer: ans }, label: ans === 'mean' ? '늘 평균' : `늘 ${ans}` };
      return true;
    }
    case 'data_weight': {
      const tr = c.train ?? h.fail(s, "먼저 '훈련/테스트 나누기'로 나눠야 해요 (시험 데이터는 늘리지 않아요).");
      const k = (tr.classNames ?? []).indexOf(String(a.CLASS).trim());
      if (k < 0) h.fail(s, `'${a.CLASS}' 클래스가 없어요. 있는 클래스: ${(tr.classNames ?? []).join(', ')}`);
      const times = Math.max(1, Number(a.TIMES));
      const extra = tr.rows.filter((r) => r.y === k);
      const rows = [...tr.rows];
      for (let t = 1; t < times; t++) rows.push(...extra);
      c.train = withRows(tr, rows);
      h.preview(s.id, `${a.CLASS} ${extra.length}개 → ${extra.length * times}개`);
      return true;
    }
    case 'eval_metrics': {
      const mdl = c.model ?? h.fail(s, '먼저 모델을 학습해야 해요.');
      const set = c.test ?? c.val ?? c.train ?? tableOf();
      if (set.task !== 'classification') h.fail(s, "정밀도·재현율은 분류 데이터에서 써요. 숫자 예측은 '회귀 오차 보기'를 써요.");
      const pos = positiveOf(set);
      let tp = 0, fp = 0, fn = 0, tn = 0;
      for (const r of set.rows) {
        const pr = await mdl.predict(r.x);
        const yhat = Math.round(Number(pr.value));
        if (yhat === pos && r.y === pos) tp++; else if (yhat === pos) fp++; else if (r.y === pos) fn++; else tn++;
      }
      const precision = tp + fp ? tp / (tp + fp) : 0;
      const recall = tp + fn ? tp / (tp + fn) : 0;
      const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
      const accuracy = (tp + tn) / (set.rows.length || 1);
      Object.assign(m, { precision, recall, f1, testAccuracy: accuracy });
      const positive = set.classNames?.[pos] ?? String(pos);
      h.preview(s.id, `정밀도 ${pct(precision)} · 재현율 ${pct(recall)} · F1 ${f1.toFixed(2)}`);
      h.panel((p) => ({ ...p, metricsPRF: { precision, recall, f1, accuracy, positive, tp, fp, fn, tn }, focus: 'chart' }));
      updatePlan('precision', precision); updatePlan('recall', recall); updatePlan('f1', f1); updatePlan('accuracy', accuracy);
      return true;
    }
    case 'eval_regression': {
      const mdl = c.model ?? h.fail(s, '먼저 모델을 학습해야 해요.');
      const set = c.test ?? c.val ?? c.train ?? tableOf();
      if (set.task !== 'regression') h.fail(s, "회귀 오차는 숫자를 예측하는 데이터에서 써요. 분류는 '정밀도·재현율·F1 보기'를 써요.");
      const err: number[] = [];
      for (const r of set.rows) err.push(Number((await mdl.predict(r.x)).value) - r.y);
      const mae = mean(err.map(Math.abs));
      const rmse = Math.sqrt(mean(err.map((x) => x * x)));
      m.mae = mae;
      const name = u.spec?.label ?? mdl.type;
      u.regRows = [...u.regRows.filter((x) => x.name !== name), { name, mae, rmse }];
      h.preview(s.id, `MAE ${mae.toFixed(2)} · RMSE ${rmse.toFixed(2)}`);
      h.panel((p) => ({ ...p, regression: { rows: u.regRows.slice() }, focus: 'chart' }));
      updatePlan('mae', mae);
      return true;
    }
    case 'eval_cv': {
      const spec = u.spec ?? h.fail(s, '교차검증 앞에 KNN·결정트리·선형·기준 모델 블록이 있어야 해요.');
      const base = u.normalize && u.raw ? u.raw : tableOf();
      const k = Math.max(2, Math.min(Number(a.FOLDS), base.rows.length));
      const r = rng(u.seed ?? 0);
      const idx = base.rows.map((_, i) => i);
      for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      const scores: number[] = [];
      for (let f = 0; f < k; f++) {
        // numpy array_split 처럼 섞은 순서를 앞에서부터 k 조각으로
        const n = idx.length, big = n % k, size = Math.floor(n / k);
        const start = f * size + Math.min(f, big), end = start + size + (f < big ? 1 : 0);
        const testI = new Set(idx.slice(start, end));
        let tr = withRows(base, base.rows.filter((_, i) => !testI.has(i)));
        let te = withRows(base, base.rows.filter((_, i) => testI.has(i)));
        if (u.normalize && u.raw) { const n = await e.normalize(tr); tr = n.data; te = (await e.normalize(te, n.stats)).data; }
        const mdl = spec.type === 'dummy' ? (new LocalModel('dummy', String(spec.config.answer)) as unknown as ModelHandle)
          : spec.type === 'linear' && tr.features.length > 1 ? (new LocalModel('ols') as unknown as ModelHandle)
            : await e.createModel(spec.type, spec.config as never);
        await mdl.fit(tr, { epochs: spec.type === 'linear' ? 50 : 1 });
        const ev = await mdl.evaluate(te);
        scores.push(ev.accuracy ?? -(ev.mse ?? 0));
        (mdl as { dispose?: () => void }).dispose?.();
      }
      u.lastCv = { scores, mean: mean(scores), std: std(scores) };
      m.cvAccuracy = u.lastCv.mean;
      m.cvStd = u.lastCv.std;
      h.preview(s.id, `평균 ${pct(u.lastCv.mean)} ± ${pct(u.lastCv.std)}`);
      h.panel((p) => ({ ...p, cv: { folds: k, scores, mean: u.lastCv!.mean, std: u.lastCv!.std, model: spec.label }, focus: 'chart' }));
      return true;
    }
    case 'exp_record': {
      const cv = u.lastCv ?? h.fail(s, "바로 앞에 '교차검증' 블록이 있어야 해요.");
      const name = String(a.NAME).trim() || '실험';
      u.records.set(name, [...(u.records.get(name) ?? []), ...cv.scores]);
      const rows: RecordRow[] = [...u.records.entries()].map(([n, sc]) => ({ name: n, mean: mean(sc), std: std(sc), runs: sc.length, scores: sc })).sort((x, y) => y.mean - x.mean);
      m.recordsCount = rows.length;
      m.cvAccuracy = rows[0].mean;
      m.cvStd = rows[0].std;
      h.preview(s.id, `${name}: ${pct(mean(u.records.get(name)!))}`);
      h.panel((p) => ({ ...p, records: rows }));
      return true;
    }
    case 'vis_results_table':
      if (!u.records.size) h.warn(s, "'결과 표에 적기' 블록으로 먼저 결과를 적어요.");
      h.panel((p) => ({ ...p, showRecords: true, focus: 'chart' }));
      return true;
    case 'flow_seeds': {
      const n = Math.max(1, Number(a.N));
      const prev = u.seed;
      for (let i = 0; i < n; i++) {
        u.seed = i;
        h.preview(s.id, `시드 ${i + 1}/${n}`);
        await h.runBody!(s.body?.DO ?? []);
      }
      u.seed = prev;
      return true;
    }
    case 'flow_range': {
      const v = String(a.VAR).trim() || 'K';
      const from = Number(a.FROM), to = Number(a.TO);
      const dir = from <= to ? 1 : -1;
      if (Math.abs(to - from) > 200) h.fail(s, '한 번에 200번까지만 반복해요.');
      for (let x = from; dir > 0 ? x <= to : x >= to; x += dir) {
        h.preview(s.id, `${v} = ${x}`);
        await h.runBody!(substitute(s.body?.DO ?? [], v, x));
      }
      return true;
    }
    case 'demo_note':
      u.note = String(a.TEXT);
      h.panel((p) => (p.demo ? { ...p, demo: { ...(p.demo as DemoState), note: u.note } } : p));
      return true;
    case 'demo_mode': {
      const mdl = c.model ?? h.fail(s, '먼저 모델을 학습해야 해요.');
      const d = c.data ?? tableOf();
      if (c.px || c.sq) h.fail(s, '데모 화면은 표 데이터 모델에서 써요.');
      demoStore.model = mdl;
      const cols = d.features.map((_, j) => d.rows.map((r) => r.x[j]).sort((x, y) => x - y));
      const demo: DemoState = {
        features: d.features, classNames: d.classNames, task: d.task, note: u.note, plan: u.plan ? { ...u.plan } : undefined,
        defaults: cols.map((col) => col[Math.floor(col.length / 2)] ?? 0), ranges: cols.map((col) => [col[0] ?? 0, col[col.length - 1] ?? 1]),
        title: u.plan?.problem ?? 'AI 데모', normalized: !!c.normalized,
      };
      h.panel((p) => ({ ...p, demo }));
      return true;
    }
    case 'eval_importance': {
      // 기준·여러 특징 직선 모델은 화면 쪽 모델이라 여기서 섞어 보기 중요도를 잰다
      const mdl = c.model;
      if (!(mdl instanceof LocalModel)) return false;
      const set = c.test ?? c.val ?? c.train ?? tableOf();
      const score = async (d: TabularDataset) => { const ev = await mdl.evaluate(d); return ev.accuracy ?? -Math.sqrt(ev.mse ?? 0); };
      const baseline = await score(set);
      const r = rng(7);
      const features: { name: string; importance: number; std: number }[] = [];
      for (let j = 0; j < set.features.length; j++) {
        const drops: number[] = [];
        for (let rep = 0; rep < 3; rep++) {
          const col = set.rows.map((x) => x.x[j]);
          for (let i = col.length - 1; i > 0; i--) { const k = Math.floor(r() * (i + 1)); [col[i], col[k]] = [col[k], col[i]]; }
          drops.push(baseline - (await score(withRows(set, set.rows.map((x, i) => ({ ...x, x: x.x.map((v, q) => (q === j ? col[i] : v)) }))))));
        }
        features.push({ name: set.features[j], importance: mean(drops), std: std(drops) });
      }
      const top = [...features].sort((x, y) => y.importance - x.importance)[0];
      h.preview(s.id, top ? `가장 중요: ${top.name}` : '');
      h.panel((p) => ({ ...p, importance: { metric: set.task === 'regression' ? 'RMSE 증가' : '정확도 감소', baseline: Math.abs(baseline), features }, focus: 'chart' }));
      return true;
    }
    case 'view_code':
      h.panel((p) => ({ ...p, focus: 'code' }));
      return true;
    case 'export_report': {
      const fmt = a.FORMAT === 'pdf' ? 'pdf' : 'html';
      h.panel((p) => ({ ...p, report: { format: fmt, html: '', name: u.plan?.problem ?? 'AI 프로젝트' } }));
      h.preview(s.id, '결과 칸에서 내려받기');
      return true;
    }
    // ---------- H8 그림판·필터 ----------
    case 'data_draw': {
      u.image = drawStore.image ?? defaultDrawing();
      h.panel((p) => ({ ...p, drawPad: true, filter: p.filter ? { ...(p.filter as object), image: u.image } : undefined }));
      return true;
    }
    case 'filter_edit': {
      u.filterW = [1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => Number(a[`W${i}`]));
      m.filterSum = u.filterW.reduce((x, y) => x + y, 0);
      m.filterCenterMax = u.filterW[4] >= Math.max(...u.filterW) ? 1 : 0;
      h.preview(s.id, `합 ${m.filterSum}`);
      return true;
    }
    case 'vis_filter_result': {
      const img = u.image ?? h.fail(s, "먼저 '그림판에 그리기' 블록이 있어야 해요.");
      const w = u.filterW ?? h.fail(s, "먼저 '필터' 블록이 있어야 해요.");
      h.panel((p) => ({ ...p, filter: { image: img, w, out: convolve(img, w, 28), size: 28 }, focus: 'chart' }));
      return true;
    }
  }
  return false;
}

/** 채움 없이 3×3 합성곱 (28 → 26) */
export function convolve(img: number[], w: number[], n: number) {
  const o = n - 2;
  const out = new Array(o * o).fill(0);
  for (let i = 0; i < o; i++) for (let j = 0; j < o; j++) {
    let s = 0;
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += img[(i + a) * n + j + b] * w[a * 3 + b];
    out[i * o + j] = s;
  }
  return out;
}
/** 기본 그림: 숫자 7 모양 */
export function defaultDrawing() {
  const img = new Array(784).fill(0);
  const dot = (r: number, c: number) => { for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const y = r + a, x = c + b; if (y >= 0 && y < 28 && x >= 0 && x < 28) img[y * 28 + x] = Math.max(img[y * 28 + x], a === 0 && b === 0 ? 1 : 0.6); } };
  for (let x = 7; x <= 21; x++) dot(6, x);
  for (let t = 0; t <= 16; t++) dot(6 + t, Math.round(21 - t * 0.55));
  return img;
}
