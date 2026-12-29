/**
 * 블록 실행기 (F9): 실행 계획을 한 단계씩 엔진 API 로 실행한다.
 * 실행 중 블록 강조, 한 칸 실행, 멈춤, 처음부터, 오류를 블록 옆 말풍선으로.
 */
import { getLevel } from '../level';
import { charEmit } from '../character/bus';
import { noiseToPicture } from '../../engine/src';
import { execUnits, type UnitsResult } from './units';
import type {
  EvalResult, FeatureStat, ImageDataset, ImageInput, Inspection, MLEngine, ModelHandle, StepInfo, TabularDataset, TreeNode,
} from '../engine/types';
import type { PlanStep, Plan } from './plan';
import { afterTrainModern, execModern, modernMetrics, type ModernResult } from './modern';
import { anyEval, anyTrain, execTrack, trackMetrics, type TrackCtx, type TrackHooks, type TrackResult } from './track';

export interface Bounds { xMin: number; xMax: number; yMin: number; yMax: number }

/** 결과 패널이 그리는 모든 것 */
export interface ResultState extends TrackResult, ModernResult, UnitsResult {
  dataset?: TabularDataset;
  scatter?: { train: TabularDataset; test?: TabularDataset; testLabel?: string; line?: { w: number; b: number } };
  boundary?: { grid: number[][]; gridProb?: number[][]; bounds: Bounds; train: TabularDataset; test?: TabularDataset; classNames: string[]; epoch?: number };
  history: StepInfo[];
  showLoss: boolean;
  /** 중학교 M6 오차 언덕: 지금 b 에서 기울기 w 에 따른 오차 곡선, 지나온 자리, 지금 공 */
  hill?: { curve: { w: number; loss: number }[]; trail: { w: number; loss: number }[]; ball: { w: number; loss: number }; best: { w: number; loss: number }; lr?: number };
  contour?: { surface: number[][]; w: [number, number]; b: [number, number]; path: { w: number; b: number }[]; params?: { w: number; b: number } };
  network?: Inspection;
  accuracy?: { value?: number; mse?: number; on: string; count: number };
  confusion?: { matrix: number[][]; classNames: string[] };
  kHistory: { k: number; accuracy: number; normalized: boolean }[];
  /** k-평균: 실행마다 K별 관성(거리합) */
  kInertia?: { k: number; inertia: number }[];
  live?: { model: ModelHandle; classNames: string[] };
  /** 초등 vis_cards: 예시마다 정답·예측 (그림이면 작은 픽셀) */
  cards?: { items: { truth: string; pred: string; ok: boolean; img?: ImageInput; text?: string; card?: string }[]; right: number; total: number; on: string; mistakesOnly?: boolean };
  /** 그린 그림으로 학습했으면 맞혀 보기는 [그리기] 탭에서 */
  liveDraw?: boolean;
  /** 초등 E10 노이즈 그림판 (0~1 밝기) */
  noisePic?: { frame: number[]; size: number; step: number; total: number; name: string };
  tree?: { root: TreeNode; features: string[]; classNames: string[] };
  truth?: { rows: { x: number[]; y: number; z: number; out: number }[]; weights: number[]; bias: number; features: string[] };
  clusters?: { data: TabularDataset; assignments: number[]; centroids: number[][]; path: number[][][]; inertia?: number; step: number };
  sigmoid?: { points: { z: number; y: number }[]; weights: number[]; bias: number };
  stats?: { label: string; features: FeatureStat[] }[];
  messages: string[];
  /** 다음에 열 탭 */
  focus?: 'data' | 'chart' | 'webcam' | 'draw' | 'code';
}

export const emptyResult = (): ResultState => ({ history: [], showLoss: false, kHistory: [], messages: [] });

/** 채점(도전 카드)에 쓰는 실행 결과 지표 */
export type Metrics = Record<string, number>;

export interface RunnerHooks {
  /** 실행을 멈추지 않는 안내 (블록 옆 말풍선) */
  warn(blockId: string, message: string): void;
  highlight(blockId: string | null): void;
  preview(blockId: string, text: string): void;
  error(blockId: string | null, message: string): void;
  panel(update: (prev: ResultState) => ResultState): void;
  status(s: RunStatus): void;
}

export interface DataProvider {
  /** data_webcam 블록: 이 분류 이름으로 찍은 사진 */
  getPhotos(className: string): ImageInput[];
  /** data_csv 블록: 올린 CSV 텍스트. 이름이 비면 마지막으로 올린 파일 */
  getCsv(name: string): { name: string; text: string } | undefined;
  /** 초등 data_sound: 소리 특징 (sound:이름 / soundtest:이름) */
  getSounds?(key: string): number[][];
}

export type RunStatus = 'idle' | 'running' | 'paused' | 'stepping' | 'done' | 'error' | 'stopped';

class Stopped extends Error {}
class StepFailure extends Error {
  constructor(public blockId: string, message: string) { super(message); }
}

interface Ctx extends TrackCtx {
  data?: TabularDataset;
  train?: TabularDataset;
  test?: TabularDataset;
  val?: TabularDataset;
  normalized: boolean;
  images?: ImageDataset;
  model?: ModelHandle;
  history: StepInfo[];
  loops: number[];
  lastFit?: StepInfo;
  warned?: boolean;
  statsCount?: number;
  evalTest?: EvalResult;
  evalVal?: EvalResult;
  diverged?: boolean;
  contourBox?: { w: [number, number]; b: [number, number]; surface: number[][] };
  lr?: number;
  /** 초등: 시험 그림, 소리 예시, 노이즈 그림판 */
  imagesTest?: ImageDataset;
  sound?: { names: string[]; train: { x: number[]; y: number }[]; test: { x: number[]; y: number }[] };
  noise?: { frames: Float32Array[]; size: number; step: number; name: string };
  cleanSteps?: number;
}

/** 그림을 바꾼 표면 한 변 크기 (엔진 도형 낙서는 p0…p255) */
const pixSide = (d: TabularDataset) => d.imageSize ?? (d.features[0] === 'p0' && Number.isInteger(Math.sqrt(d.features.length)) ? Math.sqrt(d.features.length) : undefined);
const PIC_KEYS: Record<string, 'house' | 'heart' | 'star' | 'smile'> = { 집: 'house', 하트: 'heart', 별: 'star', '웃는 얼굴': 'smile' };
/** E1 규칙 블록: 특징 이름으로 조건 판정 */
function ruleModel(cond: string, thenC: string, elseC: string, d: TabularDataset): ModelHandle {
  const fi = (re: RegExp) => d.features.findIndex((f) => re.test(f));
  const [idx, test] = cond === '길쭉하면' ? [fi(/길쭉/), (v: number) => v > 5] : cond === '빨가면' ? [fi(/빨간/), (v: number) => v > 6]
    : cond === '크면' ? [fi(/크기/), (v: number) => v > 10] : [fi(/크기/), (v: number) => v <= 10];
  if (idx < 0) throw new Error(`이 카드에는 '${cond.replace(/면$/, '')}' 정보가 없어요.`);
  const names = d.classNames ?? [];
  const cls = (n: string) => { const k = names.indexOf(n); return k < 0 ? 0 : k; };
  const pred = (x: number[]) => (test(x[idx]) ? cls(thenC) : cls(elseC));
  const h = {
    type: 'rule', config: {},
    configure() {}, async fit() { return { epoch: 1 } as StepInfo; }, async step() { return { epoch: 1 } as StepInfo; },
    async predict(x: number[] | ImageInput) { return { value: pred(x as number[]) }; },
    async evaluate(ds: TabularDataset) {
      const items = ds.rows.map((r, index) => { const p = pred(r.x); return { index, label: r.y, predicted: p, correct: p === r.y }; });
      return { accuracy: items.filter((i) => i.correct).length / Math.max(items.length, 1), count: items.length, items } as EvalResult;
    },
    async inspect() { return { type: 'rule' } as unknown as Inspection; },
    dispose() {},
  };
  return h as unknown as ModelHandle;
}
/** 소리 특징 → 표 (공부 소리 평균·표준편차로 맞춘다) */
function soundTables(snd: NonNullable<Ctx['sound']>): { train: TabularDataset; test?: TabularDataset } {
  const dim = snd.train[0]?.x.length ?? 17;
  const mean = Array.from({ length: dim }, (_, j) => snd.train.reduce((t, r) => t + r.x[j], 0) / Math.max(snd.train.length, 1));
  const sd = Array.from({ length: dim }, (_, j) => Math.sqrt(snd.train.reduce((t, r) => t + (r.x[j] - mean[j]) ** 2, 0) / Math.max(snd.train.length, 1)) || 1);
  const z = (rows: { x: number[]; y: number }[]) => rows.map((r) => ({ x: r.x.map((v, j) => (v - mean[j]) / sd[j]), y: r.y }));
  const base = { kind: 'table' as const, label: '소리', task: 'classification' as const, classNames: snd.names, features: Array.from({ length: dim }, (_, j) => `무늬${j + 1}`) };
  return { train: { ...base, name: '공부 소리', rows: z(snd.train) }, test: snd.test.length ? { ...base, name: '시험 소리', rows: z(snd.test) } : undefined };
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
/** 초등은 정확도를 개수로 말한다: "10개 중 8개" */
const score = (v: number, n?: number) => getLevel() === 'elementary' && n ? `${n}개 중 ${Math.round(v * n)}개` : pct(v);
/** 작은 그림 카드용으로 줄이기 (최근접 표본) */
function shrink(img: ImageInput, size = 48): ImageInput {
  const out = new Uint8ClampedArray(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const sx = Math.floor(x * img.width / size), sy = Math.floor(y * img.height / size);
    const si = (sy * img.width + sx) * 4, di = (y * size + x) * 4;
    out[di] = img.data[si]; out[di + 1] = img.data[si + 1]; out[di + 2] = img.data[si + 2]; out[di + 3] = 255;
  }
  return { width: size, height: size, data: out };
}

export class Runner {
  private stopped = false;
  private paused = false;
  private stepMode = false;
  private release: (() => void) | null = null;
  private abort = new AbortController();
  private stepCount = 0;
  private seed = 42;
  running = false;

  constructor(private engine: MLEngine, private hooks: RunnerHooks, private provider: DataProvider) {}

  /** 전체 실행 (stepMode=true 면 한 칸씩) */
  async run(plan: Plan, opts: { stepMode?: boolean; seed?: number } = {}) {
    // 나누기는 실행마다 다르게 섞는다 (모범 답안·자동 테스트는 seed 를 고정)
    this.seed = opts.seed ?? 1 + Math.floor(Math.random() * 100000);
    this.stopped = false; this.paused = false; this.stepMode = !!opts.stepMode;
    this.abort = new AbortController();
    this.running = true;
    this.stepCount = 0;
    this.hooks.status(this.stepMode ? 'stepping' : 'running');
    this.hooks.panel((p) => ({ ...p, history: [], showLoss: false, boundary: undefined, contour: undefined, network: undefined, accuracy: undefined, confusion: undefined, live: undefined, messages: [], scatter: undefined, tree: undefined, truth: undefined, clusters: undefined, sigmoid: undefined, stats: undefined, pixels: undefined, sequence: undefined, layerTable: undefined, featureMaps: undefined, filters: undefined, mistakes: undefined, boxes: undefined, detectStats: undefined, liveDetect: undefined, hidden: undefined }));
    const ctx: Ctx = { history: [], loops: [], normalized: false, detOpts: { score: 0.5, iou: 0.5 }, trackMetrics: {} };
    try {
      await this.runSteps(plan.steps, ctx);
      this.hooks.highlight(null);
      const hist = ctx.history.slice();
      this.hooks.panel((p) => ({ ...p, history: hist }));
      const metrics = await this.collectMetrics(ctx);
      this.hooks.status('done');
      return { ok: true as const, ctx, metrics };
    } catch (e) {
      this.hooks.highlight(null);
      if (e instanceof Stopped) { this.hooks.status('stopped'); return { ok: false as const }; }
      const id = e instanceof StepFailure ? e.blockId : null;
      this.hooks.error(id, (e as Error).message);
      this.hooks.status('error');
      return { ok: false as const };
    } finally {
      this.running = false;
    }
  }

  /** 도전 카드 채점용 지표. 평가 블록이 없어도 모델이 있으면 조용히 잰다 */
  private async collectMetrics(ctx: Ctx): Promise<Metrics> {
    const m: Metrics = {};
    const h = ctx.history;
    m.steps = h.length;
    const last = h[h.length - 1];
    if (last?.loss !== undefined) m.loss = last.loss;
    if (last?.valLoss !== undefined) m.valLoss = last.valLoss;
    const vals = h.map((x) => x.valLoss).filter((v): v is number => v !== undefined);
    if (vals.length) { m.minValLoss = Math.min(...vals); m.valLossRise = vals[vals.length - 1] - m.minValLoss; }
    m.diverged = h.some((x) => x.diverged) || ctx.diverged ? 1 : 0;
    const model = ctx.model;
    // 초등 지표: 공부했는지, 지운 횟수, 그림 종류 수
    m.trained = ctx.lastFit ? 1 : 0;
    if (ctx.cleanSteps !== undefined) m.cleanSteps = ctx.cleanSteps;
    if (ctx.images) m.classes = ctx.images.classes.filter((c) => c.samples.length).length;
    if (ctx.sound) m.classes = ctx.sound.names.length;
    if (model && ctx.images && !ctx.data && model.type !== 'transfer' && ctx.lastFit) {
      try {
        const tr = await model.evaluate(ctx.images); if (tr.accuracy !== undefined) m.trainAccuracy = tr.accuracy;
        if (ctx.imagesTest?.classes.some((c) => c.samples.length)) { const te = await model.evaluate(ctx.imagesTest); if (te.accuracy !== undefined) m.testAccuracy = te.accuracy; }
      } catch { /* 학습 전 */ }
      return m;
    }
    if ((model?.type as string) === 'noise') return m;
    if (ctx.px || ctx.sq || ctx.detector) {
      Object.assign(m, await trackMetrics(ctx, model, ctx.lastFit));
    } else if (model && model.type !== 'transfer') {
      Object.assign(m, ctx.trackMetrics);
      if (model.type === 'cnn' || model.type === 'mlp') {
        try { const ins = await model.inspect(); if (ins.totalParams !== undefined) m.params = ins.totalParams; if (m.firstGradNorm === undefined) { const f = ins.firstGradNorms?.[0]?.norm ?? ins.gradNorms?.[0]?.norm; if (f !== undefined) m.firstGradNorm = f; } } catch { /* 학습 전 */ }
      }
      try {
        const tr = this.trainSet(ctx);
        if (tr && model.type !== 'kmeans') { const r = await model.evaluate(tr); if (r.accuracy !== undefined) m.trainAccuracy = r.accuracy; if (r.mse !== undefined) m.trainMse = r.mse; }
        const te = ctx.evalTest ?? (ctx.test ? await model.evaluate(ctx.test) : undefined);
        if (te?.accuracy !== undefined) m.testAccuracy = te.accuracy;
        if (te?.mse !== undefined) m.testMse = te.mse;
        const va = ctx.evalVal ?? (ctx.val ? await model.evaluate(ctx.val) : undefined);
        if (va?.accuracy !== undefined) m.valAccuracy = va.accuracy;
        if (model.type === 'kmeans' && last?.loss !== undefined) m.inertia = last.loss;
      } catch { /* 학습 전이면 건너뜀 */ }
    } else if (ctx.lastFit?.accuracy !== undefined) m.trainAccuracy = ctx.lastFit.accuracy;
    Object.assign(m, ctx.trackMetrics, await modernMetrics(ctx, model, this.trainSet(ctx)));
    for (const k of Object.keys(m)) if (typeof m[k] === 'number' && Number.isNaN(m[k])) delete m[k];
    return m;
  }

  /** 한 칸 실행: 멈춘 자리에서 한 블록만 */
  stepOnce() {
    this.stepMode = true;
    this.hooks.status('stepping');
    const r = this.release; this.release = null; r?.();
  }
  pause() { this.paused = true; this.hooks.status('paused'); }
  resume() {
    this.paused = false; this.stepMode = false;
    this.hooks.status('running');
    const r = this.release; this.release = null; r?.();
  }
  stop() {
    this.stopped = true; this.abort.abort();
    const r = this.release; this.release = null; r?.();
  }

  private async gate(step: PlanStep, depth: number) {
    if (this.stopped) throw new Stopped();
    this.hooks.highlight(step.id);
    if (this.paused || this.stepMode) {
      await new Promise<void>((res) => (this.release = res));
      if (this.stopped) throw new Stopped();
    } else {
      // 바깥 블록은 눈으로 따라갈 수 있게 잠깐 멈추고, 반복 안쪽은 화면만 갱신
      await new Promise((r) => setTimeout(r, depth === 0 ? 180 : (++this.stepCount % 4 === 0 ? 16 : 0)));
    }
  }

  private async runSteps(steps: PlanStep[], ctx: Ctx, depth = 0) {
    for (const s of steps) {
      await this.gate(s, depth);
      try {
        await this.exec(s, ctx, depth);
      } catch (e) {
        if (e instanceof Stopped || e instanceof StepFailure) throw e;
        throw new StepFailure(s.id, (e as Error).message);
      }
    }
  }

  private warnOnce(ctx: Ctx, s: PlanStep, msg: string) {
    if (ctx.warned) return;
    ctx.warned = true;
    this.hooks.panel((p) => ({ ...p, messages: [...p.messages, `⚠ ${msg}`].slice(-5) }));
    this.hooks.warn(s.id, msg);
  }

  private fail(s: PlanStep, msg: string): never { throw new StepFailure(s.id, msg); }

  private needTable(s: PlanStep, ctx: Ctx) {
    if (!ctx.data && (ctx.px || ctx.sq)) this.fail(s, '이 블록은 표(숫자 열) 데이터에서 써요. 지금 데이터는 그림이나 글자 순서예요.');
    if (!ctx.data) this.fail(s, '먼저 데이터를 불러와야 해요.');
    return ctx.data;
  }

  private trainSet(ctx: Ctx) { return ctx.train ?? ctx.data; }

  private needClassification(s: PlanStep, ctx: Ctx) {
    const d = this.needTable(s, ctx);
    if (d.task !== 'classification') this.fail(s, '이 모델은 종류를 나누는(분류) 데이터에 써요.');
    return d;
  }

  private async mapAll(ctx: Ctx, fn: (d: TabularDataset) => Promise<TabularDataset>) {
    if (ctx.data) ctx.data = await fn(ctx.data);
    if (ctx.train) ctx.train = await fn(ctx.train);
    if (ctx.test) ctx.test = await fn(ctx.test);
    if (ctx.val) ctx.val = await fn(ctx.val);
  }

  private pushHistory(ctx: Ctx, s: StepInfo, force = false) {
    ctx.history.push(s);
    // 엔진 v0.9.6 감지 이벤트(발산·과적합)를 캐릭터에게
    for (const sg of s.signals ?? []) charEmit({ kind: 'signal', signal: sg.kind, level: sg.level });
    const h = ctx.history.slice();
    if (force || h.length % 3 === 0 || h.length < 5) this.hooks.panel((p) => ({ ...p, history: h }));
  }

  private async tableMistakes(s: PlanStep, ctx: Ctx) {
    const m = ctx.model ?? this.fail(s, '먼저 모델을 학습해야 해요.');
    const set = (ctx.test ?? this.trainSet(ctx))!;
    const n = pixSide(set)!;
    const cn = set.classNames ?? [];
    const items: NonNullable<ResultState['cards']>['items'] = [];
    let right = 0;
    for (const row of set.rows) {
      const pr = await m.predict(row.x);
      if (pr.value === row.y) { right++; continue; }
      const data = new Uint8ClampedArray(n * n * 4);
      row.x.forEach((v, i) => { const g = Math.round(255 * (1 - Math.max(0, Math.min(1, v)))); data.set([g, g, g, 255], i * 4); });
      items.push({ truth: cn[row.y] ?? String(row.y), pred: cn[pr.value] ?? String(pr.value), ok: false, img: { width: n, height: n, data } });
    }
    const on = ctx.test ? '시험 그림' : '공부 그림';
    this.hooks.preview(s.id, items.length ? `틀린 그림 ${items.length}장` : '틀린 그림 없음');
    this.hooks.panel((p) => ({ ...p, cards: { items, right, total: set.rows.length, on, mistakesOnly: true }, focus: 'chart' }));
  }

  private lossText(st: StepInfo) {
    const parts: string[] = [];
    // 초등: 손실 숫자 대신 말로
    if (getLevel() === 'elementary') return st.accuracy !== undefined && st.accuracy >= 0.999 ? '다 배웠어요' : '배웠어요';
    if (st.loss !== undefined) parts.push(`손실 ${st.loss.toFixed(3)}`);
    if (st.accuracy !== undefined) parts.push(`정확도 ${pct(st.accuracy)}`);
    return parts.join(' · ');
  }

  private bounds(d: TabularDataset[]): Bounds {
    const xs = d.flatMap((t) => t.rows.map((r) => r.x[0]));
    const ys = d.flatMap((t) => t.rows.map((r) => r.x[1]));
    const pad = (a: number, b: number) => { const m = (b - a) * 0.08 || 1; return [a - m, b + m]; };
    const [xMin, xMax] = pad(Math.min(...xs), Math.max(...xs));
    const [yMin, yMax] = pad(Math.min(...ys), Math.max(...ys));
    return { xMin, xMax, yMin, yMax };
  }

  private trackHooks(ctx: Ctx): TrackHooks {
    return {
      engine: this.engine, seed: this.seed, signal: this.abort.signal,
      fail: (s, m) => this.fail(s, m),
      warn: (s, m) => this.hooks.warn(s.id, m),
      preview: (id, t) => this.hooks.preview(id, t),
      highlight: (id) => this.hooks.highlight(id),
      panel: (fn) => this.hooks.panel((p) => fn(p as never) as unknown as ResultState),
      pushHistory: (st, f) => this.pushHistory(ctx, st, f),
      getModel: () => ctx.model,
      setModel: (m) => { ctx.model = m; ctx.history = []; ctx.lastFit = undefined; },
      clearTable: () => { Object.assign(ctx, { data: undefined, train: undefined, test: undefined, val: undefined, normalized: false }); },
      table: () => ({ train: this.trainSet(ctx), eval: ctx.test ?? ctx.val ?? this.trainSet(ctx) }),
      setTable: (p) => { for (const k of ['data', 'train', 'test'] as const) if (p[k]) ctx[k] = p[k]; },
      tables: () => ({ data: ctx.data, train: ctx.train, test: ctx.test }),
      runBody: (steps) => this.runSteps(steps, ctx, 1),
    };
  }

  private async exec(s: PlanStep, ctx: Ctx, depth: number) {
    const e = this.engine;
    const a = s.args;
    // 초등 E4: 표로 바꾼 도형 낙서(16×16)의 틀린 그림을 그림 카드로
    if (s.op === 'vis_mistakes' && ctx.data && !ctx.px && pixSide(ctx.data)) { await this.tableMistakes(s, ctx); return; }
    if (await execUnits(s, ctx, this.trackHooks(ctx))) return;
    if (await execModern(s, ctx, this.trackHooks(ctx))) return;
    if (await execTrack(s, ctx, this.trackHooks(ctx))) return;
    switch (s.op) {
      // ----- 흐름 -----
      case 'flow_repeat': {
        const n = Number(a.TIMES);
        for (let i = 1; i <= n; i++) {
          ctx.loops.push(i);
          try { await this.runSteps(s.body?.DO ?? [], ctx, depth + 1); } finally { ctx.loops.pop(); }
        }
        break;
      }
      case 'flow_every': {
        if (!ctx.loops.length) this.fail(s, '이 블록은 반복 블록 안에서만 쓸 수 있어요.');
        if (ctx.loops[ctx.loops.length - 1] % Number(a.N) === 0) await this.runSteps(s.body?.DO ?? [], ctx, depth + 1);
        break;
      }

      // ----- 데이터 -----
      case 'data_sample':
      case 'data_generate':
      case 'data_csv': {
        let d: TabularDataset;
        if (s.op === 'data_sample') d = await e.loadSample(a.NAME as 'fruit' | 'study');
        else if (s.op === 'data_generate') d = await e.generate(a.KIND as 'spiral', { n: Number(a.N), noise: Number(a.NOISE) });
        else {
          const f = this.provider.getCsv(String(a.FILE ?? '').trim());
          if (!f) this.fail(s, '올린 CSV 파일이 없어요. 결과 패널의 [데이터] 탭에서 CSV를 올려 주세요.');
          d = await e.parseCSV(f.text, { name: f.name, label: String(a.LABEL ?? '').trim() || undefined });
        }
        Object.assign(ctx, { data: d, train: undefined, test: undefined, val: undefined, normalized: false, px: undefined, sq: undefined, det: undefined, detector: false });
        this.hooks.preview(s.id, `${d.rows.length}줄`);
        // 초등 E9: 공부·시험 카드가 정해진 데이터는 나누기 블록 없이 그대로 나눈다
        const sp = d.rows as (TabularDataset['rows'][number] & { split?: string })[];
        if (sp.length && sp.every((r) => r.split === 'train' || r.split === 'test')) {
          ctx.train = { ...d, rows: sp.filter((r) => r.split === 'train') };
          ctx.test = { ...d, rows: sp.filter((r) => r.split === 'test') };
          this.hooks.preview(s.id, `공부 ${ctx.train.rows.length}장 · 시험 ${ctx.test.rows.length}장`);
        }
        this.hooks.panel((p) => ({ ...p, dataset: d }));
        break;
      }
      case 'data_features': {
        const d = this.needTable(s, ctx);
        const all = d.raw?.columns ?? d.features;
        const want = [a.F1, a.F2].map((v) => String(v ?? '').trim()).filter(Boolean);
        if (!want.length) this.fail(s, '고를 특징 이름을 적어 주세요.');
        // '무게'만 적어도 '무게(g)' 열을 찾는다
        const names = want.map((w) => all.find((c) => c === w) ?? all.find((c) => c.startsWith(w)) ?? this.fail(s, `'${w}' 특징이 없어요. 있는 열: ${all.join(', ')}`));
        await this.mapAll(ctx, (t) => e.selectFeatures(t, names));
        this.hooks.panel((p) => ({ ...p, dataset: ctx.data }));
        break;
      }
      case 'data_normalize': {
        this.needTable(s, ctx);
        const base = ctx.train ?? ctx.data!;
        const { data, stats } = await e.normalize(base);
        if (ctx.train) {
          ctx.train = data;
          if (ctx.test) ctx.test = (await e.normalize(ctx.test, stats)).data;
          if (ctx.val) ctx.val = (await e.normalize(ctx.val, stats)).data;
          ctx.data = (await e.normalize(ctx.data!, stats)).data;
        } else ctx.data = data;
        ctx.normalized = true;
        this.hooks.panel((p) => ({ ...p, dataset: ctx.data }));
        break;
      }
      case 'data_split': {
        const d = this.needTable(s, ctx);
        const { train, test } = await e.split(d, Number(a.RATIO) / 100, a.SEED != null && a.SEED !== '' && Number(a.SEED) !== 0 ? Number(a.SEED) : this.seed);
        ctx.train = train;
        if (a.AS === 'validation') { ctx.val = test; ctx.test = undefined; } else { ctx.test = test; ctx.val = undefined; }
        this.hooks.preview(s.id, `훈련 ${train.rows.length} / ${a.AS === 'validation' ? '검증' : '테스트'} ${test.rows.length}`);
        break;
      }
      case 'data_take': {
        this.needTable(s, ctx);
        const n = Number(a.N);
        if (ctx.train) ctx.train = await e.take(ctx.train, n, this.seed);
        else {
          ctx.data = await e.take(ctx.data!, n, this.seed);
          this.hooks.warn(s.id, `나누기 전에 줄여서 훈련·검증 데이터가 모두 ${n}개 안에서 나뉘어요. '나누기' 블록 뒤로 옮기면 훈련 데이터만 줄어요.`);
        }
        this.hooks.preview(s.id, `${(ctx.train ?? ctx.data)!.rows.length}개`);
        break;
      }
      case 'data_webcam': {
        const name = String(a.CLASS ?? '').trim();
        if (!name) this.fail(s, '분류 이름을 적어 주세요.');
        const photos = this.provider.getPhotos(name);
        this.hooks.preview(s.id, `📷 ${photos.length}장`);
        if (!photos.length) this.fail(s, `'${name}' 사진이 없어요. 결과 패널의 [웹캠] 탭에서 찍어 주세요.`);
        ctx.images = ctx.images ?? { kind: 'image', name: '웹캠 사진', classes: [] };
        ctx.images.classes = ctx.images.classes.filter((c) => c.name !== name).concat([{ name, samples: photos }]);
        break;
      }

      case 'data_doodle': {
        const name = String(a.CLASS ?? '').trim();
        if (!name) this.fail(s, '무엇을 그릴지 이름을 적어 주세요.');
        const pics = this.provider.getPhotos(`draw:${name}`);
        this.hooks.preview(s.id, `✏️ ${pics.length}개`);
        if (!pics.length) this.fail(s, `'${name}' 그림이 없어요. 결과 패널의 [그리기] 탭에서 그려 주세요.`);
        ctx.images = ctx.images ?? { kind: 'image', name: '그린 그림', classes: [] };
        ctx.images.classes = ctx.images.classes.filter((c) => c.name !== name).concat([{ name, samples: pics }]);
        const tests = this.provider.getPhotos(`drawtest:${name}`);
        ctx.imagesTest = ctx.imagesTest ?? { kind: 'image', name: '시험 그림', classes: [] };
        ctx.imagesTest.classes = ctx.imagesTest.classes.filter((c) => c.name !== name).concat([{ name, samples: tests }]);
        if (tests.length) this.hooks.preview(s.id, `✏️ ${pics.length}개 · 시험 ${tests.length}개`);
        break;
      }
      case 'data_sound': {
        const name = String(a.CLASS ?? '').trim();
        if (!name) this.fail(s, '무슨 소리인지 이름을 적어 주세요.');
        const tr = this.provider.getSounds?.(`sound:${name}`) ?? [];
        const te = this.provider.getSounds?.(`soundtest:${name}`) ?? [];
        this.hooks.preview(s.id, `🎤 ${tr.length}개${te.length ? ` · 시험 ${te.length}개` : ''}`);
        if (!tr.length) this.fail(s, `'${name}' 소리가 없어요. 결과 패널의 [소리] 탭에서 녹음해 주세요.`);
        if (!ctx.sound || ctx.data?.name !== '공부 소리') ctx.sound = { names: [], train: [], test: [] };
        const snd = ctx.sound;
        const y = snd.names.length;
        snd.names.push(name);
        snd.train.push(...tr.map((x) => ({ x, y })));
        snd.test.push(...te.map((x) => ({ x, y })));
        const t = soundTables(snd);
        Object.assign(ctx, { data: t.train, train: t.train, test: t.test, val: undefined, normalized: true, px: undefined, sq: undefined });
        break;
      }
      case 'gen_noise_picture': {
        const name = String(a.PIC ?? '집');
        const r = noiseToPicture(PIC_KEYS[name] ?? 'house', { steps: 50, seed: 7 });
        ctx.noise = { frames: r.frames, size: r.size, step: 0, name };
        ctx.model = { type: 'noise' } as unknown as ModelHandle;
        ctx.cleanSteps = 0;
        this.hooks.panel((p) => ({ ...p, noisePic: { frame: Array.from(r.frames[0]), size: r.size, step: 0, total: r.frames.length - 1, name }, focus: 'chart' }));
        this.hooks.preview(s.id, '지지직…');
        break;
      }
      case 'gen_clean_step': {
        const n = ctx.noise ?? this.fail(s, "먼저 '지지직 그림판 준비하기' 블록이 있어야 해요.");
        n.step = Math.min(n.step + 1, n.frames.length - 1);
        ctx.cleanSteps = (ctx.cleanSteps ?? 0) + 1;
        const f = n.frames[n.step];
        this.hooks.panel((p) => ({ ...p, noisePic: { frame: Array.from(f), size: n.size, step: n.step, total: n.frames.length - 1, name: n.name } }));
        this.hooks.preview(s.id, `${ctx.cleanSteps}번 지웠어요`);
        break;
      }

      // ----- 모델 -----
      case 'model_rule': {
        const d = this.needClassification(s, ctx);
        try { ctx.model = ruleModel(String(a.IF), String(a.THEN), String(a.ELSE), d); } catch (err) { this.fail(s, (err as Error).message); }
        ctx.lastFit = { epoch: 1 } as StepInfo;
        this.hooks.preview(s.id, '규칙 준비');
        break;
      }
      case 'model_knn':
        if (!ctx.data && ctx.images) { ctx.model = await e.createModel('knn', { k: Number(a.K) }); break; } // 초등: 그린 그림 (엔진 v0.9.7)
        this.needTable(s, ctx);
        ctx.model = await e.createModel('knn', { k: Number(a.K) });
        break;
      case 'model_linear': {
        const d = this.needTable(s, ctx);
        if (d.task !== 'regression' || d.features.length !== 1) this.fail(s, '직선 예측 모델은 특징 1개로 숫자를 예측하는 데이터에 써요 (예: 공부 시간-점수).');
        ctx.model = await e.createModel('linear', {});
        ctx.history = []; ctx.contourBox = undefined;
        break;
      }
      case 'model_nn': {
        const d = this.needTable(s, ctx);
        if (d.task !== 'classification') this.fail(s, '이 신경망 블록은 분류 데이터에 써요.');
        const inner = s.body?.LAYERS ?? [];
        for (const l of inner) this.hooks.highlight(l.id);
        const layers = inner.filter((l) => l.op === 'model_layer').map((l) => ({ units: Number(l.args.UNITS), activation: l.args.ACT as 'relu' }));
        const l2 = inner.filter((l) => l.op === 'model_l2').reduce((sum, l) => sum + Number(l.args.L2), 0);
        ctx.model = await e.createModel('mlp', { layers, l2 });
        ctx.history = [];
        break;
      }
      case 'model_transfer':
        if (!ctx.images || ctx.images.classes.length < 2) this.fail(s, '사진 분류가 2개 이상 있어야 해요. 웹캠 블록을 하나 더 놓아 보세요.');
        ctx.model = await e.createModel('transfer', {});
        break;

      // ----- 학습 -----
      case 'train_config':
        if (!ctx.model) this.fail(s, '먼저 모델 블록이 있어야 해요.');
        ctx.model.configure({ loss: a.LOSS as 'mse', learningRate: Number(a.LR) });
        ctx.lr = Number(a.LR);
        break;
      case 'train_fit':
      case 'train_epochs': {
        const m = ctx.model ?? this.fail(s, '먼저 모델 블록이 있어야 해요.');
        const ext = anyTrain(ctx);
        const imgOnly = !!ctx.images && !ctx.data && !ext;
        const data = m.type === 'transfer' || imgOnly ? ctx.images! : ext ?? this.trainSet(ctx)!;
        const deep = ['cnn', 'yolo', 'rnn', 'lstm'].includes(m.type);
        // 중학교 '학습하기' + 직선: 경사하강 없이 최소제곱 정답 (M5 키 160cm 처럼 큰 값에서 기본 학습률이 발산하던 것)
        const exact = s.op === 'train_fit' && m.type === 'linear' && getLevel() !== 'high';
        if (exact) m.configure({ solver: 'exact' });
        const epochs = s.op === 'train_epochs' ? Number(a.EPOCHS) : exact || m.type === 'knn' || m.type === 'transfer' ? 1 : deep ? 5 : 50;
        const validation = ext ? (ctx.px?.val ?? ctx.sq?.val) : ctx.val;
        if (m.type === 'transfer') this.hooks.preview(s.id, '학습 중…');
        const st = await m.fit(data, {
          epochs, validation, signal: this.abort.signal,
          onStep: (info) => {
            if (m.type !== 'knn') this.pushHistory(ctx, info);
            this.hooks.preview(s.id, `${Math.round((info.epoch / Math.max(epochs, 1)) * 100) || 100}% · ${this.lossText(info)}`);
          },
        });
        if (this.stopped) throw new Stopped();
        ctx.lastFit = st;
        if (st.diverged) { ctx.diverged = true; this.warnOnce(ctx, s, '손실이 폭발했어요(발산). 학습률을 줄여 보세요.'); }
        this.hooks.panel((p) => ({ ...p, history: ctx.history.slice() }));
        this.hooks.preview(s.id, `✔ ${this.lossText(st) || '완료'}`);
        if (ctx.gradPending) await execTrack({ id: ctx.gradPending, op: 'vis_grad_norms', args: {} }, ctx, this.trackHooks(ctx));
        await afterTrainModern(ctx, this.trackHooks(ctx));
        break;
      }
      case 'train_step': {
        const m = ctx.model ?? this.fail(s, '먼저 모델 블록이 있어야 해요.');
        if (!ctx.loops.length) this.hooks.warn(s.id, "한 걸음 학습을 반복 블록 밖에 두면 딱 한 걸음만 배워요. '반복하기' 블록 안에 넣어 보세요.");
        const ext = anyTrain(ctx);
        const st = await m.step(ext ?? this.trainSet(ctx)!, { validation: ext ? (ctx.px?.val ?? ctx.sq?.val) : ctx.val });
        ctx.lastFit = st;
        this.pushHistory(ctx, st, this.stepMode);
        this.hooks.preview(s.id, `${st.epoch}걸음 · ${this.lossText(st)}`);
        if (st.diverged) { ctx.diverged = true; this.warnOnce(ctx, s, '손실이 폭발했어요(발산). 학습률이 너무 커서 골짜기를 넘어 튕겨 나가요.'); }
        break;
      }

      // ----- 평가 -----
      case 'eval_accuracy':
      case 'eval_confusion': {
        const m = ctx.model ?? this.fail(s, '먼저 모델을 학습해야 해요.');
        if (m.type === 'transfer') {
          const acc = ctx.lastFit?.accuracy;
          const nImg = ctx.images?.classes.reduce((t, c) => t + c.samples.length, 0) ?? 0;
          this.hooks.preview(s.id, acc !== undefined ? score(acc, nImg) : '');
          this.hooks.panel((p) => ({ ...p, accuracy: { value: acc, on: ctx.images?.name === '그린 그림' ? '그린 그림' : '찍은 사진', count: nImg } }));
          break;
        }
        if (ctx.images && !ctx.data && !anyTrain(ctx)) {
          // 초등: 그린 그림으로 배운 모델을 그 그림으로 채점
          const hasTest = !!ctx.imagesTest?.classes.some((c) => c.samples.length);
          const on = hasTest ? '시험 그림' : '공부 그림';
          const r: EvalResult = await m.evaluate(hasTest ? ctx.imagesTest! : ctx.images);
          this.hooks.preview(s.id, r.accuracy !== undefined ? `${on} ${score(r.accuracy, r.count)}` : '');
          this.hooks.panel((p) => ({ ...p, accuracy: { value: r.accuracy, on, count: r.count } }));
          break;
        }
        const ev = anyEval(ctx);
        if (m.type === 'yolo') this.fail(s, "탐지 모델은 '탐지 성적 보기'로 평가해요.");
        const on = ev ? ev.on : ctx.test ? '테스트' : ctx.val ? '검증' : '훈련';
        const set = (ev?.ds ?? ctx.test ?? ctx.val ?? this.trainSet(ctx)!) as TabularDataset;
        const r: EvalResult = await m.evaluate(set);
        if (ctx.test) ctx.evalTest = r; else if (ctx.val) ctx.evalVal = r;
        if (s.op === 'eval_accuracy') {
          this.hooks.preview(s.id, r.accuracy !== undefined ? `${on} ${score(r.accuracy, r.count)}` : `MSE ${r.mse?.toFixed(2)}`);
          this.hooks.panel((p) => ({
            ...p,
            accuracy: { value: r.accuracy, mse: r.mse, on, count: r.count },
            kHistory: m.type === 'knn' && r.accuracy !== undefined ? [...p.kHistory, { k: m.config.k ?? 0, accuracy: r.accuracy, normalized: ctx.normalized }].slice(-12) : p.kHistory,
          }));
        } else if (r.confusion) {
          const cn = set.classNames ?? r.confusion.map((_, i) => String(i));
          this.hooks.panel((p) => ({ ...p, confusion: { matrix: r.confusion!, classNames: cn }, focus: 'chart' }));
        }
        break;
      }

      // ----- 결과 보기 -----
      case 'data_minmax': {
        this.needTable(s, ctx);
        const base = ctx.train ?? ctx.data!;
        const { data, stats } = await e.minmax(base);
        if (ctx.train) {
          ctx.train = data;
          if (ctx.test) ctx.test = (await e.minmax(ctx.test, stats)).data;
          if (ctx.val) ctx.val = (await e.minmax(ctx.val, stats)).data;
          ctx.data = (await e.minmax(ctx.data!, stats)).data;
        } else ctx.data = data;
        ctx.normalized = true;
        this.hooks.panel((p) => ({ ...p, dataset: ctx.data }));
        break;
      }
      case 'data_product': {
        const d = this.needTable(s, ctx);
        const find = (w: string) => d.features.find((c) => c === w) ?? d.features.find((c) => c.startsWith(w)) ?? this.fail(s, `'${w}' 특징이 없어요. 있는 특징: ${d.features.join(', ')}`);
        const f1 = find(String(a.F1 ?? '').trim()), f2 = find(String(a.F2 ?? '').trim());
        await this.mapAll(ctx, (t) => e.addProductFeature(t, f1, f2));
        this.hooks.panel((p) => ({ ...p, dataset: ctx.data }));
        break;
      }
      case 'model_tree':
        if (!ctx.data && ctx.images) { ctx.model = await e.createModel('tree', { maxDepth: Number(a.DEPTH) }); break; }
        this.needClassification(s, ctx);
        ctx.model = await e.createModel('tree', { maxDepth: Number(a.DEPTH) });
        break;
      case 'model_perceptron': {
        const d = this.needClassification(s, ctx);
        if (d.features.length !== 2) this.fail(s, `퍼셉트론 블록은 입력이 2개인 데이터에 써요 (지금 ${d.features.length}개).`);
        ctx.model = await e.createModel('perceptron', { weights: [Number(a.W1), Number(a.W2)], bias: Number(a.B) });
        ctx.history = [];
        break;
      }
      case 'model_logistic':
        this.needClassification(s, ctx);
        ctx.model = await e.createModel('logistic', {});
        ctx.history = [];
        break;
      case 'model_kmeans':
        this.needTable(s, ctx);
        ctx.model = await e.createModel('kmeans', { clusters: Number(a.K), seed: this.seed });
        ctx.history = [];
        break;
      case 'train_cluster_step': {
        const m = ctx.model ?? this.fail(s, '먼저 k-평균 모델 블록이 있어야 해요.');
        if (m.type !== 'kmeans') this.fail(s, '한 단계 군집은 k-평균 모델에서 써요. 다른 모델은 한 걸음 학습을 써 보세요.');
        const st = await m.step(this.trainSet(ctx)!);
        ctx.lastFit = st;
        this.pushHistory(ctx, st, true);
        this.hooks.preview(s.id, `${st.epoch}단계 · 거리합 ${st.loss?.toFixed(2)}${st.converged ? ' · 멈춤' : ''}`);
        break;
      }
      case 'eval_tree': {
        const m = ctx.model ?? this.fail(s, '먼저 결정트리를 학습해야 해요.');
        if (m.type !== 'tree') this.fail(s, '트리 그림은 결정트리 모델에서 볼 수 있어요.');
        const ins = await m.inspect();
        if (!ins.tree) this.fail(s, '먼저 학습해야 트리가 생겨요.');
        const tr = this.trainSet(ctx)!;
        this.hooks.panel((p) => ({ ...p, tree: { root: ins.tree!, features: tr.features, classNames: tr.classNames ?? [] }, focus: 'chart' }));
        break;
      }
      case 'vis_truth': {
        const m = ctx.model ?? this.fail(s, '먼저 퍼셉트론 블록이 있어야 해요.');
        const tr = this.trainSet(ctx)!;
        const ins = await m.inspect();
        const lm = ins.linearModel ?? this.fail(s, '진리표는 퍼셉트론이나 확률 예측 모델에서 볼 수 있어요.');
        const rows = ins.truthTable ?? await Promise.all(tr.rows.map(async (r) => ({ x: r.x, y: r.y, z: r.x.reduce((sum, v, i) => sum + v * lm.weights[i], lm.bias), out: (await m.predict(r.x)).value })));
        this.hooks.panel((p) => ({ ...p, truth: { rows, weights: lm.weights, bias: lm.bias, features: tr.features }, focus: 'chart' }));
        break;
      }
      case 'vis_clusters': {
        const m = ctx.model ?? this.fail(s, '먼저 k-평균 모델 블록이 있어야 해요.');
        if (m.type !== 'kmeans') this.fail(s, '군집 그리기는 k-평균 모델에서 써요.');
        const tr = this.trainSet(ctx)!;
        if (tr.features.length !== 2) this.fail(s, `군집 그림은 특징 2개일 때 그릴 수 있어요 (지금 ${tr.features.length}개). '특징 고르기'로 2개를 골라 주세요.`);
        const ins = await m.inspect();
        if (!ins.centroids?.length) this.fail(s, "먼저 '한 단계 군집'을 실행해야 중심점이 생겨요.");
        const st = ctx.lastFit;
        const kk = ins.centroids!.length;
        this.hooks.panel((p) => ({
          ...p, clusters: { data: tr, assignments: ins.assignments ?? [], centroids: ins.centroids!, path: ins.centroidPath ?? [ins.centroids!], inertia: st?.loss, step: st?.epoch ?? 0 }, focus: 'chart',
          kInertia: st?.loss !== undefined ? [...(p.kInertia ?? []).filter((x) => x.k !== kk), { k: kk, inertia: st.loss }].sort((x, y) => x.k - y.k) : p.kInertia,
        }));
        break;
      }
      case 'vis_sigmoid': {
        const m = ctx.model ?? this.fail(s, '먼저 확률 예측 모델을 학습해야 해요.');
        const ins = await m.inspect();
        const lm = ins.linearModel ?? this.fail(s, '시그모이드 곡선은 확률 예측 모델(로지스틱 회귀)에서 그려요.');
        const tr = this.trainSet(ctx)!;
        const points = tr.rows.map((r) => ({ z: r.x.reduce((sum, v, i) => sum + v * lm.weights[i], lm.bias), y: r.y }));
        this.hooks.panel((p) => ({ ...p, sigmoid: { points, weights: lm.weights, bias: lm.bias }, focus: 'chart' }));
        break;
      }
      case 'vis_stats': {
        const d = this.needTable(s, ctx);
        const st = typeof e.featureStats === 'function' ? await e.featureStats(d) : [];
        ctx.statsCount = (ctx.statsCount ?? 0) + 1;
        const label = ctx.statsCount === 1 ? '처음' : ctx.normalized ? `${ctx.statsCount}번째 (크기 맞춘 뒤)` : `${ctx.statsCount}번째`;
        this.hooks.panel((p) => ({ ...p, stats: [...(p.stats ?? []), { label, features: st }], focus: 'chart' }));
        break;
      }
      case 'vis_table':
        this.needTable(s, ctx);
        this.hooks.panel((p) => ({ ...p, dataset: ctx.data, focus: 'data' }));
        break;
      case 'vis_scatter': {
        const d = this.needTable(s, ctx);
        if (d.features.length > 2) this.fail(s, `특징이 ${d.features.length}개예요. 산점도는 특징 2개가 필요하니 '특징 고르기'로 골라 주세요.`);
        this.hooks.panel((p) => ({ ...p, scatter: { train: ctx.train ?? d, test: ctx.test ?? ctx.val, testLabel: ctx.test ? '테스트' : '검증' }, focus: 'chart' }));
        break;
      }
      case 'vis_fit_line': {
        const m = ctx.model ?? this.fail(s, '먼저 모델 블록이 있어야 해요.');
        if (m.type !== 'linear') this.fail(s, '예측 직선은 직선 예측 모델에서 그려요.');
        const d = this.needTable(s, ctx);
        const p0 = (await m.predict([0])).value, p1 = (await m.predict([1])).value;
        this.hooks.panel((p) => ({ ...p, scatter: { train: ctx.train ?? d, test: ctx.test ?? ctx.val, testLabel: ctx.test ? '테스트' : '검증', line: { w: p1 - p0, b: p0 } }, focus: 'chart' }));
        break;
      }
      case 'vis_boundary': {
        const m = ctx.model ?? this.fail(s, '먼저 모델을 학습해야 해요.');
        const tr = this.trainSet(ctx)!;
        if (tr.features.length !== 2) this.fail(s, `결정 경계는 특징 2개일 때만 그릴 수 있어요 (지금 ${tr.features.length}개). '특징 고르기'로 2개를 골라 주세요.`);
        const b = this.bounds([tr, ...(ctx.test ? [ctx.test] : []), ...(ctx.val ? [ctx.val] : [])]);
        const ins = await m.inspect({ grid: { ...b, resolution: 48 } });
        if (!ins.grid) this.fail(s, '이 모델은 아직 결정 경계를 줄 수 없어요.');
        const epoch = ctx.lastFit?.epoch;
        this.hooks.panel((p) => ({
          ...p,
          boundary: { grid: ins.grid!, gridProb: ins.gridProb, bounds: b, train: tr, test: ctx.test ?? ctx.val, classNames: tr.classNames ?? [], epoch },
          focus: 'chart',
        }));
        break;
      }
      case 'vis_loss_curve':
        if (!ctx.history.length) this.fail(s, '아직 학습 기록이 없어요. 반복 학습이나 한 걸음 학습 뒤에 놓아 주세요.');
        this.hooks.panel((p) => ({ ...p, history: ctx.history.slice(), showLoss: true, focus: 'chart' }));
        break;
      case 'vis_contour': {
        const m = ctx.model ?? this.fail(s, '먼저 모델 블록이 있어야 해요.');
        if (m.type !== 'linear') this.fail(s, '손실 등고선은 직선 예측 모델에서만 그릴 수 있어요.');
        const ins0 = await m.inspect();
        const path = ins0.path?.length ? ins0.path : ins0.params ? [{ ...ins0.params, loss: 0 }] : [];
        const ls = ins0.leastSquares ? [ins0.leastSquares] : [leastSquares(this.trainSet(ctx)!)];
        if (path.length < 2) this.hooks.warn(s.id, "아직 지나온 길이 없어요. '한 걸음 학습'을 반복 블록 안에 넣고 이 블록을 그 아래에 두면 한 걸음씩 길이 그려져요.");
        const ws = [...path, ...ls].map((p) => p.w), bs = [...path, ...ls].map((p) => p.b);
        let box = ctx.contourBox;
        const need = (lo: number, hi: number, r?: [number, number]) => !r || lo < r[0] || hi > r[1];
        const wl = Math.min(...ws, 0), wh = Math.max(...ws, 1), bl = Math.min(...bs, 0), bh = Math.max(...bs, 1);
        if (!box || need(wl, wh, box.w) || need(bl, bh, box.b)) {
          const pad = (lo: number, hi: number): [number, number] => { const m2 = (hi - lo) * 0.35 + 0.2; return [lo - m2, hi + m2]; };
          const w = pad(wl, wh), bb = pad(bl, bh);
          const ins = await m.inspect({ lossSurface: { data: this.trainSet(ctx)!, wMin: w[0], wMax: w[1], bMin: bb[0], bMax: bb[1], resolution: 36 } });
          box = { w, b: bb, surface: ins.lossSurface ?? [] };
          ctx.contourBox = box;
        }
        const bx = box;
        this.hooks.panel((p) => ({ ...p, contour: { surface: bx.surface, w: bx.w, b: bx.b, path: path.map(({ w, b }) => ({ w, b })), params: ins0.params }, focus: 'chart' }));
        break;
      }
      case 'vis_hill': {
        const m = ctx.model ?? this.fail(s, '먼저 직선 예측 모델 블록이 있어야 해요.');
        if (m.type !== 'linear') this.fail(s, '오차 언덕은 직선 예측 모델에서만 그릴 수 있어요.');
        const d = this.trainSet(ctx) as TabularDataset;
        const ins = await m.inspect();
        const cur = ins.params ?? { w: 0, b: 0 };
        const mse = (w: number, b: number) => d.rows.reduce((t, r) => t + (w * r.x[0] + b - r.y) ** 2, 0) / Math.max(1, d.rows.length);
        const path = (ins.path?.length ? ins.path : [cur]).map((p) => ({ w: p.w, loss: mse(p.w, p.b) }));
        // 지금 b 를 고정했을 때 가장 낮은 w (닫힌 꼴)
        const sxx = d.rows.reduce((t, r) => t + r.x[0] ** 2, 0) || 1;
        const wLow = d.rows.reduce((t, r) => t + r.x[0] * (r.y - cur.b), 0) / sxx;
        const ws = [...path.map((p) => p.w), cur.w, wLow];
        let lo = Math.min(...ws), hi = Math.max(...ws);
        const padW = (hi - lo) * 0.25 + Math.abs(wLow) * 0.2 + 0.2; lo -= padW; hi += padW;
        const curve = Array.from({ length: 61 }, (_, i) => { const w = lo + ((hi - lo) * i) / 60; return { w, loss: mse(w, cur.b) }; });
        const lr = ctx.lr;
        this.hooks.panel((p) => ({ ...p, hill: { curve, trail: path.slice(-40), ball: { w: cur.w, loss: mse(cur.w, cur.b) }, best: { w: wLow, loss: mse(wLow, cur.b) }, lr }, focus: 'chart' }));
        break;
      }
      case 'vis_network': {
        const m = ctx.model ?? this.fail(s, '먼저 모델 블록이 있어야 해요.');
        const first = this.trainSet(ctx)?.rows[0]?.x;
        const ins = await m.inspect(first ? { activationsFor: first } : undefined);
        let arch = ins.architecture;
        if (!arch && m.type === 'mlp') { const tr = this.trainSet(ctx)!; arch = [tr.features.length, ...(m.config.layers ?? []).map((l) => l.units), tr.classNames?.length ?? 2]; }
        this.hooks.panel((p) => ({ ...p, network: { ...ins, architecture: arch }, focus: 'chart' }));
        break;
      }
      case 'vis_live': {
        const m = ctx.model ?? this.fail(s, '먼저 모델을 학습해야 해요.');
        if (m.type !== 'transfer' && !(ctx.images && !ctx.data)) this.fail(s, '실시간 예측은 사진·그림 분류 모델에서 써요.');
        const names = ctx.images!.classes.filter((c) => c.samples.length).map((c) => c.name);
        const drawn = ctx.images?.name === '그린 그림';
        this.hooks.panel((p) => ({ ...p, live: { model: m, classNames: names }, liveDraw: drawn, focus: drawn ? 'draw' : 'webcam' }));
        break;
      }
      case 'vis_cards': {
        const m = ctx.model ?? this.fail(s, '먼저 모델을 학습해야 해요.');
        const items: NonNullable<ResultState['cards']>['items'] = [];
        let on = '';
        if (ctx.images && !ctx.data) {
          const hasTest = !!ctx.imagesTest?.classes.some((c) => c.samples.length);
          const src = hasTest ? ctx.imagesTest! : ctx.images;
          on = hasTest ? '시험 그림' : '공부 그림';
          const names = ctx.images.classes.map((c) => c.name);
          for (const c of src.classes) for (const img of c.samples.slice(-8)) {
            const pr = await m.predict(img);
            const pred = names[pr.value] ?? String(pr.value);
            items.push({ truth: c.name, pred, ok: pred === c.name, img: shrink(img) });
          }
        } else {
          const set = (ctx.test ?? ctx.val ?? this.trainSet(ctx)) as TabularDataset | undefined;
          if (!set) this.fail(s, '먼저 데이터를 불러와야 해요.');
          if (set!.task !== 'classification') this.fail(s, '그림 카드는 나누기(분류) 문제에서 써요.');
          on = set!.name === '공부 소리' || set!.name === '시험 소리' ? set!.name : getLevel() === 'elementary' ? (ctx.test ? '시험 카드' : '공부 카드') : ctx.test ? '테스트' : ctx.val ? '검증' : '훈련';
          const cn = set!.classNames ?? [];
          for (const row of set!.rows.slice(0, 20)) {
            const pr = await m.predict(row.x);
            const card = (row as { card?: string }).card;
            items.push({ truth: cn[row.y] ?? String(row.y), pred: cn[pr.value] ?? String(pr.value), ok: pr.value === row.y, text: card ?? set!.features.map((f, k) => `${f} ${row.x[k]}`).join(' · '), card });
          }
        }
        const right = items.filter((x) => x.ok).length;
        this.hooks.preview(s.id, `${items.length}개 중 ${right}개`);
        this.hooks.panel((p) => ({ ...p, cards: { items, right, total: items.length, on }, focus: 'chart' }));
        break;
      }
      case 'vis_say': {
        const t = String(a.TEXT ?? '');
        this.hooks.panel((p) => ({ ...p, messages: [...p.messages, t].slice(-5) }));
        break;
      }
      default:
        this.fail(s, `아직 실행할 수 없는 블록이에요 (${s.op}).`);
    }
  }
}

/** 특징 1개 데이터의 최소제곱 직선 (등고선 범위 잡기용) */
function leastSquares(d: TabularDataset) {
  const n = d.rows.length || 1;
  const mx = d.rows.reduce((s, r) => s + r.x[0], 0) / n, my = d.rows.reduce((s, r) => s + r.y, 0) / n;
  const sxy = d.rows.reduce((s, r) => s + (r.x[0] - mx) * (r.y - my), 0), sxx = d.rows.reduce((s, r) => s + (r.x[0] - mx) ** 2, 0) || 1;
  const w = sxy / sxx;
  return { w, b: my - w * mx, loss: 0 };
}
