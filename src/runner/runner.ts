/**
 * 블록 실행기 (F9): 실행 계획을 한 단계씩 엔진 API 로 실행한다.
 * 실행 중 블록 강조, 한 칸 실행, 멈춤, 처음부터, 오류를 블록 옆 말풍선으로.
 */
import type {
  EvalResult, ImageDataset, ImageInput, Inspection, MLEngine, ModelHandle, StepInfo, TabularDataset,
} from '../engine/types';
import type { PlanStep, Plan } from './plan';

export interface Bounds { xMin: number; xMax: number; yMin: number; yMax: number }

/** 결과 패널이 그리는 모든 것 */
export interface ResultState {
  dataset?: TabularDataset;
  scatter?: { train: TabularDataset; test?: TabularDataset; testLabel?: string; line?: { w: number; b: number } };
  boundary?: { grid: number[][]; gridProb?: number[][]; bounds: Bounds; train: TabularDataset; test?: TabularDataset; classNames: string[]; epoch?: number };
  history: StepInfo[];
  showLoss: boolean;
  contour?: { surface: number[][]; w: [number, number]; b: [number, number]; path: { w: number; b: number }[]; params?: { w: number; b: number } };
  network?: Inspection;
  accuracy?: { value?: number; mse?: number; on: string; count: number };
  confusion?: { matrix: number[][]; classNames: string[] };
  kHistory: { k: number; accuracy: number; normalized: boolean }[];
  live?: { model: ModelHandle; classNames: string[] };
  messages: string[];
  /** 다음에 열 탭 */
  focus?: 'data' | 'chart' | 'webcam' | 'code';
}

export const emptyResult = (): ResultState => ({ history: [], showLoss: false, kHistory: [], messages: [] });

export interface RunnerHooks {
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
}

export type RunStatus = 'idle' | 'running' | 'paused' | 'stepping' | 'done' | 'error' | 'stopped';

class Stopped extends Error {}
class StepFailure extends Error {
  constructor(public blockId: string, message: string) { super(message); }
}

interface Ctx {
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
  contourBox?: { w: [number, number]; b: [number, number]; surface: number[][] };
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export class Runner {
  private stopped = false;
  private paused = false;
  private stepMode = false;
  private release: (() => void) | null = null;
  private abort = new AbortController();
  private stepCount = 0;
  running = false;

  constructor(private engine: MLEngine, private hooks: RunnerHooks, private provider: DataProvider) {}

  /** 전체 실행 (stepMode=true 면 한 칸씩) */
  async run(plan: Plan, opts: { stepMode?: boolean } = {}) {
    this.stopped = false; this.paused = false; this.stepMode = !!opts.stepMode;
    this.abort = new AbortController();
    this.running = true;
    this.stepCount = 0;
    this.hooks.status(this.stepMode ? 'stepping' : 'running');
    this.hooks.panel((p) => ({ ...p, history: [], showLoss: false, boundary: undefined, contour: undefined, network: undefined, accuracy: undefined, confusion: undefined, live: undefined, messages: [], scatter: undefined }));
    const ctx: Ctx = { history: [], loops: [], normalized: false };
    try {
      await this.runSteps(plan.steps, ctx);
      this.hooks.highlight(null);
      this.hooks.status('done');
      return { ok: true as const, ctx };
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
    void s;
  }

  private fail(s: PlanStep, msg: string): never { throw new StepFailure(s.id, msg); }

  private needTable(s: PlanStep, ctx: Ctx) {
    if (!ctx.data) this.fail(s, '먼저 데이터를 불러와야 해요.');
    return ctx.data;
  }

  private trainSet(ctx: Ctx) { return ctx.train ?? ctx.data; }

  private async mapAll(ctx: Ctx, fn: (d: TabularDataset) => Promise<TabularDataset>) {
    if (ctx.data) ctx.data = await fn(ctx.data);
    if (ctx.train) ctx.train = await fn(ctx.train);
    if (ctx.test) ctx.test = await fn(ctx.test);
    if (ctx.val) ctx.val = await fn(ctx.val);
  }

  private pushHistory(ctx: Ctx, s: StepInfo, force = false) {
    ctx.history.push(s);
    const h = ctx.history.slice();
    if (force || h.length % 3 === 0 || h.length < 5) this.hooks.panel((p) => ({ ...p, history: h }));
  }

  private lossText(st: StepInfo) {
    const parts: string[] = [];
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

  private async exec(s: PlanStep, ctx: Ctx, depth: number) {
    const e = this.engine;
    const a = s.args;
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
        Object.assign(ctx, { data: d, train: undefined, test: undefined, val: undefined, normalized: false });
        this.hooks.preview(s.id, `${d.rows.length}줄`);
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
        const { train, test } = await e.split(d, Number(a.RATIO) / 100);
        ctx.train = train;
        if (a.AS === 'validation') { ctx.val = test; ctx.test = undefined; } else { ctx.test = test; ctx.val = undefined; }
        this.hooks.preview(s.id, `훈련 ${train.rows.length} / ${a.AS === 'validation' ? '검증' : '테스트'} ${test.rows.length}`);
        break;
      }
      case 'data_take': {
        this.needTable(s, ctx);
        const n = Number(a.N);
        if (ctx.train) ctx.train = await e.take(ctx.train, n); else ctx.data = await e.take(ctx.data!, n);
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

      // ----- 모델 -----
      case 'model_knn':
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
        break;
      case 'train_fit':
      case 'train_epochs': {
        const m = ctx.model ?? this.fail(s, '먼저 모델 블록이 있어야 해요.');
        const data = m.type === 'transfer' ? ctx.images! : this.trainSet(ctx)!;
        const epochs = s.op === 'train_epochs' ? Number(a.EPOCHS) : m.type === 'knn' || m.type === 'transfer' ? 1 : 50;
        if (m.type === 'transfer') this.hooks.preview(s.id, '학습 중…');
        const st = await m.fit(data, {
          epochs, validation: ctx.val, signal: this.abort.signal,
          onStep: (info) => {
            if (m.type !== 'knn') this.pushHistory(ctx, info);
            this.hooks.preview(s.id, `${Math.round((info.epoch / Math.max(epochs, 1)) * 100) || 100}% · ${this.lossText(info)}`);
          },
        });
        if (this.stopped) throw new Stopped();
        ctx.lastFit = st;
        if (st.diverged) this.warnOnce(ctx, s, '손실이 폭발했어요(발산). 학습률을 줄여 보세요.');
        this.hooks.panel((p) => ({ ...p, history: ctx.history.slice() }));
        this.hooks.preview(s.id, `✔ ${this.lossText(st) || '완료'}`);
        break;
      }
      case 'train_step': {
        const m = ctx.model ?? this.fail(s, '먼저 모델 블록이 있어야 해요.');
        const st = await m.step(this.trainSet(ctx)!, { validation: ctx.val });
        ctx.lastFit = st;
        this.pushHistory(ctx, st, this.stepMode);
        this.hooks.preview(s.id, `${st.epoch}걸음 · ${this.lossText(st)}`);
        if (st.diverged) this.warnOnce(ctx, s, '손실이 폭발했어요(발산). 학습률이 너무 커서 골짜기를 넘어 튕겨 나가요.');
        break;
      }

      // ----- 평가 -----
      case 'eval_accuracy':
      case 'eval_confusion': {
        const m = ctx.model ?? this.fail(s, '먼저 모델을 학습해야 해요.');
        if (m.type === 'transfer') {
          const acc = ctx.lastFit?.accuracy;
          this.hooks.preview(s.id, acc !== undefined ? pct(acc) : '');
          this.hooks.panel((p) => ({ ...p, accuracy: { value: acc, on: '찍은 사진', count: 0 } }));
          break;
        }
        const on = ctx.test ? '테스트' : ctx.val ? '검증' : '훈련';
        const set = ctx.test ?? ctx.val ?? this.trainSet(ctx)!;
        const r: EvalResult = await m.evaluate(set);
        if (s.op === 'eval_accuracy') {
          this.hooks.preview(s.id, r.accuracy !== undefined ? `${on} ${pct(r.accuracy)}` : `MSE ${r.mse?.toFixed(2)}`);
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
        const ls = ins0.leastSquares ? [ins0.leastSquares] : [];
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
        if (m.type !== 'transfer') this.fail(s, '실시간 예측은 사진 분류 모델에서 써요.');
        const names = ctx.images!.classes.filter((c) => c.samples.length).map((c) => c.name);
        this.hooks.panel((p) => ({ ...p, live: { model: m, classNames: names }, focus: 'webcam' }));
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
