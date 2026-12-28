/**
 * 모델 역사 트랙(T1 LeNet, T3 ResNet, T5 창 훑기, T7 YOLO, T9 RNN, T10 LSTM) 블록 실행.
 * runner.ts 의 exec 가 모르는 op 를 여기로 넘긴다. 처리했으면 true.
 */
import type {
  Box, Dataset, EvalResult, Inspection, LayerBlock, MLEngine, ModelHandle, PixelDataset, PixelRow, SequenceDataset, StepInfo, TabularDataset,
} from '../engine/types';
import type { PlanStep } from './plan';
import { rawEngine } from '../engine';

export interface ExtData<T> { data: T; train?: T; test?: T; val?: T }

/** 탐지 블록이 차례로 고쳐 가는 상자 목록 */
export interface DetState {
  images: PixelRow[];
  boxes: Box[][];
  heat?: number[][][];
  grid?: { S: number; cells: Inspection['cells'] }[];
  stage: string[];
  classNames: string[];
  width: number;
  height: number;
  checked?: number;
  ms?: number;
}

export interface TrackCtx {
  px?: ExtData<PixelDataset>;
  sq?: ExtData<SequenceDataset>;
  /** v0.5 낱말 사전·바꾸기 쌍·분할 데이터 (modern.ts) */
  ot?: ExtData<Dataset>;
  /** 불러온 문장 원문 (낱말 사전·BPE용) */
  textLines?: string[];
  shifted?: boolean;
  det?: DetState;
  detector?: boolean;
  detOpts: { score: number; iou: number };
  netLabel?: string;
  /** 학습 전에 놓인 '층별 기울기 크기 보기': 학습이 끝나면 그린다 */
  gradPending?: string;
  seqLabel?: string;
  trackMetrics: Record<string, number>;
}

export interface TrackResult {
  pixels?: { ds: PixelDataset; label: string };
  sequence?: { ds: SequenceDataset };
  layerTable?: { layers: NonNullable<Inspection['layers']>; total?: number; title: string };
  featureMaps?: { input: number[]; width: number; height: number; maps: NonNullable<Inspection['featureMaps']>; truth: string; pred?: string };
  filters?: number[][][];
  mistakes?: { ds: PixelDataset; items: { index: number; y: number; predicted: number }[]; total: number };
  gradRuns?: { label: string; norms: { layer: string; norm: number }[]; acc?: number }[];
  boxes?: DetState & { iou?: number[][] };
  detectStats?: { meanIoU?: number; precision?: number; recall?: number; checked?: number; ms?: number };
  liveDetect?: { score: number; iou: number };
  hidden?: { tokens: string[]; states: number[][]; gates?: Inspection['gates']; next?: { ch: string; p: number }[]; cell: string };
  byDistance?: { label: string; rows: { distance: number; accuracy: number; count: number }[] }[];
  generated?: { prompt: string; text: string; temp: number; cell: string }[];
}

export interface TrackHooks {
  engine: MLEngine;
  seed: number;
  signal: AbortSignal;
  fail(s: PlanStep, msg: string): never;
  warn(s: PlanStep, msg: string): void;
  preview(id: string, text: string): void;
  highlight(id: string): void;
  panel(fn: (p: TrackResult & Record<string, unknown>) => Record<string, unknown>): void;
  pushHistory(st: StepInfo, force?: boolean): void;
  getModel(): ModelHandle | undefined;
  setModel(m: ModelHandle | undefined): void;
  clearTable(): void;
  /** 표 데이터 (훈련 / 평가용) */
  table(): { train?: TabularDataset; eval?: TabularDataset };
  /** 4~9단원: 표 데이터 바꾸기 (data/train/test 중 준 것만) */
  setTable?(p: { data?: TabularDataset; train?: TabularDataset; test?: TabularDataset }): void;
  /** 표 데이터 전체 (data/train/test) */
  tables?(): { data?: TabularDataset; train?: TabularDataset; test?: TabularDataset };
  /** 9단원: 안쪽 블록 실행 (flow_seeds, flow_range) */
  runBody?(steps: PlanStep[]): Promise<void>;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const BASE = import.meta.env.BASE_URL;

/** 도형 분류기는 한 번 학습해 두고 다시 쓴다 */
let shapeClassifier: { engine: string; model: ModelHandle } | undefined;

function need<T>(h: TrackHooks, s: PlanStep, v: T | undefined, msg: string): T {
  if (v === undefined || v === null) h.fail(s, msg);
  return v as T;
}

export function anyTrain(t: TrackCtx): Dataset | undefined { const e = t.px ?? t.sq ?? t.ot; return e ? e.train ?? e.data : undefined; }
export function anyEval(t: TrackCtx): { ds: Dataset; on: string } | undefined {
  const e = t.px ?? t.sq ?? t.ot;
  if (!e) return undefined;
  if (e.test) return { ds: e.test, on: '테스트' };
  if (e.val) return { ds: e.val, on: '검증' };
  return { ds: e.train ?? e.data, on: '훈련' };
}

/** 신경망 블록 안쪽 → 층 블록 목록 */
function compileLayers(steps: PlanStep[], h: TrackHooks): LayerBlock[] {
  const out: LayerBlock[] = [];
  for (const l of steps) {
    h.highlight(l.id);
    const a = l.args;
    if (l.op === 'model_layer') out.push({ kind: 'dense', units: Number(a.UNITS), activation: a.ACT as 'relu' });
    else if (l.op === 'layer_conv') out.push({ kind: 'conv', filters: Number(a.FILTERS), kernel: Number(a.SIZE), activation: a.ACT as 'relu' });
    else if (l.op === 'layer_pool') out.push({ kind: 'pool', size: Number(a.SIZE) });
    else if (l.op === 'layer_flatten') out.push({ kind: 'flatten' });
    else if (l.op === 'layer_dropout') out.push({ kind: 'dropout', rate: Number(a.RATE) });
    else if (l.op === 'layer_residual') {
      const last = out[out.length - 1];
      const shortcut = a.SKIP !== 'off';
      if (last?.kind === 'residual' && last.filters === Number(a.UNITS) && last.shortcut === shortcut) last.repeat = (last.repeat ?? 1) + 1;
      else out.push({ kind: 'residual', filters: Number(a.UNITS), shortcut, repeat: 1 });
    } else if (l.op === 'layer_repeat') {
      const inner = compileLayers(l.body?.DO ?? [], h);
      for (let i = 0; i < Number(a.TIMES); i++) for (const b of inner) {
        const last = out[out.length - 1];
        if (b.kind === 'residual' && last?.kind === 'residual' && last.filters === b.filters && last.shortcut === b.shortcut) last.repeat = (last.repeat ?? 1) + (b.repeat ?? 1);
        else out.push({ ...b });
      }
    }
  }
  return out;
}

function describeNet(blocks: LayerBlock[], table = false) {
  const conv = table ? 0 : blocks.reduce((n, b) => n + (b.kind === 'conv' ? 1 : b.kind === 'residual' ? 2 * (b.repeat ?? 1) : 0), 0);
  const dense = blocks.filter((b) => b.kind === 'dense').length + 1 + (table ? blocks.reduce((n, b) => n + (b.kind === 'residual' ? 2 * (b.repeat ?? 1) : 0), 0) : 0);
  const res = blocks.find((b) => b.kind === 'residual') as Extract<LayerBlock, { kind: 'residual' }> | undefined;
  const parts = table ? [`완전연결 ${dense}층`] : [conv ? `합성곱 ${conv}층` : '합성곱 없음', `완전연결 ${dense}층`];
  if (res) parts.unshift(res.shortcut ? '지름길 켬' : '지름길 끔');
  return parts.join(' · ');
}

const tokensText = (ds: SequenceDataset, toks: number[]) => toks.filter((t) => t > 0).map((t) => ds.vocab[t]);

async function evalSet(h: TrackHooks, t: TrackCtx, m: ModelHandle): Promise<{ r: EvalResult; on: string; ds: Dataset }> {
  const e = anyEval(t)!;
  return { r: await m.evaluate(e.ds), on: e.on, ds: e.ds };
}

function detIoU(det: DetState, engine: MLEngine) {
  const iouFn = engine.iou!;
  return det.images.map((img, i) => (img.boxes ?? []).map((g) => Math.max(0, ...det.boxes[i].map((b) => iouFn(b, g)))));
}

function detScore(det: DetState, engine: MLEngine) {
  const iouFn = engine.iou!;
  let tp = 0, fp = 0, gt = 0, sum = 0;
  det.images.forEach((img, i) => {
    const used = new Set<number>();
    for (const g of img.boxes ?? []) {
      gt++;
      let best = 0, bi = -1;
      det.boxes[i].forEach((b, j) => { if (used.has(j) || b.cls !== g.cls) return; const v = iouFn(b, g); if (v > best) { best = v; bi = j; } });
      if (best >= 0.5) { tp++; used.add(bi); sum += best; }
    }
    fp += det.boxes[i].length - used.size;
  });
  // 평균 IoU: IoU 0.5 이상으로 맞게 찾은 상자끼리의 평균 (엔진과 같은 정의)
  return { meanIoU: tp ? sum / tp : 0, precision: tp / Math.max(1, tp + fp), recall: tp / Math.max(1, gt) };
}

export const countBoxes = (d: DetState) => d.boxes.reduce((n, b) => n + b.length, 0);
export const showDet = (h: TrackHooks, det: DetState) => h.panel((p) => ({ ...p, boxes: { ...det, boxes: det.boxes.map((b) => b.slice()), stage: det.stage.slice() }, focus: 'chart' }));

export async function execTrack(s: PlanStep, t: TrackCtx, h: TrackHooks): Promise<boolean> {
  const e = h.engine;
  const a = s.args;
  switch (s.op) {
    // ---------- 데이터 ----------
    case 'data_sample': {
      const name = String(a.NAME);
      if (name === 'digits' || name === 'shapes') {
        const ds = name === 'digits' ? await e.loadPixels!('digits') : await e.generateDetection!({ n: 600, size: 64, maxObjects: 3, seed: 11 });
        h.clearTable();
        Object.assign(t, { px: { data: ds }, sq: undefined, shifted: false, det: undefined });
        h.preview(s.id, `🖼 ${ds.rows.length}장`);
        h.panel((p) => ({ ...p, pixels: { ds, label: ds.name }, sequence: undefined, focus: 'data' }));
        return true;
      }
      if (name === 'ko_sentences') {
        let lines: string[] | undefined;
        try {
          const r = await fetch(`${BASE}content/high/datasets/history/ko_sentences.json`);
          if (r.ok) { const j = await r.json(); lines = Array.isArray(j) ? j : j.sentences ?? j.lines ?? j.rows; }
        } catch { /* 파일이 없으면 기본 문장 */ }
        if (!lines?.length) lines = (await import('../engine/mockTrack')).KO_SENTENCES;
        const ds = await e.textToSequences!(lines, { unit: 'char', window: 12, name: '짧은 한국어 문장' });
        h.clearTable();
        Object.assign(t, { sq: { data: ds }, px: undefined, det: undefined, ot: undefined, textLines: lines });
        h.preview(s.id, `문장 ${lines.length}개 · 글자 ${ds.vocab.length - 1}종`);
        h.panel((p) => ({ ...p, sequence: { ds }, pixels: undefined, focus: 'data' }));
        return true;
      }
      return false;
    }
    case 'data_seq_task': {
      const kind = a.KIND === 'brackets' ? 'brackets' : 'remember_first';
      // 길이를 2~LEN 으로 섞어 거리별 정확도를 볼 수 있게 한다 (엔진 mixed)
      const ds = await e.generateSequenceTask!(kind, { n: 1200, length: Number(a.LEN), seed: h.seed, mixed: true, ...(Number(a.LEN) >= 100 && kind === 'remember_first' ? { easy: true } : {}) });
      h.clearTable();
      Object.assign(t, { sq: { data: ds }, px: undefined, det: undefined });
      h.preview(s.id, `${ds.sequences.length}개`);
      h.panel((p) => ({ ...p, sequence: { ds }, pixels: undefined, focus: 'data' }));
      return true;
    }
    case 'data_split': {
      const ext = t.px ?? t.sq;
      if (!ext) return false;
      const { train, test } = await e.splitAny!(ext.data as PixelDataset, Number(a.RATIO) / 100, a.SEED != null && a.SEED !== '' && Number(a.SEED) !== 0 ? Number(a.SEED) : h.seed);
      ext.train = train as never;
      if (a.AS === 'validation') { ext.val = test as never; ext.test = undefined; } else { ext.test = test as never; ext.val = undefined; }
      const n = (d: PixelDataset | SequenceDataset) => (d.kind === 'pixels' ? d.rows.length : d.sequences.length);
      h.preview(s.id, `훈련 ${n(train)} / ${a.AS === 'validation' ? '검증' : '테스트'} ${n(test)}`);
      return true;
    }
    case 'data_take': {
      const ext = t.px ?? t.sq;
      if (!ext) return false;
      const n = Number(a.N);
      // 엔진 v0.6 takeSome: 클래스 비율을 지켜 고른다
      const raw = rawEngine() as { takeSome?<T>(d: T, n: number): Promise<T> } | null;
      if (raw?.takeSome) {
        const target = t.px ?? t.sq!;
        const base = (target.train ?? target.data) as PixelDataset & SequenceDataset;
        const cut = await raw.takeSome(base, Math.max(2, n));
        if (target.train) target.train = cut as never; else target.data = cut as never;
        h.preview(s.id, t.px ? `${(cut as PixelDataset).rows.length}장` : `${(cut as SequenceDataset).sequences.length}개`);
        return true;
      }
      if (t.sq && !t.px) {
        const sq = t.sq;
        const base = sq.train ?? sq.data;
        const k = Math.max(2, n);
        const cut = { ...base, sequences: base.sequences.slice(0, k), labels: base.labels?.slice(0, k), distances: base.distances?.slice(0, k) };
        if (sq.train) sq.train = cut; else sq.data = cut;
        h.preview(s.id, `${cut.sequences.length}개`);
        return true;
      }
      const base = t.px!.train ?? t.px!.data;
      const cut = { ...base, rows: base.rows.slice(0, Math.max(2, n)) };
      if (t.px!.train) t.px!.train = cut; else t.px!.data = cut;
      h.preview(s.id, `${cut.rows.length}장`);
      return true;
    }
    case 'data_shift': {
      const px = need(h, s, t.px, '그림 데이터(손글씨 숫자 등)를 먼저 불러와야 해요.');
      const n = Number(a.PX);
      if (a.ON === 'test') {
        const set = px.test ?? px.val ?? h.fail(s, "테스트 데이터만 밀려면 '나누기' 블록 뒤에 놓아 주세요.");
        const moved = await e.shiftPixels!(set, n, h.seed + 1);
        if (px.test) px.test = moved; else px.val = moved;
        t.shifted = n > 0;
        h.panel((p) => ({ ...p, pixels: { ds: moved, label: `${px.test ? '테스트' : '검증'} 데이터 (±${n}px 밀림)` }, focus: 'data' }));
      } else {
        for (const k of ['data', 'train', 'test', 'val'] as const) if (px[k]) px[k] = await e.shiftPixels!(px[k]!, n, h.seed + 2);
        if (px.test || px.val) t.shifted = n > 0;
        h.panel((p) => ({ ...p, pixels: { ds: px.train ?? px.data, label: `모든 데이터 (±${n}px 밀림)` }, focus: 'data' }));
      }
      h.preview(s.id, `±${n}px`);
      return true;
    }

    // ---------- 모델 ----------
    case 'model_nn': {
      if (t.sq) h.fail(s, '글자 순서 데이터는 순환 모델 블록을 써요.');
      const px = t.px;
      const TRACK_LAYERS = ['layer_conv', 'layer_pool', 'layer_flatten', 'layer_residual', 'layer_repeat'];
      if (!px) {
        // 표 데이터 + 잔차 블록 (T3 나선 데이터): 엔진의 cnn 모델을 1차원 입력으로
        const inner = s.body?.LAYERS ?? [];
        const deep = (l: PlanStep[]): boolean => l.some((x) => TRACK_LAYERS.includes(x.op) || deep(x.body?.DO ?? []));
        if (!deep(inner)) return false;
        const tb = h.table().train ?? h.fail(s, '먼저 데이터를 불러와야 해요.');
        if (tb.task !== 'classification') h.fail(s, '이 신경망 블록은 분류 데이터에 써요.');
        const blocks = compileLayers(inner, h);
        if (blocks.some((b) => b.kind === 'conv' || b.kind === 'pool')) h.fail(s, '합성곱·풀링 층은 그림 데이터에서 써요. 표 데이터에는 층 추가와 잔차 블록을 써 보세요.');
        // 표 데이터: 잔차 블록 하나 = 지름길이 붙은 은닉층 하나 (엔진 mlp 의 shortcut)
        const layers: { units: number; activation: 'relu' | 'tanh' | 'sigmoid' }[] = [];
        let act: 'relu' | 'tanh' | 'sigmoid' = 'tanh', shortcut = false;
        for (const b of blocks) {
          if (b.kind === 'dense') { act = (b.activation === 'linear' ? 'relu' : b.activation) ?? 'relu'; layers.push({ units: b.units, activation: act }); }
          if (b.kind === 'residual') { shortcut ||= b.shortcut; for (let i = 0; i < (b.repeat ?? 1); i++) layers.push({ units: b.filters, activation: act }); }
        }
        if (layers.length > 24) h.fail(s, `은닉층이 ${layers.length}개예요. 이 도구에서는 24개까지 쌓을 수 있어요.`);
        const res = blocks.filter((b) => b.kind === 'residual').reduce((n, b) => n + ((b as { repeat?: number }).repeat ?? 1), 0);
        h.setModel(await e.createModel('mlp', { layers, shortcut, seed: h.seed }));
        t.netLabel = `${res ? (shortcut ? '지름길 켬' : '지름길 끔') + ' · ' : ''}은닉층 ${layers.length}개`;
        return true;
      }
      if (px.data.rows[0]?.boxes && px.data.rows[0].y < 0) h.fail(s, '도형 장면은 탐지용 데이터예요. YOLO 탐지 모델 블록을 써 보세요.');
      const blocks = compileLayers(s.body?.LAYERS ?? [], h);
      h.setModel(await e.createModel('cnn', { blocks, seed: h.seed }));
      t.netLabel = describeNet(blocks);
      h.preview(s.id, '');
      return true;
    }
    case 'model_yolo': {
      const px = need(h, s, t.px, "YOLO 모델 앞에 '도형 장면' 데이터가 있어야 해요.");
      if (!px.data.rows[0]?.boxes) h.fail(s, "YOLO 모델은 정답 상자가 있는 '도형 장면' 데이터를 써요.");
      h.setModel(await e.createModel('yolo', { grid: Number(a.GRID), seed: h.seed }));
      return true;
    }
    case 'model_seq': {
      const sq = need(h, s, t.sq, "순환 모델 앞에 글자 순서 데이터('짧은 한국어 문장'이나 '기억 과제')가 있어야 해요.");
      const cell = a.CELL === 'lstm' ? 'lstm' : 'rnn';
      h.setModel(await e.createModel(cell, { hidden: Number(a.HIDDEN), seed: h.seed }));
      t.seqLabel = `${cell.toUpperCase()} · ${sq.data.name}`;
      return true;
    }
    case 'model_pretrained': {
      if (a.NAME === 'yolox_nano') {
        if (typeof e.detect !== 'function') h.fail(s, 'YOLOX 탐지 모델은 아직 준비 중이에요. 곧 엔진에 들어와요.');
        h.preview(s.id, '모델 내려받는 중…');
        const blank = { width: 64, height: 64, data: new Uint8ClampedArray(64 * 64 * 4) };
        const r = await e.detect!(blank, { score: 0.9 });
        t.detector = true;
        h.setModel(undefined);
        h.preview(s.id, `✔ 준비됨 · ${Math.round(r.ms)}ms`);
        return true;
      }
      // 도형 분류기: 엔진에 있으면 엔진 것, 없으면 처음 한 번만 학습
      if (typeof e.pretrained === 'function') {
        h.preview(s.id, '도형 분류기 준비 중… (처음 한 번만)');
        h.setModel(await e.pretrained('shape_classifier'));
        h.preview(s.id, '✔ 배경·동그라미·네모·세모');
        return true;
      }
      if (!shapeClassifier || shapeClassifier.engine !== e.name) {
        h.preview(s.id, '도형 분류기 준비 중…');
        const ds = await e.generatePixels!('shapes', { n: 1600, size: 16, seed: 21 });
        const m = await e.createModel('cnn', { blocks: [{ kind: 'conv', filters: 8, kernel: 3 }, { kind: 'pool', size: 2 }, { kind: 'conv', filters: 16, kernel: 3 }, { kind: 'pool', size: 2 }, { kind: 'dense', units: 32 }], seed: 3 });
        await m.fit(ds, { epochs: 6, signal: h.signal, onStep: (st) => h.preview(s.id, `도형 분류기 준비 중… ${st.epoch}/6`) });
        shapeClassifier = { engine: e.name, model: m };
      }
      h.setModel(shapeClassifier.model);
      h.preview(s.id, '✔ 원·네모·세모·배경');
      return true;
    }

    // ---------- 탐지 ----------
    case 'detect_slide': {
      const m = need(h, s, h.getModel(), '먼저 분류 모델이 있어야 해요.');
      const px = need(h, s, t.px, "창 훑기 앞에 '도형 장면' 데이터가 있어야 해요.");
      const src = px.test ?? px.data;
      if (!src.rows[0]?.boxes) h.fail(s, "창 훑기는 '도형 장면' 데이터에서 해요.");
      const win = Number(a.WIN), stride = Number(a.STRIDE);
      if (win > src.width) h.fail(s, `창 크기는 사진 크기(${src.width})보다 작아야 해요.`);
      const images = src.rows.slice(0, 24);
      const classes = src.classNames.length;
      // 분류기의 클래스 번호 ↔ 장면의 물체 번호 (이름으로 맞춘다. 배경은 빼고)
      const cn = (await m.inspect()).classNames ?? [];
      const target = (c: number) => { const k = cn.indexOf(src.classNames[c]); return k >= 0 ? k : cn.length > classes && cn[0] === '배경' ? c + 1 : c; };
      const det: DetState = { images, boxes: [], heat: [], stage: [], classNames: src.classNames, width: src.width, height: src.height, checked: 0, ms: 0 };
      for (const img of images) {
        const all: Box[] = [];
        let heat: number[][] | undefined;
        for (let c = 0; c < classes; c++) {
          const r = await e.scanWindows!(m, img, { window: win, stride, targetClass: target(c), score: 0.2 });
          all.push(...r.boxes.map((b) => ({ ...b, cls: c })));
          heat = heat ? heat.map((row, i) => row.map((v, j) => Math.max(v, r.heat[i]?.[j] ?? 0))) : r.heat;
          det.ms! += r.ms;
          if (c === 0) det.checked! += r.checked ?? r.heat.flat().length;
        }
        det.boxes.push(all); det.heat!.push(heat ?? []);
      }
      det.stage.push(`창 훑기: 사진마다 창 ${Math.round(det.checked! / images.length)}개 검사 → 후보 ${countBoxes(det)}개`);
      t.det = det;
      t.trackMetrics.windowsChecked = det.checked! / images.length;
      t.trackMetrics.detectMs = det.ms! / images.length;
      h.preview(s.id, `창 ${Math.round(det.checked! / images.length)}개/장 · ${Math.round(det.ms! / images.length)}ms/장`);
      showDet(h, det);
      return true;
    }
    case 'detect_run': {
      if (t.detector) h.fail(s, "YOLOX는 '웹캠 실시간 탐지' 블록으로 써요. 신뢰도·NMS 블록은 그 앞에 놓으면 기준이 바뀌어요.");
      const m = need(h, s, h.getModel(), '먼저 탐지 모델을 학습해야 해요.');
      if (typeof m.detect !== 'function') h.fail(s, "물체 탐지하기는 YOLO 탐지 모델에서 써요. 분류 모델은 '창 훑기'를 써 보세요.");
      const px = need(h, s, t.px, '도형 장면 데이터가 있어야 해요.');
      const src = px.test ?? px.data;
      const images = src.rows.slice(0, 24);
      const t0 = performance.now();
      const boxes: Box[][] = [];
      for (const img of images) boxes.push(await m.detect!(img.x as Float32Array, { score: 0.05, nms: false }));
      const ms = (performance.now() - t0) / images.length;
      const det: DetState = { images, boxes, stage: [], classNames: src.classNames, width: src.width, height: src.height, ms: ms * images.length, checked: 1 };
      det.stage.push(`한 번에 탐지: 후보 ${countBoxes(det)}개 (정리 전)`);
      t.det = det;
      t.trackMetrics.detectMs = ms;
      t.trackMetrics.windowsChecked = 1;
      h.preview(s.id, `후보 ${countBoxes(det)}개 · ${ms.toFixed(1)}ms/장`);
      showDet(h, det);
      return true;
    }
    case 'detect_conf': {
      const th = Number(a.CONF);
      t.detOpts.score = th;
      if (t.detector) { h.preview(s.id, `기준 ${th}`); return true; }
      const det = need(h, s, t.det, "먼저 '물체 탐지하기'나 '창 훑기'로 후보 상자를 찾아야 해요.");
      const before = countBoxes(det);
      det.boxes = det.boxes.map((bs) => bs.filter((b) => (b.score ?? 0) >= th));
      det.stage.push(`신뢰도 ${th} 미만 지우기: ${before} → ${countBoxes(det)}개`);
      h.preview(s.id, `${before} → ${countBoxes(det)}개`);
      showDet(h, det);
      return true;
    }
    case 'detect_nms': {
      const th = Number(a.IOU);
      t.detOpts.iou = th;
      if (t.detector) { h.preview(s.id, `IoU ${th}`); return true; }
      const det = need(h, s, t.det, "먼저 '물체 탐지하기'나 '창 훑기'로 후보 상자를 찾아야 해요.");
      const before = countBoxes(det);
      det.boxes = det.boxes.map((bs) => e.nms!(bs, { iou: th }));
      det.stage.push(`겹친 상자 정리 (IoU > ${th}): ${before} → ${countBoxes(det)}개`);
      h.preview(s.id, `${before} → ${countBoxes(det)}개`);
      showDet(h, det);
      return true;
    }
    case 'eval_iou': {
      const det = need(h, s, t.det, '먼저 상자를 찾아야 IoU를 잴 수 있어요.');
      const ious = detIoU(det, e);
      const mean = detScore(det, e).meanIoU;
      t.trackMetrics.meanIoU = mean;
      h.preview(s.id, `평균 IoU ${mean.toFixed(2)}`);
      h.panel((p) => ({ ...p, boxes: { ...det, iou: ious }, detectStats: { ...(p.detectStats as object), meanIoU: mean }, focus: 'chart' }));
      return true;
    }
    case 'eval_detect': {
      const det = need(h, s, t.det, '먼저 상자를 찾아야 성적을 낼 수 있어요.');
      const r = detScore(det, e);
      Object.assign(t.trackMetrics, r);
      h.preview(s.id, `정밀도 ${pct(r.precision)} · 재현율 ${pct(r.recall)}`);
      h.panel((p) => ({ ...p, detectStats: { ...r, checked: t.trackMetrics.windowsChecked, ms: t.trackMetrics.detectMs }, focus: 'chart' }));
      return true;
    }

    // ---------- 순서 ----------
    case 'eval_by_length': {
      const m = need(h, s, h.getModel(), '먼저 순환 모델을 학습해야 해요.');
      if (!t.sq || t.sq.data.task !== 'classify') h.fail(s, "거리별 정확도는 '기억 과제' 데이터에서 볼 수 있어요.");
      const { r } = await evalSet(h, t, m);
      let rows = r.byDistance ?? [];
      if (!rows.length) h.fail(s, '이 엔진은 아직 거리별 정확도를 주지 않아요.');
      // 거리가 10가지보다 많으면 5칸씩 묶어 막대 수를 줄인다
      if (rows.length > 10) {
        const w = Math.ceil(Math.max(...rows.map((x) => x.distance)) / 8 / 5) * 5 || 5;
        const g = new Map<number, { c: number; n: number }>();
        for (const x of rows) { const k = Math.ceil(x.distance / w) * w; const v = g.get(k) ?? { c: 0, n: 0 }; v.c += x.accuracy * x.count; v.n += x.count; g.set(k, v); }
        rows = [...g.entries()].sort((p, q) => p[0] - q[0]).map(([distance, v]) => ({ distance, accuracy: v.c / Math.max(1, v.n), count: v.n }));
      }
      t.trackMetrics.accLong = rows[rows.length - 1].accuracy;
      const label = t.seqLabel ?? m.type;
      h.preview(s.id, `가장 먼 거리 ${pct(rows[rows.length - 1].accuracy)}`);
      h.panel((p) => ({ ...p, byDistance: [...((p.byDistance as TrackResult['byDistance']) ?? []).filter((x) => x.label !== label), { label, rows }].slice(-4), focus: 'chart' }));
      return true;
    }
    case 'gen_text': {
      const m = need(h, s, h.getModel(), '먼저 순환 모델을 학습해야 해요.');
      if (typeof m.generate !== 'function' || t.sq?.data.task !== 'next') h.fail(s, "글자 만들기는 '짧은 한국어 문장'으로 학습한 순환 모델에서 써요.");
      const prompt = String(a.START ?? '');
      const temp = Number(a.TEMP);
      const out = await m.generate!(prompt, Number(a.N), { temperature: temp, seed: h.seed });
      // 엔진은 이어 쓴 부분만, 가짜 엔진은 시작 글자까지 돌려준다
      const text = out.startsWith(prompt) ? out : prompt + out;
      const cell = m.type.toUpperCase();
      h.panel((p) => ({ ...p, generated: [...((p.generated as TrackResult['generated']) ?? []), { prompt, text, temp, cell }].slice(-6), focus: 'chart' }));
      return true;
    }
    case 'vis_hidden':
    case 'vis_gates': {
      const m = need(h, s, h.getModel(), '먼저 순환 모델을 학습해야 해요.');
      const sq = need(h, s, t.sq, '글자 순서 데이터가 있어야 해요.');
      if (s.op === 'vis_gates' && m.type !== 'lstm') h.fail(s, '게이트는 LSTM에만 있어요. 순환 모델 블록에서 LSTM을 골라 보세요.');
      if (m.type !== 'rnn' && m.type !== 'lstm') h.fail(s, '은닉 상태는 순환 모델에서 볼 수 있어요.');
      const src = sq.test ?? sq.data;
      let toks: number[];
      if (src.task === 'next') {
        const first = (Array.isArray(src.text) ? String(src.text[0] ?? '') : String(src.text ?? '').split('\n')[0]) || '';
        const idx = new Map(src.vocab.map((c, i) => [c, i]));
        toks = [...first].slice(0, 24).map((c) => idx.get(c) ?? 0).filter((x) => x > 0);
      } else toks = src.sequences[0].filter((x) => x > 0).slice(-30);
      const ins = await m.inspect({ statesFor: toks });
      if (!ins.states?.length) h.fail(s, '이 엔진은 아직 은닉 상태를 주지 않아요.');
      const next = ins.nextProbs ? ins.nextProbs.map((p, i) => ({ ch: src.task === 'next' ? src.vocab[i] : (src.classNames?.[i] ?? String(i)), p })).sort((x, y) => y.p - x.p).slice(0, 5) : undefined;
      h.panel((p) => ({ ...p, hidden: { tokens: tokensText(src, toks), states: ins.states!, gates: s.op === 'vis_gates' ? ins.gates : (p.hidden as TrackResult['hidden'])?.gates, next, cell: m.type.toUpperCase() }, focus: 'chart' }));
      return true;
    }

    // ---------- CNN 결과 ----------
    case 'vis_featuremaps': {
      const m = need(h, s, h.getModel(), '먼저 신경망을 학습해야 해요.');
      const px = need(h, s, t.px, '그림 데이터가 있어야 해요.');
      const src = px.test ?? px.data;
      const row = src.rows[0];
      const ins = await m.inspect({ featureMapsFor: row.x });
      if (!ins.featureMaps?.length) h.fail(s, '합성곱 층이 없으면 특징 맵이 없어요. 신경망 안에 합성곱 층을 넣어 보세요.');
      const fl = new Map((ins.layers ?? []).map((l) => [l.name, l.label ?? l.name]));
      ins.featureMaps = ins.featureMaps!.map((f) => ({ ...f, layer: fl.get(f.layer) ?? f.layer }));
      const pr = await m.predict(row.x as number[]);
      h.panel((p) => ({ ...p, featureMaps: { input: Array.from(row.x), width: src.width, height: src.height, maps: ins.featureMaps!, truth: src.classNames[row.y] ?? '', pred: src.classNames[pr.value] }, layerTable: ins.layers ? { layers: ins.layers, total: ins.totalParams, title: t.netLabel ?? '' } : p.layerTable, focus: 'chart' }));
      return true;
    }
    case 'vis_filters': {
      const m = need(h, s, h.getModel(), '먼저 신경망을 학습해야 해요.');
      const ins = await m.inspect();
      if (!ins.filters?.length) h.fail(s, '합성곱 층이 없으면 필터가 없어요.');
      h.panel((p) => ({ ...p, filters: ins.filters, focus: 'chart' }));
      return true;
    }
    case 'vis_mistakes': {
      const m = need(h, s, h.getModel(), '먼저 신경망을 학습해야 해요.');
      if (!t.px) h.fail(s, '틀린 그림은 그림 데이터에서 볼 수 있어요.');
      const { r, ds } = await evalSet(h, t, m);
      const pds = ds as PixelDataset;
      // 엔진은 번호 배열, 가짜 엔진은 {index, y, predicted}
      const raw = (r.mistakeIndices ?? []) as unknown[];
      const items = raw.slice(0, 24).map((v) => (typeof v === 'number'
        ? { index: v, y: pds.rows[v]?.y ?? -1, predicted: (r.mistakes as { index?: number; predicted: number }[] | undefined)?.find((q) => q.index === v)?.predicted ?? -1 }
        : v as { index: number; y: number; predicted: number })).filter((it) => pds.rows[it.index]);
      h.panel((p) => ({ ...p, mistakes: { ds: pds, items, total: Math.round((1 - (r.accuracy ?? 1)) * r.count) }, focus: 'chart' }));
      return true;
    }
    case 'vis_grad_norms': {
      const m = need(h, s, h.getModel(), '먼저 신경망을 학습해야 해요.');
      const ins = await m.inspect();
      const lab = new Map((ins.layers ?? []).map((l) => [l.name, l.label ?? l.name]));
      const norms = (ins.gradNorms ?? []).map((g) => ({ ...g, layer: lab.get(g.layer) ?? g.layer }));
      if (!norms.length) {
        if (m.type !== 'cnn' && m.type !== 'mlp') h.fail(s, '층별 기울기 크기는 신경망 만들기 블록(층을 쌓은 신경망)에서 볼 수 있어요.');
        t.gradPending = s.id;
        h.preview(s.id, '학습이 끝나면 그려요');
        return true;
      }
      t.gradPending = undefined;
      // 도전 카드 지표: 첫 에폭에 입력 쪽 첫 층으로 전해진 기울기 크기 (엔진 firstGradNorms), 없으면 마지막 값
      t.trackMetrics.firstGradNorm = ins.firstGradNorms?.[0]?.norm ?? norms[0].norm;
      const evalSetFor = t.px ? (t.px.test ?? t.px.val) : h.table().eval;
      const acc = evalSetFor ? (await m.evaluate(evalSetFor)).accuracy : undefined;
      h.preview(s.id, `입력 쪽 ${norms[0].norm.toExponential(1)}`);
      const label = t.netLabel ?? '신경망';
      h.panel((p) => ({ ...p, gradRuns: [...((p.gradRuns as TrackResult['gradRuns']) ?? []).filter((x) => x.label !== label), { label, norms, acc }].slice(-3), layerTable: ins.layers ? { layers: ins.layers, total: ins.totalParams, title: label } : p.layerTable, focus: 'chart' }));
      return true;
    }
    case 'vis_grid': {
      const m = need(h, s, h.getModel(), '먼저 YOLO 모델을 학습해야 해요.');
      if (m.type !== 'yolo') h.fail(s, '격자는 YOLO 탐지 모델에서 볼 수 있어요.');
      const px = need(h, s, t.px, '도형 장면 데이터가 있어야 해요.');
      const src = px.test ?? px.data;
      const det: DetState = t.det ?? { images: src.rows.slice(0, 24), boxes: src.rows.slice(0, 24).map(() => []), stage: [], classNames: src.classNames, width: src.width, height: src.height };
      det.grid = [];
      for (const img of det.images.slice(0, 6)) {
        const ins = await m.inspect({ gridFor: img.x });
        det.grid.push({ S: m.config.grid ?? ins.cells?.length ?? 4, cells: ins.cells });
      }
      t.det = det;
      showDet(h, det);
      return true;
    }
    case 'vis_boxes': {
      const det = need(h, s, t.det, "먼저 '물체 탐지하기'나 '창 훑기'로 상자를 찾아야 해요.");
      showDet(h, det);
      return true;
    }
    case 'vis_live_detect': {
      if (!t.detector) h.fail(s, "웹캠 실시간 탐지는 '미리 학습된 모델 YOLOX-nano'와 함께 써요.");
      h.panel((p) => ({ ...p, liveDetect: { ...t.detOpts }, focus: 'webcam' }));
      return true;
    }
  }
  return false;
}

/** 실행이 끝난 뒤 트랙 지표 (도전 카드) */
export async function trackMetrics(t: TrackCtx, m: ModelHandle | undefined, lastFit: StepInfo | undefined) {
  const out: Record<string, number> = { ...t.trackMetrics };
  if (m && (t.px || t.sq) && m.type !== 'yolo') {
    try {
      const ev = anyEval(t);
      if (ev && ev.on !== '훈련') {
        const r = await m.evaluate(ev.ds);
        if (r.accuracy !== undefined) { out.testAccuracy = r.accuracy; if (t.shifted) out.shiftedAccuracy = r.accuracy; }
        if (r.byDistance?.length && out.accLong === undefined) out.accLong = r.byDistance[r.byDistance.length - 1].accuracy;
      }
      const tr = anyTrain(t);
      if (tr && lastFit?.accuracy !== undefined) out.trainAccuracy = lastFit.accuracy;
      const ins = await m.inspect();
      if (ins.totalParams !== undefined) out.params = ins.totalParams;
      if (out.firstGradNorm === undefined) { const f = ins.firstGradNorms?.[0]?.norm ?? ins.gradNorms?.[0]?.norm; if (f !== undefined) out.firstGradNorm = f; }
    } catch { /* 학습 전 */ }
  }
  if (m?.type === 'yolo' && t.px?.test && out.precision === undefined) {
    try { const r = await m.evaluate(t.px.test); Object.assign(out, { meanIoU: r.meanIoU, precision: r.precision, recall: r.recall }); } catch { /* 학습 전 */ }
  }
  for (const k of Object.keys(out)) if (out[k] === undefined || Number.isNaN(out[k])) delete out[k];
  return out;
}
