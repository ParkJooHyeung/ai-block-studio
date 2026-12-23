import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { classNamesOf, numClasses, requireTable } from '../core/util';
import type { Dataset, LayerSpec, PixelDataset, Row, TabularDataset } from '../types';
import { validateLayers } from './mlp';
import { Network, type TrainOptions } from './network';

/**
 * v0.9 4단원 N33 보호 도구: 차분 프라이버시 학습(DP-SGD)과 연합학습(반별 모델 평균).
 * 둘 다 순수 JS 소형 신경망(Network)으로 브라우저에서 바로 학습한다.
 */

export interface PrivateOptions {
  /** 노이즈 배수 σ (0 = 노이즈 없음). 기울기 합에 N(0, (σ·clip)²) 를 더한다 */
  noise?: number;
  /** 한 사람(행) 기울기의 최대 길이 C (기본 1). 0 이하 = 자르지 않음 */
  clip?: number;
  epochs?: number;
  batchSize?: number;
  learningRate?: number;
  layers?: LayerSpec[];
  seed?: number;
  /** ε 계산의 δ (기본 1/훈련 행 수) */
  delta?: number;
}

export interface PrivateResult {
  noise: number;
  clip: number;
  accuracy: number;
  trainAccuracy: number;
  /** 훈련 정확도 − 테스트 정확도 (클수록 훈련 데이터를 외웠다) */
  gap: number;
  /** 테스트 손실 − 훈련 손실 (멤버십 추론이 쓰는 차이) */
  lossGap: number;
  /** 대략적인 프라이버시 예산 ε (작을수록 강하게 보호). 노이즈 0 이면 null */
  epsilon: number | null;
  delta: number;
  /** 에폭마다 테스트 정확도 */
  history: { epoch: number; accuracy: number }[];
  ms: number;
}

const DEFAULT_LAYERS: LayerSpec[] = [{ units: 16, activation: 'relu' }];

function makeNet(d: TabularDataset, layers: LayerSpec[] | undefined, seed: number) {
  const hidden = layers ?? DEFAULT_LAYERS;
  validateLayers(hidden);
  return new Network([d.features.length, ...hidden.map((l) => l.units), numClasses(d)], hidden.map((l) => l.activation), 'softmax', seed);
}

/** 그림 데이터는 픽셀을 펴서 표로 (완전연결 신경망용) */
export function asTable(d: Dataset): TabularDataset {
  const p = d as PixelDataset;
  if (p && p.kind === 'pixels') {
    const n = p.width * p.height * p.channels;
    return { kind: 'table', name: p.name, features: Array.from({ length: n }, (_, i) => `p${i}`), label: '정답', task: 'classification', classNames: p.classNames.slice(), rows: p.rows.map((r) => ({ x: r.x as number[], y: r.y, ...((r as { group?: string }).group !== undefined ? { group: (r as { group?: string }).group } : {}) })) };
  }
  return d as TabularDataset;
}

function classification(d: Dataset, who: string) {
  const t = requireTable(asTable(d), who);
  if (t.task !== 'classification') throw new EngineError('BAD_CONFIG', `${who}: 분류 데이터만 쓸 수 있어요.`);
  return t;
}

function lossAcc(net: Network, d: TabularDataset) {
  return net.loss(d.rows.map((r) => r.x), d.rows.map((r) => r.y)) as { loss: number; accuracy: number };
}

/**
 * 표집 가우스 메커니즘의 RDP 근사 ε(α) ≈ 2q²α/σ² 를 T 걸음 합친 뒤 (ε, δ) 로 바꾼다.
 * 교실용 대략값 (정확한 회계는 Opacus·TF Privacy 의 RDP 회계를 쓴다).
 */
export function approxEpsilon(o: { noise: number; sampleRate: number; steps: number; delta: number }): number | null {
  if (!(o.noise > 0)) return null;
  let best = Infinity;
  for (let a = 1.25; a <= 256; a *= 1.1) {
    const e = (o.steps * 2 * o.sampleRate ** 2 * a) / o.noise ** 2 + Math.log(1 / o.delta) / (a - 1);
    if (e < best) best = e;
  }
  return best;
}

/** DP-SGD 1에폭: 행마다 기울기를 clip 길이로 자르고, 합에 N(0,(σ·clip)²) 를 더해 평균. 돌려주는 값 = 걸음 수 */
function dpEpoch(net: Network, d: TabularDataset, p: { noise: number; clip: number; o: TrainOptions; rng: Rng }): number {
  const X = d.rows.map((r) => r.x);
  const Y = d.rows.map((r) => r.y);
  const bs = Math.max(1, Math.min(X.length, p.o.batchSize));
  const idx = p.rng.shuffle(X.map((_, i) => i));
  let steps = 0;
  for (let s = 0; s < idx.length; s += bs) {
    const batch = idx.slice(s, s + bs);
    const sumW = net.W.map((w) => new Float64Array(w.length));
    const sumB = net.B.map((b) => new Float64Array(b.length));
    for (const n of batch) {
      const { gW, gB } = net.gradients([n], X, Y);
      let sq = 0;
      for (const g of [...gW, ...gB]) for (let i = 0; i < g.length; i++) sq += g[i] * g[i];
      const f = p.clip > 0 ? Math.min(1, p.clip / (Math.sqrt(sq) + 1e-12)) : 1;
      for (let l = 0; l < gW.length; l++) {
        const a = sumW[l], g = gW[l];
        for (let i = 0; i < g.length; i++) a[i] += g[i] * f;
        const b = sumB[l], h = gB[l];
        for (let i = 0; i < h.length; i++) b[i] += h[i] * f;
      }
    }
    const sd = p.noise * (p.clip > 0 ? p.clip : 1);
    const m = batch.length;
    for (const g of [...sumW, ...sumB]) for (let i = 0; i < g.length; i++) g[i] = (g[i] + (sd > 0 ? p.rng.normal() * sd : 0)) / m;
    net.applyGradients(sumW, sumB, p.o);
    steps++;
  }
  return steps;
}

/** N33 차분 프라이버시 학습 (DP-SGD): 행마다 기울기를 clip 길이로 자르고, 합에 노이즈를 더해 평균 */
export async function trainPrivate(train: Dataset, test: Dataset, opts: PrivateOptions = {}): Promise<PrivateResult> {
  const t0 = performance.now();
  const tr = classification(train, '차분 프라이버시 학습');
  const te = classification(test, '차분 프라이버시 평가');
  const noise = Math.max(0, opts.noise ?? 1);
  const clip = opts.clip ?? 1;
  const epochs = Math.max(1, Math.min(500, Math.round(opts.epochs ?? 30)));
  const bs = Math.max(1, Math.min(tr.rows.length, Math.round(opts.batchSize ?? 32)));
  const seed = opts.seed ?? 42;
  const net = makeNet(tr, opts.layers, seed);
  const rng = new Rng(seed + 1);
  const o: TrainOptions = { learningRate: opts.learningRate ?? 0.01, batchSize: bs, optimizer: 'adam', l2: 0 };
  const history: PrivateResult['history'] = [];
  let steps = 0;
  for (let e = 0; e < epochs; e++) {
    steps += dpEpoch(net, tr, { noise, clip, o, rng });
    history.push({ epoch: e + 1, accuracy: lossAcc(net, te).accuracy });
  }
  const a = lossAcc(net, tr);
  const b = lossAcc(net, te);
  const delta = opts.delta ?? 1 / tr.rows.length;
  return {
    noise,
    clip,
    accuracy: b.accuracy,
    trainAccuracy: a.accuracy,
    gap: a.accuracy - b.accuracy,
    lossGap: b.loss - a.loss,
    epsilon: approxEpsilon({ noise, sampleRate: bs / tr.rows.length, steps, delta }),
    delta,
    history,
    ms: performance.now() - t0,
  };
}

/** N33 노이즈 크기별로 다시 학습해 정확도·ε 비교 */
export async function privacySweep(train: Dataset, test: Dataset, noises: number[] = [0, 0.5, 1, 2, 4], opts: Omit<PrivateOptions, 'noise'> = {}) {
  const out: Omit<PrivateResult, 'history'>[] = [];
  for (const noise of noises) {
    const { history: _h, ...r } = await trainPrivate(train, test, { ...opts, noise });
    out.push(r);
  }
  return out;
}

export interface FederatedOptions {
  rounds?: number;
  /** 라운드마다 반에서 도는 에폭 수 (기본 1) */
  localEpochs?: number;
  batchSize?: number;
  learningRate?: number;
  layers?: LayerSpec[];
  seed?: number;
  /** 반 수 (기본 4, 행에 group 이 있고 mode 가 없으면 group 으로 나눔) */
  clients?: number;
  /** 'iid' = 고르게 섞어 나눔, 'byclass' = 정답 순으로 잘라 반마다 몇 종류만 */
  mode?: 'iid' | 'byclass' | 'group';
  /** 반 안에서 차분 프라이버시 학습 (DP-SGD) */
  dp?: { noise?: number; clip?: number };
  /** 비교(반 혼자 학습, 한곳에 모아 학습)도 계산 (기본 true. 큰 그림 데이터에서는 끄면 3배 빠름) */
  compare?: boolean;
}

export interface FederatedResult {
  clients: { name: string; count: number; classes: number[] }[];
  /** 라운드마다: 반별 모델(평균 직전)과 평균 모델의 테스트 정확도 */
  history: { round: number; clients: { name: string; accuracy: number }[]; average: number }[];
  /** 마지막 평균 모델 */
  accuracy: number;
  /** compare: 반마다 자기 데이터로만 같은 에폭 학습 (평균 안 함) */
  localOnly?: { name: string; count: number; accuracy: number }[];
  /** compare: 모든 데이터를 한곳에 모아 학습 (개인정보가 한곳에 모임) */
  central?: number;
  /** dp 를 켰을 때 대략 ε (반마다) */
  epsilon?: number | null;
  ms: number;
}

/** 반별로 행 나누기 (H24 data_clients). 숫자만 주면 반 수 */
export function splitClients(d: Dataset, opts: number | { n?: number; mode?: 'iid' | 'byclass' | 'group'; seed?: number } = {}): { name: string; data: TabularDataset }[] {
  const t = requireTable(asTable(d), '반별 나누기');
  const o = typeof opts === 'number' ? { n: opts } : opts;
  const k = Math.max(1, Math.min(20, Math.round(o.n ?? 4)));
  const mode = o.mode ?? (t.rows.some((r) => r.group !== undefined) ? 'group' : 'iid');
  const map = new Map<string, Row[]>();
  const put = (name: string, r: Row) => {
    if (!map.has(name)) map.set(name, []);
    map.get(name)!.push(r);
  };
  if (mode === 'group') for (const r of t.rows) put(r.group ?? '(없음)', r);
  else {
    const rows = new Rng(o.seed ?? 5).shuffle(t.rows.slice());
    if (mode === 'byclass') rows.sort((a, b) => a.y - b.y);
    const per = Math.ceil(rows.length / k);
    rows.forEach((r, i) => put(`${(mode === 'byclass' ? Math.floor(i / per) : i % k) + 1}반`, r));
  }
  return [...map.entries()].sort((a, b) => a[0].localeCompare(b[0], 'ko', { numeric: true })).map(([name, rows]) => ({ name, data: { ...t, raw: undefined, name: `${t.name} (${name})`, rows } }));
}

/** N33 연합학습 (FedAvg): 데이터는 반에 두고, 반별로 학습한 가중치만 모아 행 수로 가중 평균 */
export async function federatedTrain(train: Dataset, test: Dataset, opts: FederatedOptions = {}): Promise<FederatedResult> {
  const t0 = performance.now();
  const tr = classification(train, '연합학습');
  const te = classification(test, '연합학습 평가');
  const rounds = Math.max(1, Math.min(200, Math.round(opts.rounds ?? 10)));
  const local = Math.max(1, Math.min(50, Math.round(opts.localEpochs ?? 1)));
  const seed = opts.seed ?? 42;
  const o: TrainOptions = { learningRate: opts.learningRate ?? (opts.dp ? 0.01 : 0.02), batchSize: opts.batchSize ?? (opts.dp ? 32 : 16), optimizer: 'adam', l2: 0 };
  const parts = splitClients(tr, { n: opts.clients, mode: opts.mode, seed });
  const full = { ...tr, classNames: classNamesOf(tr) };
  const global = makeNet(full, opts.layers, seed);
  const nets = parts.map((_, i) => makeNet(full, opts.layers, seed + 10 + i));
  const rng = new Rng(seed + 3);
  const dp = opts.dp ? { noise: Math.max(0, opts.dp.noise ?? 1), clip: opts.dp.clip ?? 1 } : undefined;
  const total = parts.reduce((s, p) => s + p.data.rows.length, 0);
  const history: FederatedResult['history'] = [];
  let maxSteps = 0;
  const trainLocal = (net: Network, d: TabularDataset) => {
    if (dp) return dpEpoch(net, d, { ...dp, o, rng });
    net.trainEpoch(d.rows.map((r) => r.x), d.rows.map((r) => r.y), o);
    return 0;
  };
  for (let r = 0; r < rounds; r++) {
    const g = global.getParams();
    const accs: { name: string; accuracy: number }[] = [];
    const sumW = g.W.map((w) => new Float64Array(w.length));
    const sumB = g.B.map((b) => new Float64Array(b.length));
    let st = 0;
    parts.forEach((p, i) => {
      const net = nets[i];
      net.setParams(g);
      let k = 0;
      for (let e = 0; e < local; e++) k += trainLocal(net, p.data);
      st = Math.max(st, k);
      accs.push({ name: p.name, accuracy: lossAcc(net, te).accuracy });
      const w = p.data.rows.length / total;
      const q = net.getParams();
      q.W.forEach((a, l) => a.forEach((v, j) => (sumW[l][j] += v * w)));
      q.B.forEach((a, l) => a.forEach((v, j) => (sumB[l][j] += v * w)));
    });
    maxSteps += st;
    global.setParams({ W: sumW, B: sumB });
    history.push({ round: r + 1, clients: accs, average: lossAcc(global, te).accuracy });
  }
  const res: FederatedResult = {
    clients: parts.map((p) => ({ name: p.name, count: p.data.rows.length, classes: [...new Set(p.data.rows.map((x) => x.y))].sort((a, b) => a - b) })),
    history,
    accuracy: history[history.length - 1].average,
    ms: 0,
  };
  if (dp) {
    const smallest = Math.min(...parts.map((p) => p.data.rows.length));
    res.epsilon = approxEpsilon({ noise: dp.noise, sampleRate: Math.min(1, o.batchSize / smallest), steps: maxSteps, delta: 1 / smallest });
  }
  if (opts.compare !== false) {
    res.localOnly = parts.map((p, i) => {
      const net = makeNet(full, opts.layers, seed + 100 + i);
      for (let e = 0; e < rounds * local; e++) trainLocal(net, p.data);
      return { name: p.name, count: p.data.rows.length, accuracy: lossAcc(net, te).accuracy };
    });
    const c = makeNet(full, opts.layers, seed);
    for (let e = 0; e < rounds * local; e++) trainLocal(c, tr);
    res.central = lossAcc(c, te).accuracy;
  }
  res.ms = performance.now() - t0;
  return res;
}

// ---------- 합성 데이터 ----------

const CLUBS = ['축구부', '미술부', '과학부'];

/**
 * H24 반별 동아리 데이터: 특징 [운동 시간, 그림 시간] (주당 시간, 0~10), 정답 = 동아리 3개.
 * skew(0~1) 가 클수록 반마다 한두 동아리 학생만 많다 (반끼리 데이터가 다름 = 연합학습이 필요한 상황).
 */
export function generateClassRecords(o: { classes?: number; perClass?: number; skew?: number; noise?: number; seed?: number } = {}): TabularDataset {
  const rng = new Rng(o.seed ?? 24);
  const K = Math.max(2, Math.min(8, Math.round(o.classes ?? 4)));
  const per = Math.max(5, Math.min(1000, Math.round(o.perClass ?? 60)));
  const skew = Math.min(1, Math.max(0, o.skew ?? 0.8));
  const noise = o.noise ?? 1.2;
  const centers = [
    [7, 2],
    [2, 7],
    [6, 6.5],
  ];
  const rows: Row[] = [];
  for (let c = 0; c < K; c++) {
    const main = c % 3;
    for (let i = 0; i < per; i++) {
      const y = rng.next() < skew ? main : rng.int(3);
      const [cx, cy] = centers[y];
      const clamp = (v: number) => Math.round(Math.min(10, Math.max(0, v)) * 10) / 10;
      rows.push({ x: [clamp(cx + rng.normal() * noise), clamp(cy + rng.normal() * noise)], y, group: `${c + 1}반` });
    }
  }
  return { kind: 'table', name: '반별 동아리 기록', features: ['운동 시간', '그림 시간'], label: '동아리', task: 'classification', classNames: CLUBS.slice(), rows: rng.shuffle(rows) };
}

/**
 * H11 집단별 데이터: 특징 [공부 시간, 모의고사 점수], 정답 합격/불합격, 집단 A·B.
 * B 는 minority 비율(기본 0.15)만큼 적고, 합격 기준이 shift(기본 4) 만큼 다르다 (대부분 A 로 배운 모델이 B 에서 틀리기 쉬움).
 * includeGroup 이면 특징에 '집단 B' (0/1) 열을 붙인다 (민감한 정보를 특징으로 써도 되나 토론용).
 */
export function generateGroupData(o: { n?: number; minority?: number; shift?: number; noise?: number; seed?: number; includeGroup?: boolean } = {}): TabularDataset {
  const rng = new Rng(o.seed ?? 11);
  const n = Math.max(10, Math.min(5000, Math.round(o.n ?? 600)));
  const minority = Math.min(0.9, Math.max(0.02, o.minority ?? 0.15));
  const shift = o.shift ?? 4;
  const noise = o.noise ?? 0.6;
  const rows: Row[] = [];
  for (let i = 0; i < n; i++) {
    const b = rng.next() < minority;
    const study = Math.round(rng.next() * 100) / 10;
    const score = Math.round(Math.min(100, Math.max(0, 50 + rng.normal() * 15)));
    // A: 공부 시간 + 점수/10 > 10, B: 같은 점수라도 공부 시간이 shift 만큼 더 필요 (다른 환경)
    const z = study + score / 10 - 10 - (b ? shift : 0) + rng.normal() * noise;
    rows.push({ x: o.includeGroup ? [study, score, b ? 1 : 0] : [study, score], y: z > 0 ? 1 : 0, group: b ? 'B' : 'A' });
  }
  return { kind: 'table', name: '집단별 합격 데이터', features: o.includeGroup ? ['공부 시간', '모의고사 점수', '집단 B'] : ['공부 시간', '모의고사 점수'], label: '결과', task: 'classification', classNames: ['불합격', '합격'], rows };
}
