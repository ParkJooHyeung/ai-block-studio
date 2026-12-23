import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { classNamesOf, numClasses, requireTable } from '../core/util';
import type { LayerSpec, Row, TabularDataset } from '../types';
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
  history: { epoch: number; loss: number; trainAccuracy: number; accuracy: number }[];
  ms: number;
}

const DEFAULT_LAYERS: LayerSpec[] = [{ units: 16, activation: 'relu' }];

function makeNet(d: TabularDataset, layers: LayerSpec[] | undefined, seed: number) {
  const hidden = layers ?? DEFAULT_LAYERS;
  validateLayers(hidden);
  return new Network([d.features.length, ...hidden.map((l) => l.units), numClasses(d)], hidden.map((l) => l.activation), 'softmax', seed);
}

function classification(d: TabularDataset, who: string) {
  const t = requireTable(d, who);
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

/** N33 차분 프라이버시 학습 (DP-SGD): 행마다 기울기를 clip 길이로 자르고, 합에 노이즈를 더해 평균 */
export async function trainPrivate(train: TabularDataset, test: TabularDataset, opts: PrivateOptions = {}): Promise<PrivateResult> {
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
  const X = tr.rows.map((r) => r.x);
  const Y = tr.rows.map((r) => r.y);
  const history: PrivateResult['history'] = [];
  let steps = 0;
  for (let e = 0; e < epochs; e++) {
    const idx = rng.shuffle(X.map((_, i) => i));
    for (let s = 0; s < idx.length; s += bs) {
      const batch = idx.slice(s, s + bs);
      let sumW: Float64Array[] | undefined;
      let sumB: Float64Array[] | undefined;
      for (const n of batch) {
        const { gW, gB } = net.gradients([n], X, Y);
        // 한 사람의 기울기 길이를 clip 이하로
        let sq = 0;
        for (const g of [...gW, ...gB]) for (let i = 0; i < g.length; i++) sq += g[i] * g[i];
        const f = clip > 0 ? Math.min(1, clip / (Math.sqrt(sq) + 1e-12)) : 1;
        if (!sumW) {
          sumW = gW.map((g) => g.map((v) => v * f));
          sumB = gB.map((g) => g.map((v) => v * f));
        } else {
          gW.forEach((g, l) => g.forEach((v, i) => (sumW![l][i] += v * f)));
          gB.forEach((g, l) => g.forEach((v, i) => (sumB![l][i] += v * f)));
        }
      }
      const sd = noise * (clip > 0 ? clip : 1);
      const m = batch.length;
      for (const g of [...sumW!, ...sumB!]) for (let i = 0; i < g.length; i++) g[i] = (g[i] + (sd > 0 ? rng.normal() * sd : 0)) / m;
      net.applyGradients(sumW!, sumB!, o);
      steps++;
    }
    const a = lossAcc(net, tr);
    const b = lossAcc(net, te);
    history.push({ epoch: e + 1, loss: a.loss, trainAccuracy: a.accuracy, accuracy: b.accuracy });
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
export async function privacySweep(train: TabularDataset, test: TabularDataset, noises: number[] = [0, 0.5, 1, 2, 4], opts: Omit<PrivateOptions, 'noise'> = {}) {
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
  /** 행에 group 이 없을 때 나눌 반 수 (기본 4) */
  clients?: number;
}

export interface FederatedResult {
  clients: { name: string; count: number }[];
  /** 라운드마다: 반별 모델(평균 직전)과 평균 모델의 테스트 정확도 */
  history: { round: number; clients: { name: string; accuracy: number }[]; average: number }[];
  /** 마지막 평균 모델 */
  accuracy: number;
  /** 비교: 반마다 자기 데이터로만 같은 에폭 학습 (평균 안 함) */
  localOnly: { name: string; count: number; accuracy: number }[];
  /** 비교: 모든 데이터를 한곳에 모아 학습 (개인정보가 한곳에 모임) */
  central: number;
  ms: number;
}

/** 반 이름별로 행 나누기. group 이 없으면 순서대로 clients 개로 */
export function splitClients(d: TabularDataset, clients = 4): { name: string; data: TabularDataset }[] {
  const t = requireTable(d, '반별 나누기');
  const map = new Map<string, Row[]>();
  if (t.rows.some((r) => r.group !== undefined)) {
    for (const r of t.rows) {
      const k = r.group ?? '(없음)';
      if (!map.has(k)) map.set(k, []);
      map.get(k)!.push(r);
    }
  } else {
    const k = Math.max(1, Math.min(20, Math.round(clients)));
    t.rows.forEach((r, i) => {
      const name = `${(i % k) + 1}반`;
      if (!map.has(name)) map.set(name, []);
      map.get(name)!.push(r);
    });
  }
  return [...map.entries()].sort((a, b) => a[0].localeCompare(b[0], 'ko', { numeric: true })).map(([name, rows]) => ({ name, data: { ...t, raw: undefined, name: `${t.name} (${name})`, rows } }));
}

/** N33 연합학습 (FedAvg): 데이터는 반에 두고, 반별로 학습한 가중치만 모아 행 수로 가중 평균 */
export async function federatedTrain(train: TabularDataset, test: TabularDataset, opts: FederatedOptions = {}): Promise<FederatedResult> {
  const t0 = performance.now();
  const tr = classification(train, '연합학습');
  const te = classification(test, '연합학습 평가');
  const rounds = Math.max(1, Math.min(200, Math.round(opts.rounds ?? 10)));
  const local = Math.max(1, Math.min(50, Math.round(opts.localEpochs ?? 1)));
  const seed = opts.seed ?? 42;
  const o: TrainOptions = { learningRate: opts.learningRate ?? 0.02, batchSize: opts.batchSize ?? 16, optimizer: 'adam', l2: 0 };
  const parts = splitClients(tr, opts.clients);
  // 모든 반의 출력 수를 같게: 전체 데이터의 클래스 수
  const full = { ...tr, classNames: classNamesOf(tr) };
  const global = makeNet(full, opts.layers, seed);
  const nets = parts.map((_, i) => makeNet(full, opts.layers, seed + 10 + i));
  const total = parts.reduce((s, p) => s + p.data.rows.length, 0);
  const history: FederatedResult['history'] = [];
  for (let r = 0; r < rounds; r++) {
    const g = global.getParams();
    const accs: { name: string; accuracy: number }[] = [];
    const sumW = g.W.map((w) => new Float64Array(w.length));
    const sumB = g.B.map((b) => new Float64Array(b.length));
    parts.forEach((p, i) => {
      const net = nets[i];
      net.setParams(g);
      const X = p.data.rows.map((row) => row.x);
      const Y = p.data.rows.map((row) => row.y);
      for (let e = 0; e < local; e++) net.trainEpoch(X, Y, o);
      accs.push({ name: p.name, accuracy: lossAcc(net, te).accuracy });
      const w = p.data.rows.length / total;
      const q = net.getParams();
      q.W.forEach((a, l) => a.forEach((v, j) => (sumW[l][j] += v * w)));
      q.B.forEach((a, l) => a.forEach((v, j) => (sumB[l][j] += v * w)));
    });
    global.setParams({ W: sumW, B: sumB });
    history.push({ round: r + 1, clients: accs, average: lossAcc(global, te).accuracy });
  }
  const localOnly = parts.map((p, i) => {
    const net = makeNet(full, opts.layers, seed + 100 + i);
    const X = p.data.rows.map((row) => row.x);
    const Y = p.data.rows.map((row) => row.y);
    for (let e = 0; e < rounds * local; e++) net.trainEpoch(X, Y, o);
    return { name: p.name, count: p.data.rows.length, accuracy: lossAcc(net, te).accuracy };
  });
  const c = makeNet(full, opts.layers, seed);
  const X = tr.rows.map((row) => row.x);
  const Y = tr.rows.map((row) => row.y);
  for (let e = 0; e < rounds * local; e++) c.trainEpoch(X, Y, o);
  return {
    clients: parts.map((p) => ({ name: p.name, count: p.data.rows.length })),
    history,
    accuracy: history[history.length - 1].average,
    localOnly,
    central: lossAcc(c, te).accuracy,
    ms: performance.now() - t0,
  };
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
