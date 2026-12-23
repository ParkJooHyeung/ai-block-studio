import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';

/**
 * v0.9 6단원 시계열 (N30 도구, N31 이상 점수). 콘텐츠 gen_units.py 와 같은 정의.
 * 예측은 모두 "하루(한 칸) 뒤": 시험 구간의 각 시점에서 그 전까지의 실제 값을 보고 다음 값을 맞힌다.
 */
export interface TimeSeries {
  kind: 'timeseries';
  name: string;
  start?: string;
  freq?: 'day' | 'hour' | string;
  /** t = 날짜 문자열 또는 번호, dow = 요일(월 0 … 일 6), vacation = 방학, anomaly = 정답 이상 표시(채점용) */
  rows: { t: string | number; y: number; dow?: number; vacation?: boolean; anomaly?: boolean }[];
  /** tsSplit 의 시험 쪽: 앞 구간(훈련) 값. 예측이 이 값을 이어서 본다 */
  history?: number[];
  historyRows?: TimeSeries['rows'];
}

export function timeseriesFromJSON(obj: any, fallbackName = '시계열'): TimeSeries {
  if (!obj || !Array.isArray(obj.rows)) throw new EngineError('BAD_INPUT', '시계열 데이터 형식이 아니에요. (rows 가 필요해요)');
  return {
    kind: 'timeseries',
    name: obj.title ?? obj.name ?? obj.id ?? fallbackName,
    start: obj.start,
    freq: obj.freq,
    rows: obj.rows.map((r: any, i: number) => ({
      t: r.t ?? i,
      y: Number(r.y),
      ...(r.dow !== undefined ? { dow: Number(r.dow) } : {}),
      ...(r.vacation !== undefined ? { vacation: !!r.vacation } : {}),
      ...(r.anomaly !== undefined ? { anomaly: !!r.anomaly } : {}),
    })),
  };
}

export function requireSeries(d: unknown, who: string): TimeSeries {
  const s = d as TimeSeries;
  if (!s || s.kind !== 'timeseries') throw new EngineError('BAD_INPUT', `${who}: 시계열 데이터가 필요해요. ("시계열 불러오기" 블록)`);
  if (!s.rows?.length) throw new EngineError('NO_DATA', `${who}: 데이터가 비어 있어요.`);
  return s;
}

/** ts_split: 앞 ratio 는 훈련, 뒤는 시험 (섞지 않는다). ratio 는 0~1 또는 % */
export function tsSplit(s: TimeSeries, ratio = 0.8): { train: TimeSeries; test: TimeSeries; cut: number } {
  requireSeries(s, '시간 순서로 나누기');
  const r = ratio > 1 ? ratio / 100 : ratio;
  if (!(r > 0 && r < 1)) throw new EngineError('BAD_CONFIG', '훈련 비율은 1~99% 사이여야 해요.');
  const cut = Math.floor(r * s.rows.length);
  const train = { ...s, name: `${s.name} (훈련)`, rows: s.rows.slice(0, cut), history: undefined, historyRows: undefined };
  const test = { ...s, name: `${s.name} (시험)`, rows: s.rows.slice(cut), history: s.rows.slice(0, cut).map((r) => r.y), historyRows: s.rows.slice(0, cut) };
  return { train, test, cut };
}

/** 시험 쪽이면 훈련 + 시험 이어 붙인 값과 시험 시작 위치 */
function joined(test: TimeSeries) {
  const rows = [...(test.historyRows ?? []), ...test.rows];
  return { rows, y: rows.map((r) => r.y), start: test.historyRows?.length ?? 0 };
}

export interface ForecastResult {
  /** 시험 시점마다 예측과 실제 */
  t: (string | number)[];
  predicted: number[];
  actual: number[];
  mae: number;
  rmse: number;
  /** 훈련 구간 잔차 (ts_interval 용, 모델만) */
  trainResiduals?: number[];
  weights?: { name: string; value: number }[];
  /** ts_interval 을 거치면 */
  interval?: { level: number; width: number; lower: number[]; upper: number[]; coverage: number };
  horizon?: number;
  maeByHorizon?: number[];
}

function score(t: (string | number)[], predicted: number[], actual: number[]): ForecastResult {
  let a = 0;
  let s = 0;
  for (let i = 0; i < actual.length; i++) {
    a += Math.abs(predicted[i] - actual[i]);
    s += (predicted[i] - actual[i]) ** 2;
  }
  const n = actual.length || 1;
  return { t, predicted, actual, mae: a / n, rmse: Math.sqrt(s / n) };
}

/** ts_baseline: mean = 훈련 평균, last = 바로 전 값, ma = 지난 k 개 평균, seasonal = k 개 전 값 (지난주 같은 요일 = 7) */
export function tsBaseline(test: TimeSeries, o: { kind?: 'mean' | 'last' | 'ma' | 'seasonal'; k?: number } = {}): ForecastResult {
  requireSeries(test, '기준선');
  const { rows, y, start } = joined(test);
  if (!start) throw new EngineError('BAD_INPUT', '기준선: 시간 순서로 나눈 시험 데이터를 넣어 주세요.');
  const kind = o.kind ?? 'seasonal';
  const k = Math.max(1, Math.round(o.k ?? (kind === 'seasonal' ? 7 : 7)));
  const trainMean = y.slice(0, start).reduce((a, b) => a + b, 0) / start;
  const pred: number[] = [];
  for (let t = start; t < y.length; t++) {
    if (kind === 'mean') pred.push(trainMean);
    else if (kind === 'last') pred.push(y[t - 1]);
    else if (kind === 'ma') {
      const w = y.slice(Math.max(0, t - k), t);
      pred.push(w.reduce((a, b) => a + b, 0) / w.length);
    } else if (kind === 'seasonal') pred.push(y[Math.max(0, t - k)]);
    else throw new EngineError('BAD_CONFIG', `'${kind}' 기준선은 없어요. (mean, last, ma, seasonal)`);
  }
  return score(rows.slice(start).map((r) => r.t), pred, y.slice(start));
}

const DOW = ['월', '화', '수', '목', '금', '토', '일'];

/** ts_window: 지난 size 개 값 → 다음 값 표 (vis·표 모델용). 열 이름 '1칸 전' … */
export function tsWindow(s: TimeSeries, o: { size?: number; horizon?: number } = {}) {
  requireSeries(s, '창 만들기');
  const size = Math.max(1, Math.round(o.size ?? 7));
  const h = Math.max(1, Math.round(o.horizon ?? 1));
  const { rows, y, start } = s.historyRows ? joined(s) : { rows: s.rows, y: s.rows.map((r) => r.y), start: 0 };
  const out: { x: number[]; y: number; t: string | number }[] = [];
  for (let t = Math.max(size, start); t + h - 1 < y.length; t++) out.push({ x: y.slice(t - size, t).reverse(), y: y[t + h - 1], t: rows[t + h - 1].t });
  return { kind: 'table' as const, name: `${s.name} 창 ${size}`, features: Array.from({ length: size }, (_, i) => `${i + 1}칸 전`), label: '다음 값', task: 'regression' as const, rows: out.map((r) => ({ x: r.x, y: r.y })), t: out.map((r) => r.t) };
}

function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / d;
      if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((r, i) => r[n] / (M[i][i] || 1e-12));
}

/**
 * model_ar: 지난 lags 개 값(+ calendar 면 그날 요일 원핫·방학)으로 능형 선형 회귀 (λ 1e-3, 절편 포함).
 * train 에서 배우고 test 의 시점마다 하루 뒤를 예측한다.
 */
export function tsAutoregress(train: TimeSeries, test: TimeSeries, o: { lags?: number; calendar?: boolean; ridge?: number } = {}): ForecastResult {
  requireSeries(train, '자기회귀');
  requireSeries(test, '자기회귀 시험');
  const lags = Math.max(1, Math.min(60, Math.round(o.lags ?? 7)));
  const cal = !!o.calendar;
  const { rows, y, start } = joined(test);
  if (start !== train.rows.length) throw new EngineError('BAD_INPUT', '자기회귀: 같은 데이터를 시간 순서로 나눈 훈련·시험을 넣어 주세요.');
  if (cal && rows.some((r) => r.dow === undefined)) throw new EngineError('BAD_CONFIG', '이 데이터에는 요일 정보가 없어요. 달력 칸을 끄세요.');
  const feat = (t: number) => {
    const f = [...y.slice(t - lags, t).reverse(), 1];
    if (cal) {
      for (let d = 0; d < 7; d++) f.push(rows[t].dow === d ? 1 : 0);
      f.push(rows[t].vacation ? 1 : 0);
    }
    return f;
  };
  const X: number[][] = [];
  const Y: number[] = [];
  for (let t = lags; t < start; t++) {
    X.push(feat(t));
    Y.push(y[t]);
  }
  if (X.length < 2) throw new EngineError('NO_DATA', '자기회귀: 훈련 구간이 너무 짧아요.');
  const p = X[0].length;
  const ridge = o.ridge ?? 1e-3;
  const A = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => (i === j ? ridge : 0)));
  const b = new Array(p).fill(0);
  for (let n = 0; n < X.length; n++)
    for (let i = 0; i < p; i++) {
      b[i] += X[n][i] * Y[n];
      for (let j = 0; j < p; j++) A[i][j] += X[n][i] * X[n][j];
    }
  const w = solve(A, b);
  const dot = (f: number[]) => f.reduce((s, v, i) => s + v * w[i], 0);
  const pred: number[] = [];
  for (let t = start; t < y.length; t++) pred.push(dot(feat(t)));
  const res = score(rows.slice(start).map((r) => r.t), pred, y.slice(start));
  res.trainResiduals = X.map((f, n) => Y[n] - dot(f));
  const names = [...Array.from({ length: lags }, (_, i) => `${i + 1}칸 전`), '절편', ...(cal ? [...DOW.map((d) => `${d}요일`), '방학'] : [])];
  res.weights = names.map((name, i) => ({ name, value: w[i] }));
  return res;
}

/** ts_interval: 훈련 잔차 |e| 의 level 분위수만큼 ± 구간, 시험에서 실제 값이 구간 안에 든 비율 */
export function tsInterval(r: ForecastResult, o: { level?: number } = {}): ForecastResult {
  if (!r?.trainResiduals?.length) throw new EngineError('BAD_INPUT', '예측 구간: 자기회귀 모델 결과가 필요해요.');
  const level = (o.level ?? 80) > 1 ? (o.level ?? 80) / 100 : o.level ?? 0.8;
  const width = quantile(r.trainResiduals.map(Math.abs), level);
  const lower = r.predicted.map((p) => p - width);
  const upper = r.predicted.map((p) => p + width);
  const coverage = r.actual.filter((a, i) => Math.abs(a - r.predicted[i]) <= width).length / (r.actual.length || 1);
  return { ...r, interval: { level, width, lower, upper, coverage } };
}

/** numpy.quantile(linear) 와 같게 */
export function quantile(v: number[], q: number): number {
  const s = v.slice().sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.min(s.length - 1, lo + 1);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

// ---------- 이상 탐지 ----------

export interface AnomalyResult {
  /** 시점마다 이상 점수와 표시 */
  scores: number[];
  flags: boolean[];
  flagged: number;
  /** 데이터에 anomaly 정답이 있으면 */
  precision?: number;
  recall?: number;
  tp?: number;
  /** 정답 이상 구간마다 하나라도 찾았나 (튄 값은 길이 1 구간) */
  segments?: { start: number; end: number; length: number; found: number; kind: string }[];
  threshold: number;
}

function std(v: number[]) {
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length);
}

/**
 * anomaly_zscore: rolling = (지금 − 지난 창 평균) ÷ 지난 창 표준편차,
 * sameHour = 지난 며칠 같은 시각 평균과 비교, 표준편차는 "지난 창에서 하루 전 값과의 차이" 로 (콘텐츠 정의).
 */
export function anomalyZScore(s: TimeSeries, o: { window?: number; th?: number; mode?: 'rolling' | 'sameHour' | 'stuck'; period?: number } = {}): AnomalyResult {
  requireSeries(s, 'z-점수 이상 탐지');
  const y = s.rows.map((r) => r.y);
  if (o.mode === 'stuck') {
    // 멈춘 센서: 같은 값이 th 번(기본 3) 이상 이어진 구간 전체. 점수 = 그 값이 이어진 길이
    const th = Math.max(2, Math.round(o.th ?? 3));
    const scores = new Array(y.length).fill(1);
    for (let i = 0; i < y.length; ) {
      let j = i;
      while (j + 1 < y.length && y[j + 1] === y[i]) j++;
      for (let k = i; k <= j; k++) scores[k] = j - i + 1;
      i = j + 1;
    }
    return withTruth(s, scores, scores.map((v) => v >= th), th);
  }
  const W = Math.max(2, Math.round(o.window ?? 24));
  const th = o.th ?? 3;
  const P = Math.max(1, Math.round(o.period ?? 24));
  const scores = new Array(y.length).fill(0);
  for (let t = W; t < y.length; t++) {
    let z: number;
    if (o.mode === 'sameHour') {
      const ref: number[] = [];
      for (let k = 1; k <= Math.floor(W / P); k++) ref.push(y[t - P * k]);
      if (!ref.length) throw new EngineError('BAD_CONFIG', `같은 시각 비교는 창이 ${P} 이상이어야 해요.`);
      const mu = ref.reduce((a, b) => a + b, 0) / ref.length;
      const diffs: number[] = [];
      for (let u = t - W; u < t; u++) diffs.push(y[u] - y[Math.max(0, u - P)]);
      z = (y[t] - mu) / (std(diffs) + 1e-6);
    } else {
      const w = y.slice(t - W, t);
      z = (y[t] - w.reduce((a, b) => a + b, 0) / W) / (std(w) + 1e-6);
    }
    scores[t] = Math.abs(z);
  }
  return withTruth(s, scores, scores.map((v) => v > th), th);
}

function withTruth(s: TimeSeries, scores: number[], flags: boolean[], threshold: number): AnomalyResult {
  const res: AnomalyResult = { scores, flags, flagged: flags.filter(Boolean).length, threshold };
  if (s.rows.some((r) => r.anomaly !== undefined)) {
    const lab = s.rows.map((r) => !!r.anomaly);
    const tp = flags.filter((f, i) => f && lab[i]).length;
    res.tp = tp;
    res.precision = tp / Math.max(1, res.flagged);
    res.recall = tp / Math.max(1, lab.filter(Boolean).length);
    const segs: NonNullable<AnomalyResult['segments']> = [];
    for (let i = 0; i < lab.length; i++) {
      if (!lab[i]) continue;
      let j = i;
      while (j + 1 < lab.length && lab[j + 1]) j++;
      const vals = s.rows.slice(i, j + 1).map((r) => r.y);
      const kind = j === i ? '튐' : new Set(vals).size === 1 ? '멈춤' : '구간';
      segs.push({ start: i, end: j, length: j - i + 1, found: flags.slice(i, j + 1).filter(Boolean).length, kind });
      i = j;
    }
    res.segments = segs;
  }
  return res;
}

/** eval_anomaly: 다른 표시(예: 사람이 고친 것)로 다시 채점 */
export function anomalyEval(s: TimeSeries, flags: boolean[]): AnomalyResult {
  requireSeries(s, '이상 탐지 평가');
  return withTruth(s, flags.map((f) => (f ? 1 : 0)), flags, 0.5);
}

/**
 * anomaly_autoencoder: 길이 window 조각을 작은 오토인코더(window → hidden → window, 순수 JS)로 다시 그려 보게 학습하고,
 * 시점 점수 = 그 시점을 지나는 조각들의 그 자리 복원 오차 평균. 점수 상위 top% 를 이상으로.
 */
export function anomalyAutoencoder(s: TimeSeries, o: { window?: number; top?: number; epochs?: number; hidden?: number; learningRate?: number; seed?: number } = {}): AnomalyResult & { loss: number[] } {
  requireSeries(s, '오토인코더 이상 탐지');
  const y = s.rows.map((r) => r.y);
  const W = Math.max(2, Math.min(200, Math.round(o.window ?? 24)));
  const top = (o.top ?? 5) > 1 ? (o.top ?? 5) / 100 : o.top ?? 0.05;
  const Hd = Math.max(1, Math.round(o.hidden ?? 6));
  const epochs = Math.max(1, Math.min(500, Math.round(o.epochs ?? 20)));
  const lr = o.learningRate ?? 0.01;
  const mu = y.reduce((a, b) => a + b, 0) / y.length;
  const sd = std(y) || 1;
  const z = y.map((v) => (v - mu) / sd);
  const wins: number[][] = [];
  for (let t = 0; t + W <= z.length; t++) {
    // 조각마다 평균을 빼서 모양만 본다 (멈춘 센서 = 평평한 모양)
    const w = z.slice(t, t + W);
    wins.push(w);
  }
  const rng = new Rng(o.seed ?? 3);
  const sc = (n: number) => Math.sqrt(2 / n);
  const W1 = Array.from({ length: Hd }, () => Array.from({ length: W }, () => rng.normal() * sc(W)));
  const b1 = new Array(Hd).fill(0);
  const W2 = Array.from({ length: W }, () => Array.from({ length: Hd }, () => rng.normal() * sc(Hd)));
  const b2 = new Array(W).fill(0);
  const fwd = (x: number[]) => {
    const h = W1.map((row, i) => Math.tanh(row.reduce((s2, v, j) => s2 + v * x[j], b1[i])));
    const out = W2.map((row, i) => row.reduce((s2, v, j) => s2 + v * h[j], b2[i]));
    return { h, out };
  };
  // Adam
  const params = [W1, W2];
  const mom = params.map((P) => P.map((r) => r.map(() => 0)));
  const vel = params.map((P) => P.map((r) => r.map(() => 0)));
  const mb = [b1.map(() => 0), b2.map(() => 0)];
  const vb = [b1.map(() => 0), b2.map(() => 0)];
  let step = 0;
  const loss: number[] = [];
  const bs = 32;
  for (let e = 0; e < epochs; e++) {
    const order = rng.shuffle(wins.map((_, i) => i));
    let L = 0;
    for (let s0 = 0; s0 < order.length; s0 += bs) {
      const batch = order.slice(s0, s0 + bs);
      const gW1 = W1.map((r) => r.map(() => 0));
      const gW2 = W2.map((r) => r.map(() => 0));
      const gb1 = b1.map(() => 0);
      const gb2 = b2.map(() => 0);
      for (const n of batch) {
        const x = wins[n];
        const { h, out } = fwd(x);
        const d = out.map((v, i) => (2 * (v - x[i])) / W);
        L += out.reduce((a, v, i) => a + (v - x[i]) ** 2, 0) / W;
        const dh = h.map((_, j) => d.reduce((a, di, i) => a + di * W2[i][j], 0) * (1 - h[j] * h[j]));
        for (let i = 0; i < W; i++) {
          gb2[i] += d[i];
          for (let j = 0; j < Hd; j++) gW2[i][j] += d[i] * h[j];
        }
        for (let j = 0; j < Hd; j++) {
          gb1[j] += dh[j];
          for (let i = 0; i < W; i++) gW1[j][i] += dh[j] * x[i];
        }
      }
      step++;
      const c1 = 1 - 0.9 ** step;
      const c2 = 1 - 0.999 ** step;
      const upd = (P: number[][], G: number[][], M: number[][], V: number[][]) =>
        P.forEach((row, i) =>
          row.forEach((_, j) => {
            const g = G[i][j] / batch.length;
            M[i][j] = 0.9 * M[i][j] + 0.1 * g;
            V[i][j] = 0.999 * V[i][j] + 0.001 * g * g;
            row[j] -= (lr * (M[i][j] / c1)) / (Math.sqrt(V[i][j] / c2) + 1e-8);
          }),
        );
      upd(W1, gW1, mom[0], vel[0]);
      upd(W2, gW2, mom[1], vel[1]);
      const updB = (P: number[], G: number[], M: number[], V: number[]) =>
        P.forEach((_, i) => {
          const g = G[i] / batch.length;
          M[i] = 0.9 * M[i] + 0.1 * g;
          V[i] = 0.999 * V[i] + 0.001 * g * g;
          P[i] -= (lr * (M[i] / c1)) / (Math.sqrt(V[i] / c2) + 1e-8);
        });
      updB(b1, gb1, mb[0], vb[0]);
      updB(b2, gb2, mb[1], vb[1]);
    }
    loss.push(L / wins.length);
  }
  const sum = new Array(y.length).fill(0);
  const cnt = new Array(y.length).fill(0);
  wins.forEach((x, t) => {
    const { out } = fwd(x);
    for (let i = 0; i < W; i++) {
      sum[t + i] += (out[i] - x[i]) ** 2;
      cnt[t + i]++;
    }
  });
  const scores = sum.map((v, i) => (cnt[i] ? v / cnt[i] : 0));
  const k = Math.max(1, Math.round(top * y.length));
  const th = scores.slice().sort((a, b) => b - a)[k - 1];
  return { ...withTruth(s, scores, scores.map((v) => v >= th), th), loss };
}

/** 여러 이상 탐지 결과 합치기 (하나라도 이상이면 이상). 예: 같은 시각 비교 + 멈춤 찾기 */
export function anomalyCombine(s: TimeSeries, results: { flags: boolean[] }[]): AnomalyResult {
  requireSeries(s, '이상 탐지 합치기');
  if (!results.length) throw new EngineError('BAD_INPUT', '합칠 이상 탐지 결과가 없어요.');
  const flags = s.rows.map((_, i) => results.some((r) => r.flags[i]));
  return withTruth(s, flags.map((f) => (f ? 1 : 0)), flags, 0.5);
}
