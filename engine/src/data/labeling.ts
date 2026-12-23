import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { Row, TabularDataset } from '../types';

/**
 * v0.9 8단원 데이터 수집과 라벨링 (N34). 콘텐츠 gen_units.py 와 같은 정의.
 */

// ---------- H38 라벨 일치도 ----------

export interface LabelsData {
  kind: 'labels';
  name: string;
  classes: string[];
  labelers: string[];
  /** labels[라벨러] = 클래스 번호, truth = 진짜 (채점용) */
  rows: { i: number; labels: Record<string, number>; truth?: number }[];
}

export function labelsFromJSON(obj: any): LabelsData {
  if (!obj || !Array.isArray(obj.rows) || !Array.isArray(obj.labelers)) throw new EngineError('BAD_INPUT', '라벨 데이터 형식이 아니에요. (labelers, rows 가 필요해요)');
  const classes: string[] = obj.classes;
  const idx = (v: string) => {
    const k = classes.indexOf(String(v));
    if (k < 0) throw new EngineError('BAD_INPUT', `라벨 '${v}' 는 클래스 목록에 없어요.`);
    return k;
  };
  return {
    kind: 'labels',
    name: obj.title ?? obj.id ?? '라벨',
    classes,
    labelers: obj.labelers,
    rows: obj.rows.map((r: any, n: number) => ({
      i: r.i ?? n,
      labels: Object.fromEntries(obj.labelers.map((w: string) => [w, idx(r[w])])),
      ...(r.truth !== undefined ? { truth: idx(r.truth) } : {}),
    })),
  };
}

function reqLabels(d: unknown): LabelsData {
  const l = d as LabelsData;
  if (!l || l.kind !== 'labels') throw new EngineError('BAD_INPUT', '라벨 데이터가 필요해요. ("라벨 데이터 불러오기" 블록)');
  return l;
}

function column(d: LabelsData, who: string): number[] {
  if (who === 'truth') {
    if (d.rows.some((r) => r.truth === undefined)) throw new EngineError('BAD_INPUT', '진짜 라벨이 없는 데이터예요.');
    return d.rows.map((r) => r.truth!);
  }
  if (who === 'vote') return labelVote(d).labels;
  if (!d.labelers.includes(who)) throw new EngineError('BAD_CONFIG', `'${who}' 라벨러가 없어요. (${d.labelers.join(', ')}, vote, truth)`);
  return d.rows.map((r) => r.labels[who]);
}

/** eval_agreement: 두 사람(또는 vote·truth)의 일치율, 코헨 카파, 혼동표 [a][b], 각자 정확도(진짜 라벨이 있으면) */
export function labelAgreement(d: LabelsData, a: string, b: string) {
  reqLabels(d);
  const A = column(d, a);
  const B = column(d, b);
  const K = d.classes.length;
  const n = A.length;
  const po = A.filter((v, i) => v === B[i]).length / n;
  let pe = 0;
  for (let c = 0; c < K; c++) pe += (A.filter((v) => v === c).length / n) * (B.filter((v) => v === c).length / n);
  const confusion = Array.from({ length: K }, () => new Array(K).fill(0));
  A.forEach((v, i) => confusion[v][B[i]]++);
  const acc = (v: number[]) => (d.rows.every((r) => r.truth !== undefined) ? v.filter((x, i) => x === d.rows[i].truth).length / n : undefined);
  return { a, b, agreement: po, kappa: pe >= 1 ? 1 : (po - pe) / (1 - pe), confusion, classes: d.classes.slice(), accuracyA: acc(A), accuracyB: acc(B), disagreements: A.map((v, i) => (v !== B[i] ? d.rows[i].i : -1)).filter((i) => i >= 0) };
}

/** label_vote: 다수결 (모두 다르면 첫 라벨러) */
export function labelVote(d: LabelsData) {
  reqLabels(d);
  const labels = d.rows.map((r) => {
    const vs = d.labelers.map((w) => r.labels[w]);
    const cnt = new Map<number, number>();
    vs.forEach((v) => cnt.set(v, (cnt.get(v) ?? 0) + 1));
    let best = vs[0];
    let bc = 0;
    // 개수가 같으면 작은 번호 (numpy bincount.argmax 와 같게), 모두 다르면 첫 라벨러
    if (cnt.size === vs.length) return vs[0];
    for (const [v, c] of [...cnt.entries()].sort((x, y) => x[0] - y[0]))
      if (c > bc) {
        best = v;
        bc = c;
      }
    return best;
  });
  const accuracy = d.rows.every((r) => r.truth !== undefined) ? labels.filter((v, i) => v === d.rows[i].truth).length / labels.length : undefined;
  return { labels, accuracy };
}

/** label_use: 표 데이터(같은 순서의 행)의 정답을 이 사람 라벨로 (who = 라벨러 이름, 'vote', 'truth') */
export function useLabels(table: TabularDataset, d: LabelsData, who: string): TabularDataset {
  reqLabels(d);
  if (!table || table.kind !== 'table') throw new EngineError('BAD_INPUT', '라벨 쓰기: 표 데이터가 필요해요.');
  if (table.rows.length !== d.rows.length) throw new EngineError('DIM_MISMATCH', `표는 ${table.rows.length}행, 라벨은 ${d.rows.length}행이에요.`);
  const col = column(d, who);
  return { ...table, raw: undefined, name: `${table.name} (${who} 라벨)`, classNames: d.classes.slice(), rows: table.rows.map((r, i) => ({ ...r, y: col[i] })) };
}

// ---------- H41 라벨 잡음 ----------

/** data_label_noise: 행의 rate 비율 정답을 다른 클래스로 바꿈 (훈련 데이터에만 쓴다) */
export function labelNoise(d: TabularDataset, o: { rate?: number; seed?: number } = {}): TabularDataset & { flipped: number[] } {
  if (!d || d.kind !== 'table' || d.task !== 'classification') throw new EngineError('BAD_INPUT', '라벨 잡음: 분류 표 데이터가 필요해요.');
  const rate = (o.rate ?? 0.1) > 1 ? (o.rate ?? 10) / 100 : o.rate ?? 0.1;
  const K = d.classNames?.length ?? Math.max(...d.rows.map((r) => r.y)) + 1;
  const rng = new Rng(o.seed ?? 41);
  const flipped = rng.shuffle(d.rows.map((_, i) => i)).slice(0, Math.floor(rate * d.rows.length)).sort((a, b) => a - b);
  const set = new Set(flipped);
  return { ...d, raw: undefined, name: `${d.name} (잡음 ${Math.round(rate * 100)}%)`, rows: d.rows.map((r, i) => (set.has(i) ? { ...r, y: (r.y + 1 + rng.int(K - 1)) % K } : r)), flipped };
}

// ---------- H40 지저분한 데이터 ----------

/** 빈칸(null)은 NaN 으로, 클래스 목록에 없는 라벨(오타)은 뒤에 새 클래스로 붙여 둔다 (고치지 않으면 따로 한 클래스) */
export function dirtyTableFromJSON(obj: any): TabularDataset & { baseClasses: number } {
  if (!obj || !Array.isArray(obj.rows)) throw new EngineError('BAD_INPUT', '표 데이터 형식이 아니에요.');
  const base: string[] = obj.classes ?? [];
  const extra = [...new Set<string>(obj.rows.map((r: any) => String(r.y)).filter((y: string) => !base.includes(y)))].sort();
  const names = [...base, ...extra];
  return {
    kind: 'table',
    name: obj.title ?? obj.id ?? '데이터',
    features: obj.features,
    label: obj.label ?? '정답',
    task: 'classification',
    classNames: names,
    /** 앞의 이만큼이 원래 클래스, 뒤는 오타 라벨 */
    baseClasses: base.length,
    rows: obj.rows.map((r: any) => ({ x: r.x.map((v: any) => (v === null || v === undefined ? NaN : Number(v))), y: names.indexOf(String(r.y)) })),
  };
}

/** vis_issues: 중복 줄, 열별 빈칸, 목록에 없는 라벨, 열별 이상하게 작은 값 (중앙값의 1/50 미만) */
export function dataIssues(d: TabularDataset, o: { baseClasses?: number } = {}) {
  if (!d || d.kind !== 'table') throw new EngineError('BAD_INPUT', '문제 찾기: 표 데이터가 필요해요.');
  const seen = new Set<string>();
  let duplicates = 0;
  for (const r of d.rows) {
    const k = JSON.stringify([r.x.map((v) => (Number.isNaN(v) ? null : v)), r.y]);
    if (seen.has(k)) duplicates++;
    else seen.add(k);
  }
  const missing = d.features.map((name, f) => ({ feature: name, count: d.rows.filter((r) => Number.isNaN(r.x[f])).length }));
  const nb = o.baseClasses ?? (d as { baseClasses?: number }).baseClasses ?? (d.classNames ?? []).length;
  const unknownLabels = (d.classNames ?? []).slice(nb).map((name, k) => ({ label: name, count: d.rows.filter((r) => r.y === nb + k).length }));
  const small = d.features.map((name, f) => {
    const v = d.rows.map((r) => r.x[f]).filter((x) => !Number.isNaN(x)).sort((a, b) => a - b);
    const med = v[Math.floor(v.length / 2)] ?? 0;
    return { feature: name, median: med, count: v.filter((x) => med > 0 && x < med / 50).length };
  });
  return { rows: d.rows.length, duplicates, missing, unknownLabels, suspiciousSmall: small };
}

/** clean_duplicates: 값과 라벨이 모두 같은 줄은 처음 것만 */
export function cleanDuplicates(d: TabularDataset): TabularDataset {
  const seen = new Set<string>();
  const rows = d.rows.filter((r) => {
    const k = JSON.stringify([r.x.map((v) => (Number.isNaN(v) ? null : v)), r.y]);
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
  return { ...d, raw: undefined, rows };
}

/** clean_missing: zero = 0 으로, mean = 그 열 평균(이 데이터 기준), drop = 빈칸 있는 줄 지우기 */
export function cleanMissing(d: TabularDataset, mode: 'zero' | 'mean' | 'drop' = 'mean'): TabularDataset {
  if (mode === 'drop') return { ...d, raw: undefined, rows: d.rows.filter((r) => !r.x.some(Number.isNaN)) };
  const means = d.features.map((_, f) => {
    const v = d.rows.map((r) => r.x[f]).filter((x) => !Number.isNaN(x));
    return v.reduce((a, b) => a + b, 0) / Math.max(1, v.length);
  });
  if (mode !== 'zero' && mode !== 'mean') throw new EngineError('BAD_CONFIG', `빈칸 고치기 '${mode}' 는 없어요. (zero, mean, drop)`);
  return { ...d, raw: undefined, rows: d.rows.map((r) => ({ ...r, x: r.x.map((v, f) => (Number.isNaN(v) ? (mode === 'zero' ? 0 : means[f]) : v)) })) };
}

/** clean_units: feature 열에서 below 보다 작은 값에 times 를 곱함 (kg → g 는 below 5, times 1000) */
export function cleanUnits(d: TabularDataset, o: { feature: string | number; below: number; times: number }): TabularDataset {
  const f = typeof o.feature === 'number' ? o.feature : d.features.indexOf(o.feature);
  if (f < 0 || f >= d.features.length) throw new EngineError('BAD_CONFIG', `'${o.feature}' 열이 없어요.`);
  return { ...d, raw: undefined, rows: d.rows.map((r) => (!Number.isNaN(r.x[f]) && r.x[f] < o.below ? { ...r, x: r.x.map((v, j) => (j === f ? v * o.times : v)) } : r)) };
}

/** 한글 음절을 자모로 풀기 (베·배 는 1, 베·귤 은 3 차이가 되게) */
function jamo(s: string) {
  let out = '';
  for (const ch of s) {
    const c = ch.charCodeAt(0) - 0xac00;
    if (c >= 0 && c < 11172) out += String.fromCharCode(0x1100 + Math.floor(c / 588), 0x1161 + Math.floor((c % 588) / 28)) + (c % 28 ? String.fromCharCode(0x11a7 + (c % 28)) : '');
    else out += ch;
  }
  return out;
}

function editDistance(a0: string, b0: string) {
  const a = jamo(a0);
  const b = jamo(b0);
  const dp = Array.from({ length: a.length + 1 }, (_, i) => [i, ...new Array(b.length).fill(0)]);
  for (let j = 1; j <= b.length; j++) dp[0][j] = j;
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
  return dp[a.length][b.length];
}

/** clean_labels: 목록에 없는 라벨을 공백을 지우고 자모 하나 차이 안의 클래스로 고침 (못 고치면 그대로) */
export function cleanLabels(d: TabularDataset, o: { baseClasses?: number } = {}): TabularDataset & { fixes: { from: string; to: string; count: number }[] } {
  const names = d.classNames ?? [];
  const base = names.slice(0, o.baseClasses ?? (d as { baseClasses?: number }).baseClasses ?? names.length);
  const map = new Map<number, number>();
  const fixes: { from: string; to: string; count: number }[] = [];
  names.forEach((n, k) => {
    if (k < base.length) return;
    const t = n.trim();
    let best = -1;
    let bd = Infinity;
    base.forEach((b, j) => {
      const e = editDistance(t, b);
      if (e < bd) {
        bd = e;
        best = j;
      }
    });
    if (best >= 0 && bd <= 1) {
      map.set(k, best);
      fixes.push({ from: n, to: base[best], count: d.rows.filter((r) => r.y === k).length });
    }
  });
  const keep = names.map((_, k) => k < base.length || !map.has(k));
  const newIdx = names.map((_, k) => keep.slice(0, k).filter(Boolean).length);
  const rows = d.rows.map((r) => ({ ...r, y: newIdx[map.get(r.y) ?? r.y] }));
  return { ...d, raw: undefined, classNames: names.filter((_, k) => keep[k]), rows, fixes, ...('baseClasses' in d ? { baseClasses: base.length } : {}) };
}

// ---------- 공통: KNN (표준화 또는 0~1), 콘텐츠 knn_predict 와 같게 ----------

function knnPredict(Xtr: number[][], ytr: number[], X: number[][], k: number, K: number): number[] {
  return X.map((x) => {
    const d = Xtr.map((t, i) => [t.reduce((s, v, j) => s + (v - x[j]) ** 2, 0), i]).sort((a, b) => a[0] - b[0]);
    const votes = new Array(K).fill(0);
    for (let n = 0; n < Math.min(k, d.length); n++) votes[ytr[d[n][1]]]++;
    let best = 0;
    for (let c = 1; c < K; c++) if (votes[c] > votes[best]) best = c;
    return best;
  });
}

/**
 * H40 채점 (콘텐츠와 같은 방식): 시험 = 깨끗한 원본 중 30줄(시드마다), 시험과 같은 값의 줄은 훈련에서 뺌,
 * KNN k(기본 5), 0~1 정규화(훈련 최솟값·최댓값). 빈칸이 남아 있으면 0 으로 본다.
 */
export function cleaningEval(cleaned: TabularDataset, clean: TabularDataset, o: { seeds?: number; k?: number; test?: number } = {}) {
  const seeds = Math.max(1, Math.round(o.seeds ?? 20));
  const k = o.k ?? 5;
  const nte = o.test ?? 30;
  const K = Math.max(cleaned.classNames?.length ?? 0, clean.classNames?.length ?? 0, ...cleaned.rows.map((r) => r.y + 1));
  const X = cleaned.rows.map((r) => r.x.map((v) => (Number.isNaN(v) ? 0 : v)));
  const Y = cleaned.rows.map((r) => r.y);
  const key = (x: number[]) => x.map((v) => Math.round(v * 1000) / 1000).join(',');
  const accs: number[] = [];
  for (let s = 0; s < seeds; s++) {
    const idx = new Rng(s + 1).shuffle(clean.rows.map((_, i) => i));
    const te = idx.slice(clean.rows.length - nte);
    const keys = new Set(te.map((i) => key(clean.rows[i].x)));
    const tr = X.map((x, i) => i).filter((i) => !keys.has(key(X[i])));
    const lo = clean.features.map((_, f) => Math.min(...tr.map((i) => X[i][f])));
    const hi = clean.features.map((_, f) => Math.max(...tr.map((i) => X[i][f])) + 1e-9);
    const sc = (x: number[]) => x.map((v, f) => (v - lo[f]) / (hi[f] - lo[f]));
    const p = knnPredict(tr.map((i) => sc(X[i])), tr.map((i) => Y[i]), te.map((i) => sc(clean.rows[i].x)), k, K);
    accs.push(p.filter((v, j) => v === clean.rows[te[j]].y).length / nte);
  }
  return { accuracy: accs.reduce((a, b) => a + b, 0) / seeds, rows: cleaned.rows.length, accuracies: accs };
}

// ---------- H39 능동 학습 ----------

/**
 * al_pool + al_loop: 섞은 뒤 test 개는 시험, 나머지는 라벨 없는 풀. 처음 start 개 무작위로 라벨,
 * 그다음 step 개씩 budget 개까지: random = 무작위, uncertain = 이웃 k 개 투표가 반반에 가까운 점 (두 클래스).
 * 라벨 수마다 KNN(k) 시험 정확도 곡선.
 */
export function activeLearning(d: TabularDataset, o: { strategy?: 'random' | 'uncertain'; start?: number; step?: number; budget?: number; test?: number; k?: number; seed?: number } = {}) {
  if (!d || d.kind !== 'table' || d.task !== 'classification') throw new EngineError('BAD_INPUT', '능동 학습: 분류 표 데이터가 필요해요.');
  const K = d.classNames?.length ?? Math.max(...d.rows.map((r) => r.y)) + 1;
  const nte = Math.round(o.test ?? 100);
  const start = Math.max(1, Math.round(o.start ?? 6));
  const step = Math.max(1, Math.round(o.step ?? 4));
  const budget = Math.round(o.budget ?? 50);
  const k = o.k ?? 5;
  const rng = new Rng(o.seed ?? 1);
  const idx = rng.shuffle(d.rows.map((_, i) => i));
  const pool = idx.slice(0, d.rows.length - nte);
  const te = idx.slice(d.rows.length - nte);
  if (budget > pool.length) throw new EngineError('BAD_CONFIG', `라벨 예산은 풀 크기 ${pool.length} 이하여야 해요.`);
  const X = d.rows.map((r) => r.x);
  const Y = d.rows.map((r) => r.y);
  const lab = pool.slice(0, start);
  let rest = pool.slice(start);
  const curve: { labels: number; accuracy: number }[] = [];
  const queries: number[][] = [];
  const acc = () => {
    const kk = Math.min(k, lab.length);
    const p = knnPredict(lab.map((i) => X[i]), lab.map((i) => Y[i]), te.map((i) => X[i]), kk, K);
    return p.filter((v, j) => v === Y[te[j]]).length / te.length;
  };
  curve.push({ labels: lab.length, accuracy: acc() });
  while (lab.length < budget) {
    const n = Math.min(step, budget - lab.length);
    let pick: number[];
    if (o.strategy === 'uncertain') {
      const kk = Math.min(k, lab.length);
      const unc = rest.map((p) => {
        const near = lab.map((l) => [X[l].reduce((s, v, j) => s + (v - X[p][j]) ** 2, 0), l]).sort((a, b) => a[0] - b[0]).slice(0, kk);
        const p1 = near.filter(([, l]) => Y[l] === 1).length / kk;
        return -Math.abs(p1 - 0.5) + rng.next() * 1e-6;
      });
      pick = unc.map((u, j) => [u, j]).sort((a, b) => b[0] - a[0]).slice(0, n).map(([, j]) => rest[j]);
    } else pick = rng.shuffle(rest.slice()).slice(0, n);
    lab.push(...pick);
    const ps = new Set(pick);
    rest = rest.filter((p) => !ps.has(p));
    queries.push(pick);
    curve.push({ labels: lab.length, accuracy: acc() });
  }
  return { strategy: o.strategy ?? 'random', accuracy: curve[curve.length - 1].accuracy, labels: lab.length, curve, queries, labeled: lab.slice(), test: te };
}

export type { Row };
