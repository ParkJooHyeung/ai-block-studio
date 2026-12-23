import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';

/**
 * v0.9 7단원 추천 시스템 (N32). 콘텐츠 gen_units.py 와 같은 정의, 순수 JS.
 * 추천 모델 = 학생 × 책 예상 별점 표 pred[u][i] (90 × 42 정도라 작다) — 워커를 오가도 된다.
 */
export interface RatingsData {
  kind: 'ratings';
  name: string;
  genres: string[];
  items: { id: number; title: string; genre: string }[];
  users: number;
  /** test = 콘텐츠 파일이 정한 시험 칸 (있으면 ratingsSplit 기본이 이 표시를 씀) */
  ratings: { u: number; i: number; r: number; test?: boolean }[];
}

export function ratingsFromJSON(obj: any): RatingsData {
  if (!obj || !Array.isArray(obj.ratings) || !Array.isArray(obj.items)) throw new EngineError('BAD_INPUT', '별점 데이터 형식이 아니에요. (items, ratings 가 필요해요)');
  const ratings = obj.ratings.map((r: any) => ({ u: Number(r.u), i: Number(r.i), r: Number(r.r), ...(r.test ? { test: true } : {}) }));
  return {
    kind: 'ratings',
    name: obj.title ?? obj.id ?? '별점',
    genres: obj.genres ?? [...new Set(obj.items.map((b: any) => b.genre))],
    items: obj.items.map((b: any) => ({ id: Number(b.id), title: String(b.title), genre: String(b.genre) })),
    users: obj.users ?? Math.max(...ratings.map((r: { u: number }) => r.u)) + 1,
    ratings,
  };
}

function req(d: unknown, who: string): RatingsData {
  const r = d as RatingsData;
  if (!r || r.kind !== 'ratings') throw new EngineError('BAD_INPUT', `${who}: 별점 데이터가 필요해요. ("별점 데이터 불러오기" 블록)`);
  return r;
}

/** u × i 표 (없는 칸 NaN) */
function matrix(d: RatingsData): number[][] {
  const M = Array.from({ length: d.users }, () => new Array(d.items.length).fill(NaN));
  for (const { u, i, r } of d.ratings) M[u][i] = r;
  return M;
}

const clip = (v: number) => Math.min(5, Math.max(1, v));

/**
 * ratings_split: 별점 칸을 섞어 ratio 만큼 훈련, 나머지 시험.
 * 데이터에 test 표시가 있고 seed 를 주지 않으면 그 표시대로 (콘텐츠 기준값과 같은 시험 칸).
 */
export function ratingsSplit(d: RatingsData, ratio = 0.8, seed?: number): { train: RatingsData; test: RatingsData } {
  req(d, '별점 나누기');
  const r = ratio > 1 ? ratio / 100 : ratio;
  if (seed === undefined && d.ratings.some((x) => x.test) && Math.abs(r - 0.8) < 1e-9)
    return { train: { ...d, name: `${d.name} (훈련)`, ratings: d.ratings.filter((x) => !x.test) }, test: { ...d, name: `${d.name} (시험)`, ratings: d.ratings.filter((x) => x.test) } };
  seed ??= 70;
  const perm = new Rng(seed).shuffle(d.ratings.slice());
  const nte = Math.round(d.ratings.length * (1 - r));
  return { train: { ...d, name: `${d.name} (훈련)`, ratings: perm.slice(nte) }, test: { ...d, name: `${d.name} (시험)`, ratings: perm.slice(0, nte) } };
}

/** data_new_items: 장르마다 1권씩 n 권(첫 권)의 별점을 훈련에서 모두 지우고, 그 책의 모든 별점을 시험으로 (차가운 시작) */
export function ratingsNewItems(train: RatingsData, test: RatingsData, o: { n?: number } = {}): { train: RatingsData; test: RatingsData; newItems: number[] } {
  req(train, '새 책');
  const n = Math.max(1, Math.min(train.items.length, Math.round(o.n ?? train.genres.length)));
  const newItems: number[] = [];
  for (let k = 0; newItems.length < n && k < train.items.length; k++)
    for (const g of train.genres) {
      const it = train.items.filter((b) => b.genre === g)[k];
      if (it && newItems.length < n) newItems.push(it.id);
    }
  const isNew = new Set(newItems);
  return {
    train: { ...train, name: `${train.name} (새 책 ${n}권 지움)`, ratings: train.ratings.filter((r) => !isNew.has(r.i)) },
    test: { ...test, name: `새 책 ${n}권`, ratings: [...train.ratings, ...test.ratings].filter((r) => isNew.has(r.i)) },
    newItems,
  };
}

export interface RecModel {
  kind: 'rec';
  method: 'popular' | 'user_cf' | 'content' | 'mf' | 'mean' | 'user_mean';
  /** pred[u][i] 예상 별점 (1~5) */
  pred: number[][];
  /** mf: 책 임베딩(차원 dim)과 2D 지도, 에폭별 훈련 RMSE */
  itemEmbedding?: number[][];
  itemMap?: { id: number; title: string; genre: string; x: number; y: number }[];
  /** 책마다 가장 가까운 책이 같은 장르인 비율 (임베딩이 장르끼리 모였나) */
  genrePurity?: number;
  history?: { epoch: number; trainRmse: number }[];
}

function means(d: RatingsData, M: number[][]) {
  let s = 0;
  let n = 0;
  for (const r of d.ratings) {
    s += r.r;
    n++;
  }
  const gm = s / Math.max(1, n);
  const imean = d.items.map((_, i) => {
    const v = M.map((row) => row[i]).filter((x) => !Number.isNaN(x));
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : gm;
  });
  const umean = M.map((row) => {
    const v = row.filter((x) => !Number.isNaN(x));
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : gm;
  });
  return { gm, imean, umean };
}

/** rec_popular: 책 평균 별점 (모두에게 같은 추천). kind 'mean' = 전체 평균, 'user_mean' = 학생 평균 */
export function recPopular(train: RatingsData, o: { kind?: 'popular' | 'mean' | 'user_mean' } = {}): RecModel {
  const d = req(train, '인기 추천');
  const M = matrix(d);
  const { gm, imean, umean } = means(d, M);
  const kind = o.kind ?? 'popular';
  return { kind: 'rec', method: kind, pred: M.map((_, u) => d.items.map((__, i) => (kind === 'mean' ? gm : kind === 'user_mean' ? umean[u] : imean[i]))) };
}

/** 학생끼리 코사인 유사도 (학생 평균을 뺀 별점 기준) */
export function userSimilarity(train: RatingsData): number[][] {
  const d = req(train, '비슷한 학생');
  const M = matrix(d);
  const { umean } = means(d, M);
  const C = M.map((row, u) => row.map((v) => (Number.isNaN(v) ? 0 : v - umean[u])));
  const nrm = C.map((r) => Math.sqrt(r.reduce((a, b) => a + b * b, 0)) + 1e-9);
  return C.map((a, u) => C.map((b, v) => (u === v ? 0 : a.reduce((s, x, i) => s + x * b[i], 0) / nrm[u] / nrm[v])));
}

/** rec_user_cf: 그 책을 읽은 학생 중 나와 가장 비슷한 k 명의 (별점 − 그 학생 평균) 가중 평균 + 내 평균 */
export function recUserCF(train: RatingsData, o: { k?: number } = {}): RecModel {
  const d = req(train, '비슷한 학생 추천');
  const k = Math.max(1, Math.round(o.k ?? 10));
  const M = matrix(d);
  const { umean } = means(d, M);
  const S = userSimilarity(d);
  const pred = M.map((_, u) =>
    d.items.map((__, i) => {
      const who = M.map((row, v) => (Number.isNaN(row[i]) ? -1 : v)).filter((v) => v >= 0);
      if (!who.length) return umean[u];
      const top = who.sort((a, b) => S[u][b] - S[u][a]).slice(0, k);
      let num = 0;
      let den = 0;
      for (const v of top) {
        num += S[u][v] * (M[v][i] - umean[v]);
        den += Math.abs(S[u][v]);
      }
      return den < 1e-9 ? umean[u] : clip(umean[u] + num / den);
    }),
  );
  return { kind: 'rec', method: 'user_cf', pred };
}

/** vis_neighbors: 이 학생과 가장 비슷한 k 명 */
export function recNeighbors(train: RatingsData, o: { user: number; k?: number }) {
  const S = userSimilarity(train);
  if (!(o.user >= 0 && o.user < S.length)) throw new EngineError('BAD_CONFIG', `학생 번호는 0~${S.length - 1} 이에요.`);
  return S[o.user]
    .map((s, v) => ({ user: v, similarity: s }))
    .filter((x) => x.user !== o.user)
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, Math.max(1, o.k ?? 5));
}

/** rec_content: 학생 평균 + 0.8 × (그 장르에 준 평균 − 학생 평균) (그 장르를 안 읽었으면 학생 평균) */
export function recContent(train: RatingsData, o: { weight?: number } = {}): RecModel {
  const d = req(train, '콘텐츠 기반 추천');
  const M = matrix(d);
  const { umean } = means(d, M);
  const w = o.weight ?? 0.8;
  const pred = M.map((row, u) => {
    const byGenre = new Map<string, number[]>();
    row.forEach((v, i) => {
      if (Number.isNaN(v)) return;
      const g = d.items[i].genre;
      if (!byGenre.has(g)) byGenre.set(g, []);
      byGenre.get(g)!.push(v);
    });
    return d.items.map((b) => {
      const v = byGenre.get(b.genre);
      return clip(umean[u] + (v ? v.reduce((a, c) => a + c, 0) / v.length - umean[u] : 0) * w);
    });
  });
  return { kind: 'rec', method: 'content', pred };
}

/** vis_profile: 이 학생이 장르마다 읽은 수와 평균 별점 */
export function recProfile(train: RatingsData, o: { user: number }) {
  const d = req(train, '취향 보기');
  return d.genres.map((g) => {
    const rs = d.ratings.filter((r) => r.u === o.user && d.items[r.i].genre === g).map((r) => r.r);
    return { genre: g, count: rs.length, mean: rs.length ? rs.reduce((a, b) => a + b, 0) / rs.length : null };
  });
}

/**
 * rec_mf: 행렬 분해 (편향 포함) SGD. 예상 = 전체 평균 + 학생 편향 + 책 편향 + 학생 벡터 · 책 벡터.
 * 별점 칸마다 한 걸음 (lr, reg), 한 에폭 = 모든 훈련 칸 한 번 (섞어서).
 */
export function recMF(train: RatingsData, o: { dim?: number; epochs?: number; lr?: number; reg?: number; seed?: number } = {}): RecModel {
  const d = req(train, '행렬 분해');
  const dim = Math.max(1, Math.min(32, Math.round(o.dim ?? 4)));
  const epochs = Math.max(1, Math.min(1000, Math.round(o.epochs ?? 30)));
  const lr = o.lr ?? 0.02;
  const reg = o.reg ?? 0.05;
  const rng = new Rng(o.seed ?? 0);
  const NU = d.users;
  const NB = d.items.length;
  const P = Array.from({ length: NU }, () => Array.from({ length: dim }, () => rng.normal() * 0.1));
  const Q = Array.from({ length: NB }, () => Array.from({ length: dim }, () => rng.normal() * 0.1));
  const bu = new Array(NU).fill(0);
  const bi = new Array(NB).fill(0);
  const gm = d.ratings.reduce((a, r) => a + r.r, 0) / Math.max(1, d.ratings.length);
  const dot = (u: number, i: number) => P[u].reduce((s, v, k) => s + v * Q[i][k], 0);
  const history: NonNullable<RecModel['history']> = [];
  for (let e = 0; e < epochs; e++) {
    for (const { u, i, r } of rng.shuffle(d.ratings.slice())) {
      const err = r - (gm + bu[u] + bi[i] + dot(u, i));
      bu[u] += lr * (err - reg * bu[u]);
      bi[i] += lr * (err - reg * bi[i]);
      const pu = P[u].slice();
      for (let k = 0; k < dim; k++) {
        P[u][k] += lr * (err * Q[i][k] - reg * pu[k]);
        Q[i][k] += lr * (err * pu[k] - reg * Q[i][k]);
      }
    }
    const se = d.ratings.reduce((a, { u, i, r }) => a + (clip(gm + bu[u] + bi[i] + dot(u, i)) - r) ** 2, 0);
    history.push({ epoch: e + 1, trainRmse: Math.sqrt(se / Math.max(1, d.ratings.length)) });
  }
  const pred = Array.from({ length: NU }, (_, u) => Array.from({ length: NB }, (__, i) => clip(gm + bu[u] + bi[i] + dot(u, i))));
  const xy = project2d(Q);
  return {
    kind: 'rec',
    method: 'mf',
    pred,
    itemEmbedding: Q,
    itemMap: d.items.map((b, i) => ({ ...b, x: xy[i][0], y: xy[i][1] })),
    genrePurity: purity(Q, d.items.map((b) => b.genre)),
    history,
  };
}

/** 주성분 두 개 (거듭제곱법). 2차원 이하면 그대로 */
function project2d(X: number[][]): number[][] {
  const dim = X[0]?.length ?? 0;
  if (dim <= 2) return X.map((r) => [r[0] ?? 0, r[1] ?? 0]);
  const mu = Array.from({ length: dim }, (_, k) => X.reduce((a, r) => a + r[k], 0) / X.length);
  const C = X.map((r) => r.map((v, k) => v - mu[k]));
  const comps: number[][] = [];
  for (let c = 0; c < 2; c++) {
    let v: number[] = Array.from({ length: dim }, (_, k) => (k === c ? 1 : 0.5));
    for (let it = 0; it < 100; it++) {
      const w = new Array(dim).fill(0);
      for (const r of C) {
        const s = r.reduce((a, x, k) => a + x * v[k], 0);
        for (let k = 0; k < dim; k++) w[k] += s * r[k];
      }
      for (const p of comps) {
        const s = w.reduce((a, x, k) => a + x * p[k], 0);
        for (let k = 0; k < dim; k++) w[k] -= s * p[k];
      }
      const n = Math.sqrt(w.reduce((a, x) => a + x * x, 0)) || 1;
      v = w.map((x) => x / n);
    }
    comps.push(v);
  }
  return C.map((r) => comps.map((p) => r.reduce((a, x, k) => a + x * p[k], 0)));
}

function purity(X: number[][], labels: string[]): number {
  const nrm = X.map((r) => Math.sqrt(r.reduce((a, b) => a + b * b, 0)) + 1e-12);
  let same = 0;
  X.forEach((a, i) => {
    let best = -1;
    let bs = -Infinity;
    X.forEach((b, j) => {
      if (i === j) return;
      const s = a.reduce((acc, x, k) => acc + x * b[k], 0) / nrm[i] / nrm[j];
      if (s > bs) {
        bs = s;
        best = j;
      }
    });
    if (labels[best] === labels[i]) same++;
  });
  return same / X.length;
}

/** 한 학생에게 안 읽은 책 중 상위 n 권 (λ > 0 이면 이미 고른 같은 장르 책 수 × λ 만큼 깎음 = 다양성 재정렬) */
export function recRecommend(model: RecModel, train: RatingsData, o: { user: number; n?: number; lambda?: number }) {
  const d = req(train, '추천');
  if (!model?.pred?.[o.user]) throw new EngineError('BAD_CONFIG', `학생 번호 ${o.user} 가 없어요.`);
  const read = new Set(d.ratings.filter((r) => r.u === o.user).map((r) => r.i));
  const cand = d.items.map((b) => b.id).filter((i) => !read.has(i));
  const n = Math.max(1, Math.min(cand.length, Math.round(o.n ?? 5)));
  const lam = o.lambda ?? 0;
  const pick: number[] = [];
  while (pick.length < n) {
    let best = -1;
    let bs = -Infinity;
    for (const i of cand) {
      if (pick.includes(i)) continue;
      const s = model.pred[o.user][i] - lam * pick.filter((j) => d.items[j].genre === d.items[i].genre).length;
      if (s > bs) {
        bs = s;
        best = i;
      }
    }
    pick.push(best);
  }
  return pick.map((i) => ({ item: i, title: d.items[i].title, genre: d.items[i].genre, score: model.pred[o.user][i] }));
}

/**
 * eval_rec: 시험 칸 RMSE, hit@5 (학생마다 시험 칸 중 4점 이상 책이 안 읽은 책 추천 상위 5권에 드나),
 * 상위 5권의 평균 장르 수, 한 번이라도 추천된 책 비율 (lambda 로 재정렬한 추천 기준)
 */
export function recEval(model: RecModel, train: RatingsData, test: RatingsData, o: { lambda?: number; n?: number } = {}) {
  req(train, '추천 평가');
  req(test, '추천 평가');
  if (!model?.pred) throw new EngineError('NOT_TRAINED', '추천 모델 블록을 먼저 실행하세요.');
  const se = test.ratings.reduce((a, { u, i, r }) => a + (model.pred[u][i] - r) ** 2, 0);
  const rmse = Math.sqrt(se / Math.max(1, test.ratings.length));
  const hits: boolean[] = [];
  const gcount: number[] = [];
  const shown = new Set<number>();
  for (let u = 0; u < train.users; u++) {
    const liked = test.ratings.filter((r) => r.u === u && r.r >= 4).map((r) => r.i);
    if (!liked.length) continue;
    const rec = recRecommend(model, train, { user: u, n: o.n ?? 5, lambda: o.lambda });
    hits.push(rec.some((x) => liked.includes(x.item)));
    gcount.push(new Set(rec.map((x) => x.genre)).size);
    rec.forEach((x) => shown.add(x.item));
  }
  const avg = (v: number[]) => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length);
  return { rmse, hitAt5: avg(hits.map(Number)), genreDiversity: avg(gcount), coverage: shown.size / train.items.length, users: hits.length, count: test.ratings.length };
}
