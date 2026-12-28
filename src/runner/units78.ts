/** 7단원 추천, 8단원 라벨·정제·능동 학습 (엔진 v0.9.3 rec*, label*, clean*, activeLearning) */
import { rawEngine } from '../engine';
import type { TabularDataset } from '../engine/types';
import type { PlanStep } from './plan';
import type { TrackCtx, TrackHooks } from './track';

/* eslint-disable @typescript-eslint/no-explicit-any */
type AnyEngine = Record<string, (...a: any[]) => Promise<any>>;
type Ratings = { kind: 'ratings'; name: string; genres: string[]; items: { id: number; title: string; genre: string }[]; users: number; ratings: { u: number; i: number; r: number; test?: boolean }[] };
type RecModel = { pred: number[][]; method: string; itemMap?: { id: number; title: string; genre: string; x: number; y: number }[]; genrePurity?: number; history?: { epoch: number; trainRmse: number }[] };
type Labels = { kind: 'labels'; name: string; classes: string[]; labelers: string[]; rows: { i: number; labels: Record<string, number>; truth?: number }[] };

/** 학생이 직접 붙인 라벨 (행 번호 → 클래스 번호) */
export const handLabels = new Map<number, number>();
/** 능동 학습 곡선 (전략별, 같은 화면에서 실행한 것을 겹쳐 그림) */
export const alStore: Record<string, { labels: number; accuracy: number }[]> = {};

export interface Units78Result {
  ratingsView?: { users: number; items: Ratings['items']; genres: string[]; cells: { u: number; i: number; r: number; test?: boolean }[]; split: boolean; newItems?: number[] };
  recScores?: { rmse: number; hitAt5: number; genreDiversity: number; coverage: number; users: number; model: string; lambda: number; newOnly: boolean };
  neighbors?: { user: number; list: { user: number; similarity: number; favorite: string; count: number }[] };
  recList?: { user: number; pred: number[]; read: number[]; items: Ratings['items']; lambda: number; model: string };
  profile?: { user: number; mean: number; rows: { genre: string; count: number; mean: number }[] };
  itemMap?: { points: NonNullable<RecModel['itemMap']>; genres: string[]; purity?: number };
  recCoverage?: { counts: number[]; items: Ratings['items']; genres: string[] };
  labelCompare?: { classes: string[]; labelers: string[]; features: string[]; rows: { i: number; x: number[]; labels: Record<string, number> }[] };
  agreement?: { a: string; b: string; agreement: number; kappa: number; confusion: number[][]; classes: string[]; n: number; accuracyA?: number; accuracyB?: number };
  issues?: { rows: number; duplicates: number; missing: { feature: string; count: number }[]; unknownLabels: { label: string; count: number }[]; suspiciousSmall: { feature: string; median: number; count: number }[]; total: number; fixes?: { from: string; to: string; count: number }[] };
  alCurves?: Record<string, { labels: number; accuracy: number }[]>;
  alQueries?: { x: number[][]; y: number[]; classes: string[]; queries: number[][]; start: number[]; test: number[] };
  dataCard?: { purpose: string; source: string; labeling: string; limits: string };
  showAlCurve?: boolean;
  showAlQueries?: boolean;
}

interface C78 {
  rec?: { data: Ratings; train?: Ratings; test?: Ratings; newItems?: number[]; model?: RecModel; name?: string; lambda: number };
  lab?: { L: Labels; fruit: TabularDataset; who: string };
  dirty?: { base: number };
  al?: { start: number; test: number };
  fixes?: { from: string; to: string; count: number }[];
}
type Ctx = TrackCtx & { r78?: C78; data?: TabularDataset; train?: TabularDataset; test?: TabularDataset; val?: TabularDataset; model?: any; normalized?: boolean };

const BASE = import.meta.env.BASE_URL;
const WHO: Record<string, string> = { 다수결: 'vote', 진짜: 'truth' };
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
function rng(seed: number) {
  let t = (seed + 0x6d2b79f5) >>> 0;
  return () => { t = (t + 0x6d2b79f5) >>> 0; let r = Math.imul(t ^ (t >>> 15), 1 | t); r ^= r + Math.imul(r ^ (r >>> 7), 61 | r); return ((r ^ (r >>> 14)) >>> 0) / 4294967296; };
}
async function json(h: TrackHooks, s: PlanStep, name: string) {
  const res = await fetch(`${BASE}content/high/datasets/${name}.json`);
  if (!res.ok) h.fail(s, `'${name}' 데이터를 불러오지 못했어요.`);
  return res.json();
}
function eng(h: TrackHooks, s: PlanStep): AnyEngine {
  const e = rawEngine() as AnyEngine | null;
  if (!e || typeof e.recEval !== 'function') h.fail(s, '이 블록은 새 엔진에서만 돌아가요. 주소에서 ?engine=mock 을 지우고 다시 열어 주세요.');
  return e as AnyEngine;
}
/** '나(직접)' 라벨을 붙인 줄만 남긴 라벨 데이터 */
function withHand(L: Labels): Labels {
  const rows = L.rows.filter((r) => handLabels.has(r.i)).map((r) => ({ ...r, labels: { ...r.labels, '나(직접)': handLabels.get(r.i)! } }));
  return { ...L, labelers: [...L.labelers, '나(직접)'], rows };
}

export async function execU78(s: PlanStep, c: Ctx, h: TrackHooks): Promise<boolean> {
  const a = s.args;
  const m = c.trackMetrics;
  const x = (c.r78 ??= {});
  const user = () => Math.max(0, Number(a.USER) - 1);
  const needRec = () => x.rec ?? h.fail(s, "먼저 '별점 데이터' 블록이 있어야 해요.");
  const needSplit = () => { const r = needRec(); return r.train && r.test ? (r as Required<typeof r>) : h.fail(s, "먼저 '별점 % 학습' 블록으로 나눠야 해요."); };
  const needModel = () => { const r = needSplit(); return r.model ? r : h.fail(s, '먼저 추천 모델 블록이 있어야 해요.'); };
  const ratingsPanel = () => {
    const r = x.rec!;
    const cells = r.train ? [...r.train.ratings.map((q) => ({ ...q, test: false })), ...r.test!.ratings.map((q) => ({ ...q, test: true }))] : r.data.ratings.map((q) => ({ ...q, test: false }));
    h.panel((p) => ({ ...p, ratingsView: { users: r.data.users, items: r.data.items, genres: r.data.genres, cells, split: !!r.train, newItems: r.newItems }, focus: 'chart' }));
  };
  const setData = (d: TabularDataset) => {
    c.data = d;
    if (c.train) h.warn(s, "정리는 '나누기' 전에 해야 훈련·시험에 함께 들어가요.");
    m.rowCount = d.rows.length;
    h.panel((p) => ({ ...p, dataset: d }));
  };
  const needTable = () => c.data ?? h.fail(s, '먼저 데이터를 불러와야 해요.');

  switch (s.op) {
    // ================= 7단원 =================
    case 'data_ratings': {
      const d = (await eng(h, s).ratingsFromJSON(await json(h, s, String(a.NAME)))) as Ratings;
      x.rec = { data: d, lambda: 0 };
      h.preview(s.id, `${d.users}명 × ${d.items.length}권 · 별점 ${d.ratings.length}개`);
      h.panel((p) => ({ ...p, recScores: undefined, recList: undefined, neighbors: undefined, profile: undefined, itemMap: undefined, recCoverage: undefined, ratingsView: undefined }));
      return true;
    }
    case 'vis_ratings':
      needRec();
      ratingsPanel();
      return true;
    case 'ratings_split': {
      const r = needRec();
      const sp = await eng(h, s).ratingsSplit(r.data, Number(a.RATIO));
      Object.assign(r, { train: sp.train, test: sp.test, newItems: undefined, model: undefined });
      h.preview(s.id, `학습 ${sp.train.ratings.length} / 시험 ${sp.test.ratings.length}칸`);
      return true;
    }
    case 'data_new_items': {
      const r = needSplit();
      const o = await eng(h, s).ratingsNewItems(r.train, r.test, { n: Number(a.N) });
      Object.assign(r, { train: o.train, test: o.test, newItems: o.newItems });
      h.preview(s.id, o.newItems.map((i: number) => r.data.items[i].title).join(', '));
      return true;
    }
    case 'rec_popular': case 'rec_user_cf': case 'rec_content': case 'rec_mf': {
      const r = needSplit();
      const e = eng(h, s);
      const [model, name] = s.op === 'rec_popular' ? [await e.recPopular(r.train), '인기 책']
        : s.op === 'rec_user_cf' ? [await e.recUserCF(r.train, { k: Number(a.K) }), `비슷한 친구 ${a.K}명`]
          : s.op === 'rec_content' ? [await e.recContent(r.train), '장르 취향']
            : [await e.recMF(r.train, { dim: Number(a.DIM), epochs: Number(a.EPOCHS), lr: Number(a.LR), reg: Number(a.REG), seed: 0 }), `행렬 분해 (차원 ${a.DIM})`];
      Object.assign(r, { model, name, lambda: 0 });
      if (s.op === 'rec_mf') {
        const hist = (model as RecModel).history ?? [];
        h.preview(s.id, hist.length ? `훈련 RMSE ${hist[hist.length - 1].trainRmse.toFixed(3)}` : '✔');
        hist.forEach((q, k) => h.pushHistory({ epoch: q.epoch, loss: q.trainRmse } as never, k === hist.length - 1));
      }
      return true;
    }
    case 'rec_rerank': {
      const r = needModel();
      r.lambda = Number(a.LAMBDA);
      return true;
    }
    case 'eval_rec': {
      const r = needModel();
      const o = await eng(h, s).recEval(r.model, r.train, r.test, { lambda: r.lambda });
      Object.assign(m, { rmse: o.rmse, hitAt5: o.hitAt5, genreDiversity: o.genreDiversity, catalogCoverage: o.coverage });
      h.preview(s.id, `RMSE ${o.rmse.toFixed(3)} · 상위5 적중 ${pct(o.hitAt5)} · 장르 ${o.genreDiversity.toFixed(2)}`);
      h.panel((p) => ({ ...p, recScores: { ...o, model: r.name ?? '', lambda: r.lambda, newOnly: !!r.newItems }, focus: 'chart' }));
      return true;
    }
    case 'vis_neighbors': {
      const r = needSplit();
      const list = (await eng(h, s).recNeighbors(r.train, { user: user(), k: 5 })) as { user: number; similarity: number }[];
      const fav = (u: number) => {
        const by = new Map<string, number[]>();
        r.train.ratings.filter((q) => q.u === u).forEach((q) => { const g = r.data.items[q.i].genre; by.set(g, [...(by.get(g) ?? []), q.r]); });
        let best = '-', bm = -1, cnt = 0;
        for (const [g, v] of by) { const mm = v.reduce((p, q) => p + q, 0) / v.length; if (mm > bm || (mm === bm && v.length > cnt)) { best = g; bm = mm; cnt = v.length; } }
        return { favorite: best, count: r.train.ratings.filter((q) => q.u === u).length };
      };
      h.panel((p) => ({ ...p, neighbors: { user: user(), list: list.map((q) => ({ ...q, ...fav(q.user) })) }, focus: 'chart' }));
      return true;
    }
    case 'vis_recommend': {
      const r = needModel();
      const u = user();
      if (u >= r.data.users) h.fail(s, `학생 번호는 1~${r.data.users} 이에요.`);
      h.panel((p) => ({ ...p, recList: { user: u, pred: r.model.pred[u], read: r.train.ratings.filter((q) => q.u === u).map((q) => q.i), items: r.data.items, lambda: r.lambda, model: r.name ?? '' }, focus: 'chart' }));
      return true;
    }
    case 'vis_profile': {
      const r = needRec();
      const tr = r.train ?? r.data;
      const rows = (await eng(h, s).recProfile(tr, { user: user() })) as { genre: string; count: number; mean: number }[];
      const mine = tr.ratings.filter((q) => q.u === user()).map((q) => q.r);
      h.panel((p) => ({ ...p, profile: { user: user(), mean: mine.reduce((q, w) => q + w, 0) / Math.max(1, mine.length), rows }, focus: 'chart' }));
      return true;
    }
    case 'vis_item_embedding': {
      const r = needModel();
      if (!r.model.itemMap) h.fail(s, "책 임베딩은 '행렬 분해' 모델에서만 볼 수 있어요.");
      h.panel((p) => ({ ...p, itemMap: { points: r.model!.itemMap!, genres: r.data.genres, purity: r.model!.genrePurity }, focus: 'chart' }));
      return true;
    }
    case 'vis_rec_coverage': {
      const r = needModel();
      const counts = new Array(r.data.items.length).fill(0);
      for (let u = 0; u < r.data.users; u++) {
        const read = new Set(r.train.ratings.filter((q) => q.u === u).map((q) => q.i));
        const cand = r.data.items.map((b) => b.id).filter((i) => !read.has(i));
        const pick: number[] = [];
        while (pick.length < 5 && pick.length < cand.length) {
          let best = -1, bs = -Infinity;
          for (const i of cand) { if (pick.includes(i)) continue; const sc = r.model.pred[u][i] - r.lambda * pick.filter((j) => r.data.items[j].genre === r.data.items[i].genre).length; if (sc > bs) { bs = sc; best = i; } }
          pick.push(best);
        }
        pick.forEach((i) => counts[i]++);
      }
      h.panel((p) => ({ ...p, recCoverage: { counts, items: r.data.items, genres: r.data.genres }, focus: 'chart' }));
      return true;
    }
    case 'vis_loss_curve': {
      const hist = x.rec?.model?.history;
      if (!hist) return false;
      h.panel((p) => ({ ...p, showLoss: true, focus: 'chart' }));
      return true;
    }

    // ================= 8단원: 라벨 =================
    case 'data_labels': {
      const e = eng(h, s);
      const L = (await e.labelsFromJSON(await json(h, s, String(a.NAME)))) as Labels;
      const fruit = (await e.loadSample('fruit')) as TabularDataset;
      x.lab = { L, fruit, who: 'truth' };
      h.clearTable();
      c.data = await e.useLabels(fruit, L, 'truth');
      h.preview(s.id, `${L.rows.length}개 · 라벨러 ${L.labelers.join('·')}`);
      h.panel((p) => ({ ...p, dataset: c.data, labelCompare: undefined, agreement: undefined }));
      return true;
    }
    case 'vis_label_compare': {
      const l = x.lab ?? h.fail(s, "먼저 '라벨러 데이터' 블록이 있어야 해요.");
      h.panel((p) => ({ ...p, labelCompare: { classes: l.L.classes, labelers: l.L.labelers, features: l.fruit.features, rows: l.L.rows.map((r, k) => ({ i: r.i, x: l.fruit.rows[k].x, labels: r.labels })) }, focus: 'chart' }));
      return true;
    }
    case 'eval_agreement': {
      const l = x.lab ?? h.fail(s, "먼저 '라벨러 데이터' 블록이 있어야 해요.");
      const A = WHO[String(a.A)] ?? String(a.A), B = WHO[String(a.B)] ?? String(a.B);
      const hand = A === '나(직접)' || B === '나(직접)';
      const L = hand ? withHand(l.L) : l.L;
      if (hand && L.rows.length < 5) h.fail(s, "'라벨 비교표'에서 직접 라벨을 5개 이상 붙여야 일치도를 잴 수 있어요.");
      if (A === B) h.fail(s, '서로 다른 두 사람을 골라요.');
      const o = await eng(h, s).labelAgreement(L, A, B);
      m.kappa = o.kappa;
      h.preview(s.id, `일치 ${pct(o.agreement)} · 카파 ${o.kappa.toFixed(2)}`);
      h.panel((p) => ({ ...p, agreement: { a: String(a.A), b: String(a.B), agreement: o.agreement, kappa: o.kappa, confusion: o.confusion, classes: o.classes, n: L.rows.length, accuracyA: o.accuracyA, accuracyB: o.accuracyB }, focus: 'chart' }));
      return true;
    }
    case 'label_vote': {
      const l = x.lab ?? h.fail(s, "먼저 '라벨러 데이터' 블록이 있어야 해요.");
      const o = await eng(h, s).labelVote(l.L);
      h.preview(s.id, o.accuracy !== undefined ? `다수결 라벨 정확도 ${pct(o.accuracy)}` : '✔');
      return true;
    }
    case 'label_use': {
      const l = x.lab ?? h.fail(s, "먼저 '라벨러 데이터' 블록이 있어야 해요.");
      const who = WHO[String(a.WHO)] ?? String(a.WHO);
      l.who = who;
      if (who === '나(직접)') {
        if (handLabels.size < 10) h.fail(s, "'라벨 비교표'에서 직접 라벨을 10개 이상 붙여야 학습에 쓸 수 있어요.");
        c.data = { ...l.fruit, rows: l.fruit.rows.map((r, k) => ({ ...r, y: l.L.rows[k].truth ?? r.y })) };
      } else c.data = await eng(h, s).useLabels(l.fruit, l.L, who);
      if (who === 'truth') m.usedTruthLabels = 1;
      const truth = l.L.rows.map((r) => r.truth);
      const acc = who === '나(직접)' ? [...handLabels].filter(([i, v]) => truth[i] === v).length / handLabels.size : c.data!.rows.filter((r, k) => r.y === truth[k]).length / c.data!.rows.length;
      h.preview(s.id, `${who === '나(직접)' ? `직접 ${handLabels.size}개` : `${c.data!.rows.length}개`} · 라벨 정확도 ${pct(acc)}`);
      return true;
    }
    case 'data_split': {
      // 라벨 데이터: 훈련은 고른 라벨, 시험은 언제나 진짜 라벨
      const l = x.lab;
      if (!l || a.AS === 'validation') return false;
      const n = l.fruit.rows.length;
      const r = rng(Number(a.SEED) > 0 ? Number(a.SEED) : h.seed);
      const idx = Array.from({ length: n }, (_, i) => i);
      for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      const cut = Math.round((Number(a.RATIO) / 100) * n);
      const truthOf = (k: number) => l.L.rows[k].truth ?? l.fruit.rows[k].y;
      let trI = idx.slice(0, cut);
      const teI = idx.slice(cut);
      const labelOf = (k: number) => (l.who === '나(직접)' ? handLabels.get(l.L.rows[k].i) : c.data!.rows[k].y);
      if (l.who === '나(직접)') trI = trI.filter((k) => handLabels.has(l.L.rows[k].i));
      const base = { ...l.fruit, classNames: l.L.classes.slice() };
      c.train = { ...base, rows: trI.map((k) => ({ ...l.fruit.rows[k], y: labelOf(k)! })) };
      c.test = { ...base, rows: teI.map((k) => ({ ...l.fruit.rows[k], y: truthOf(k) })) };
      c.val = undefined;
      h.preview(s.id, `훈련 ${c.train.rows.length} / 테스트 ${c.test.rows.length} (시험은 진짜 라벨)`);
      return true;
    }
    case 'data_label_noise': {
      const tr = c.train ?? h.fail(s, "'나누기' 블록 뒤에 놓아요 (훈련 라벨만 바꿔요).");
      const o = await eng(h, s).labelNoise(tr, { rate: Number(a.RATE), seed: h.seed });
      c.train = o;
      m.labelNoise = Number(a.RATE);
      h.preview(s.id, `${o.flipped.length}개 라벨을 바꿈`);
      return true;
    }
    case 'data_card':
      h.panel((p) => ({ ...p, dataCard: { purpose: String(a.PURPOSE), source: String(a.SOURCE), labeling: String(a.LABELING), limits: String(a.LIMITS) } }));
      return true;

    // ================= 8단원: 정제 =================
    case 'data_sample': {
      x.lab = undefined; x.al = undefined;
      if (a.NAME !== 'fruit_dirty') { x.dirty = undefined; return false; }
      const d = await eng(h, s).dirtyTableFromJSON(await json(h, s, 'fruit_dirty'));
      h.clearTable();
      Object.assign(c, { px: undefined, sq: undefined });
      x.dirty = { base: d.baseClasses };
      x.fixes = undefined;
      c.data = d;
      m.rowCount = d.rows.length;
      h.preview(s.id, `${d.rows.length}줄`);
      h.panel((p) => ({ ...p, dataset: d, issues: undefined }));
      return true;
    }
    case 'vis_issues': {
      const d = needTable();
      const o = await eng(h, s).dataIssues(d, { baseClasses: x.dirty?.base });
      const total = o.duplicates + o.missing.reduce((p: number, q: { count: number }) => p + q.count, 0) + o.unknownLabels.reduce((p: number, q: { count: number }) => p + q.count, 0) + o.suspiciousSmall.reduce((p: number, q: { count: number }) => p + q.count, 0);
      m.dataIssues = total;
      m.rowCount = d.rows.length;
      h.preview(s.id, total ? `문제 ${total}개` : '문제 없음 ✔');
      h.panel((p) => ({ ...p, issues: { ...o, total, fixes: x.fixes }, focus: 'chart' }));
      return true;
    }
    case 'clean_duplicates': {
      const d = needTable();
      const o = await eng(h, s).cleanDuplicates(d);
      h.preview(s.id, `${d.rows.length - o.rows.length}줄 지움`);
      setData(o);
      return true;
    }
    case 'clean_missing': {
      const d = needTable();
      const before = d.rows.reduce((p, r) => p + r.x.filter(Number.isNaN).length, 0);
      const o = await eng(h, s).cleanMissing(d, String(a.MODE));
      h.preview(s.id, a.MODE === 'drop' ? `${d.rows.length - o.rows.length}줄 지움` : `빈칸 ${before}개 채움`);
      setData(o);
      return true;
    }
    case 'clean_units': {
      const d = needTable();
      const f = String(a.FEATURE).trim();
      const name = d.features.find((q) => q === f) ?? d.features.find((q) => q.startsWith(f)) ?? h.fail(s, `'${f}' 열이 없어요. 있는 열: ${d.features.join(', ')}`);
      const j = d.features.indexOf(name);
      const n = d.rows.filter((r) => !Number.isNaN(r.x[j]) && r.x[j] < Number(a.BELOW)).length;
      const o = await eng(h, s).cleanUnits(d, { feature: name, below: Number(a.BELOW), times: Number(a.TIMES) });
      h.preview(s.id, `${n}개 고침`);
      setData(o);
      return true;
    }
    case 'clean_labels': {
      const d = needTable();
      const o = await eng(h, s).cleanLabels(d, { baseClasses: x.dirty?.base });
      x.fixes = o.fixes;
      h.preview(s.id, o.fixes.length ? o.fixes.map((q: { from: string; to: string; count: number }) => `'${q.from}'→${q.to} ${q.count}`).join(', ') : '고칠 것 없음');
      setData(o);
      return true;
    }

    // ================= 8단원: 능동 학습 =================
    case 'al_pool': {
      const d = needTable();
      if (d.task !== 'classification') h.fail(s, '능동 학습은 분류 데이터에서 해요.');
      x.al = { start: Number(a.START), test: Number(a.TEST) };
      h.preview(s.id, `풀 ${d.rows.length - x.al.test} · 시험 ${x.al.test} · 처음 라벨 ${x.al.start}`);
      return true;
    }
    case 'al_loop': {
      const al = x.al ?? h.fail(s, "먼저 '라벨 없는 풀' 블록이 있어야 해요.");
      const mdl = c.model ?? h.fail(s, '먼저 이웃 찾기(KNN) 모델 블록이 있어야 해요.');
      if (mdl.type !== 'knn') h.fail(s, '능동 학습은 이웃 찾기(KNN) 모델로 해요.');
      const k = Number(mdl.config?.k ?? 5);
      const d = c.data!;
      const strategy = String(a.STRATEGY);
      const e = eng(h, s);
      const o = await e.activeLearning(d, { start: al.start, test: al.test, strategy, step: Number(a.STEP), budget: Number(a.BUDGET), k, seed: h.seed });
      alStore[strategy] = o.curve;
      c.train = { ...d, rows: (o.labeled as number[]).map((i) => d.rows[i]) };
      c.test = { ...d, rows: (o.test as number[]).map((i) => d.rows[i]) };
      c.val = undefined;
      await mdl.fit(c.train, { epochs: 1 });
      m.labelsUsed = o.labels;
      h.preview(s.id, `라벨 ${o.labels}개 · 시험 ${pct(o.accuracy)}`);
      h.panel((p) => ({ ...p, alCurves: { ...alStore }, alQueries: { x: d.rows.map((r) => r.x), y: d.rows.map((r) => r.y), classes: d.classNames ?? [], queries: o.queries, start: (o.labeled as number[]).slice(0, al.start), test: o.test } }));
      return true;
    }
    case 'vis_learning_curve':
      if (!Object.keys(alStore).length) h.fail(s, "먼저 '능동 학습' 블록이 있어야 해요.");
      h.panel((p) => ({ ...p, alCurves: { ...alStore }, showAlCurve: true, focus: 'chart' }));
      return true;
    case 'vis_queries':
      if (!x.al) return false;
      h.panel((p) => ({ ...p, showAlQueries: true, focus: 'chart' }));
      return true;
  }
  return false;
}
