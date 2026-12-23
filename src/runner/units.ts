/**
 * 4~9단원 블록 (엔진 v0.9~): 책임 있는 AI, 강화학습, 시계열, 프로젝트, 추천, 데이터.
 * runner.ts 가 execModern 보다 먼저 부른다. 처리했으면 true.
 */
import type { ModelHandle, PixelDataset, TabularDataset } from '../engine/types';
import { rawEngine } from '../engine';
import type { PlanStep } from './plan';
import type { TrackCtx, TrackHooks } from './track';
import { execRL, type RLView } from './units5';
import { execU9, type Units9Result } from './units9';
import { execTS, type Units6Result } from './units6';
import { execU78, type Units78Result } from './units78';

/** 결과 패널에 더하는 칸 */
export interface UnitsResult extends Units9Result, Units6Result, Units78Result {
  rl?: RLView;
  groupCounts?: { group: string; rows: { name: string; count: number; positive: number }[]; classes?: string[] };
  groupScores?: { group: string; rows: { name: string; count: number; accuracy: number; recall?: number; positiveRate?: number }[]; gap: number; min: number };
  adversarial?: { eps: number[]; items: { label: string; byEps: { original: number[]; noise: number[]; adversarial: number[]; before: Pred; after: Pred; fooled: boolean }[] }[]; w: number; h: number; curve?: { eps: number; accuracy: number }[]; chosen: number };
  importance?: { metric: string; baseline: number; features: { name: string; importance: number; std?: number }[] };
  saliency?: { items: { image: number[]; map: number[]; label: string; pred: string; marked?: boolean }[]; w: number; h: number; clean?: number };
  clients?: { clients: { name: string; count: number; classes?: number[] }[]; history: { round: number; clients: { name: string; accuracy: number }[]; average: number }[]; accuracy?: number; epsilon?: number | null; mode: string; dp?: { noise: number; clip: number } };
}
type Pred = { label: string; prob: number };
function toPred(p: unknown, names: string[]): Pred {
  const q = (p ?? {}) as { value?: number | string; label?: string; probs?: number[]; probabilities?: number[] };
  const probs = q.probs ?? q.probabilities ?? [];
  const v = typeof q.value === 'number' ? q.value : names.indexOf(String(q.value));
  return { label: q.label ?? names[v] ?? String(q.value ?? ''), prob: probs[v] ?? Math.max(0, ...probs) };
}

interface UnitsCtx {
  adv?: number;
  attackEps?: number;
  wmClass?: number;
  clients?: { n: number; mode: string };
  dp?: { noise: number; clip: number };
  layers?: { units: number; activation: string }[];
  fed?: { accuracy: number };
}

/* eslint-disable @typescript-eslint/no-explicit-any */
type AnyEngine = Record<string, (...a: any[]) => Promise<any>>;
type AnyModel = ModelHandle & Record<string, any>;

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
function need<T>(h: TrackHooks, s: PlanStep, v: T | undefined | null, msg: string): T {
  if (v === undefined || v === null) h.fail(s, msg);
  return v as T;
}
function eng(h: TrackHooks, s: PlanStep, fn: string): AnyEngine {
  const e = rawEngine() as AnyEngine | null;
  if (!e || typeof e[fn] !== 'function') h.fail(s, '이 블록은 새 엔진에서만 돌아가요. 주소에서 ?engine=mock 을 지우고 다시 열어 주세요.');
  return e as AnyEngine;
}
function model(h: TrackHooks, s: PlanStep, msg = '먼저 모델을 만들고 학습해야 해요.'): AnyModel {
  return need(h, s, h.getModel(), msg) as AnyModel;
}
/** 표 데이터에서 집단 특징 열 번호와 이름 */
function groupInfo(h: TrackHooks, s: PlanStep, d: TabularDataset, group: string) {
  const j = d.features.indexOf(group);
  if (j < 0) h.fail(s, `'${group}' 특징이 없어요. 지금 특징: ${d.features.join(', ')}`);
  const names = ((d as unknown as { groups?: string[] }).groups) ?? [];
  return { j, name: (v: number) => names[v] ?? String(v) };
}

export async function execUnits(s: PlanStep, t: TrackCtx & { u?: UnitsCtx }, h: TrackHooks): Promise<boolean> {
  const a = s.args;
  const u = (t.u ??= {});
  if (await execRL(s, t, h)) return true;
  if (await execTS(s, t, h)) return true;
  if (await execU78(s, t as never, h)) return true;
  if (await execU9(s, t as never, h)) return true;
  switch (s.op) {
    // ================= 4단원 =================
    case 'model_nn': {
      // 연합학습·DP 는 순수 JS 완전연결 신경망이라 층 설정만 기억해 두고 원래 처리로 넘긴다
      u.layers = (s.body?.LAYERS ?? []).filter((l) => l.op === 'model_layer').map((l) => ({ units: Number(l.args.UNITS), activation: String(l.args.ACT) }));
      return false;
    }
    case 'vis_group_counts': {
      const d = need(h, s, h.tables?.().data ?? h.table().train, '먼저 데이터를 불러와야 해요.');
      const g = String(a.GROUP).trim();
      const hasGroup = d.rows.some((r) => (r as { group?: string }).group !== undefined);
      const { j, name } = hasGroup ? { j: -1, name: (v: number) => String(v) } : groupInfo(h, s, d, g);
      const map = new Map<string, { count: number; positive: number }>();
      const pos = d.classNames && d.classNames.length === 2 ? 1 : -1;
      for (const r of d.rows) { const k = hasGroup ? String((r as { group?: string }).group) : name(Number(r.x[j])); const e = map.get(k) ?? { count: 0, positive: 0 }; e.count++; if (Number(r.y) === pos) e.positive++; map.set(k, e); }
      const rows = [...map.entries()].sort((x, y) => x[0].localeCompare(y[0])).map(([k, v]) => ({ name: k, ...v }));
      h.panel((p) => ({ ...p, groupCounts: { group: g, rows, classes: d.classNames }, focus: 'chart' }));
      return true;
    }
    case 'data_drop_feature': {
      const tb = need(h, s, h.tables?.(), '먼저 데이터를 불러와야 해요.');
      const f = String(a.FEATURE).trim();
      const base = need(h, s, tb.data ?? tb.train, '먼저 데이터를 불러와야 해요.');
      const j = base.features.indexOf(f);
      if (j < 0) h.fail(s, `'${f}' 특징이 없어요. 지금 특징: ${base.features.join(', ')}`);
      const drop = (d?: TabularDataset): TabularDataset | undefined => d && ({ ...d, features: d.features.filter((_, i) => i !== j), rows: d.rows.map((r) => ({ ...r, x: r.x.filter((_, i) => i !== j) })) } as TabularDataset);
      h.setTable?.({ data: drop(tb.data), train: drop(tb.train), test: drop(tb.test) }); // row.group 은 그대로 남아 집단 정확도를 잴 수 있다
      h.preview(s.id, `특징 ${base.features.length - 1}개`);
      return true;
    }
    case 'data_rebalance': {
      const tb = need(h, s, h.tables?.(), '먼저 데이터를 불러와야 해요.');
      const train = need(h, s, tb.train, "먼저 '훈련/테스트 나누기'로 나눠야 해요. 비율은 훈련 데이터만 바꿔요.");
      const e = eng(h, s, 'rebalanceGroups');
      const r = await e.rebalanceGroups(train, { ratio: Number(a.RATIO), seed: h.seed }) as TabularDataset;
      h.setTable?.({ train: r });
      h.preview(s.id, `훈련 ${train.rows.length} → ${r.rows.length}줄`);
      return true;
    }
    case 'eval_group': {
      const m = model(h, s);
      const ds = need(h, s, h.tables?.().test ?? h.table().eval, '평가할 데이터가 없어요.');
      const r = await m.evaluate(ds) as unknown as { groups?: { name: string; count: number; accuracy: number; recall?: number; positiveRate?: number }[]; groupGap?: number; groupAccuracyMin?: number };
      if (!r.groups?.length) h.fail(s, '이 데이터에는 집단 정보가 없어요. 장학금 심사 기록처럼 집단이 있는 데이터를 써 보세요.');
      t.trackMetrics.groupGap = r.groupGap ?? 0;
      t.trackMetrics.groupAccuracyMin = r.groupAccuracyMin ?? Math.min(...r.groups!.map((g) => g.accuracy));
      h.preview(s.id, `차이 ${pct(Math.abs(r.groupGap ?? 0))}`);
      h.panel((p) => ({ ...p, groupScores: { group: String(a.GROUP), rows: r.groups!, gap: r.groupGap ?? 0, min: t.trackMetrics.groupAccuracyMin }, focus: 'chart' }));
      return true;
    }
    case 'train_adversarial': {
      u.adv = Number(a.EPS);
      const m = h.getModel() as AnyModel | undefined;
      if (m?.configure) m.configure({ adversarial: u.adv } as never);
      else h.warn(s, '모델 블록 다음에 놓아야 적용돼요.');
      h.preview(s.id, `세기 ${u.adv}`);
      return true;
    }
    case 'attack_fgsm': {
      const m = model(h, s);
      const px = need(h, s, t.px, '그림 데이터에서 공격할 수 있어요.');
      if (typeof m.attackCurve !== 'function') h.fail(s, '공격은 신경망(그림) 모델에서 써요.');
      const test = px.test ?? px.val ?? px.data;
      const eps = Number(a.EPS);
      u.attackEps = eps;
      const curve = await m.attackCurve(test, { eps: [...new Set([0, 0.02, 0.05, 0.1, 0.2, 0.3, eps])].sort((x, y) => x - y), n: 1000 }) as { eps: number; accuracy: number }[];
      const at = curve.find((c) => Math.abs(c.eps - eps) < 1e-9);
      t.trackMetrics.attackedAccuracy = at?.accuracy ?? NaN;
      h.preview(s.id, `공격 뒤 ${at ? pct(at.accuracy) : '-'}`);
      h.panel((p) => ({ ...p, adversarial: { ...((p as UnitsResult).adversarial ?? { items: [], w: test.width, h: test.height, eps: [] }), curve, chosen: eps }, focus: 'chart' }));
      return true;
    }
    case 'vis_adversarial': {
      const m = model(h, s);
      const px = need(h, s, t.px, '그림 데이터가 없어요.');
      if (typeof m.attack !== 'function') h.fail(s, '공격 그림은 신경망(그림) 모델에서 볼 수 있어요.');
      const test = px.test ?? px.val ?? px.data;
      const epsList = [...new Set([0.02, 0.05, 0.1, 0.2, 0.3, u.attackEps ?? 0.1])].sort((x, y) => x - y);
      const items: NonNullable<UnitsResult['adversarial']>['items'] = [];
      for (const r of test.rows.slice(0, 4)) {
        const byEps = [];
        for (const eps of epsList) {
          const o = await m.attack(r.x, { eps, label: r.y });
          byEps.push({ original: Array.from(o.original as ArrayLike<number>), noise: Array.from(o.noise as ArrayLike<number>), adversarial: Array.from(o.adversarial as ArrayLike<number>), before: toPred(o.before, test.classNames), after: toPred(o.after, test.classNames), fooled: !!o.fooled });
        }
        items.push({ label: test.classNames[r.y as number] ?? String(r.y), byEps });
      }
      h.panel((p) => ({ ...p, adversarial: { ...((p as UnitsResult).adversarial ?? {}), items, eps: epsList, w: test.width, h: test.height, chosen: u.attackEps ?? 0.1 }, focus: 'chart' }));
      return true;
    }
    case 'data_watermark': {
      const px = need(h, s, t.px, '숫자 그림 데이터에 점을 찍어요.');
      const e = eng(h, s, 'watermark');
      u.wmClass = Number(a.CLASS);
      const d = await e.watermark(px.data, { cls: u.wmClass, ratio: Number(a.RATIO) / 100 }) as PixelDataset;
      px.data = d;
      const n = (d.rows as { marked?: boolean }[]).filter((r) => r.marked).length;
      h.preview(s.id, `${n}장에 점`);
      h.panel((p) => ({ ...p, pixels: { ds: d, label: `${d.name} (숫자 ${u.wmClass}에 점)` } }));
      return true;
    }
    case 'vis_saliency': {
      const m = model(h, s);
      if (typeof m.saliency !== 'function') h.fail(s, '주목한 곳 보기는 신경망 모델에서 써요.');
      if (!t.px) {
        // 표 신경망: 특징별 중요도로 보여 준다
        const ds = need(h, s, h.table().eval, '평가할 데이터가 없어요.');
        const r = await m.saliency(ds.rows[0].x) as { map: number[] };
        h.panel((p) => ({ ...p, importance: { metric: '기울기 크기', baseline: 0, features: ds.features.map((f, i) => ({ name: f, importance: r.map[i] ?? 0 })) }, focus: 'chart' }));
        return true;
      }
      const test = t.px.test ?? t.px.val ?? t.px.data;
      const rows = [...test.rows.filter((r) => u.wmClass !== undefined && r.y === u.wmClass).slice(0, 3), ...test.rows.filter((r) => r.y !== u.wmClass).slice(0, 3)].slice(0, 6);
      const items: NonNullable<UnitsResult['saliency']>['items'] = [];
      for (const r of rows) {
        const o = await m.saliency(r.x) as { map: number[][] | number[]; prediction?: unknown };
        const map = (Array.isArray(o.map[0]) ? (o.map as number[][]).flat() : o.map) as number[];
        items.push({ image: Array.from(r.x), map, label: test.classNames[r.y as number] ?? String(r.y), pred: toPred(o.prediction, test.classNames).label, marked: !!(r as { marked?: boolean }).marked });
      }
      let clean: number | undefined;
      if (u.wmClass !== undefined) {
        const e = eng(h, s, 'removeWatermark');
        const ct = await e.removeWatermark(test, { cls: u.wmClass });
        clean = (await m.evaluate(ct)).accuracy;
        if (clean !== undefined) t.trackMetrics.cleanAccuracy = clean;
      }
      h.panel((p) => ({ ...p, saliency: { items, w: test.width, h: test.height, clean }, focus: 'chart' }));
      return true;
    }
    case 'eval_importance': {
      const m = model(h, s);
      if (t.px) h.fail(s, "그림 모델은 '주목한 곳 보기'로 확인해요.");
      const ds = need(h, s, h.table().eval, '평가할 데이터가 없어요.');
      const e = eng(h, s, 'permutationImportance');
      const r = await e.permutationImportance(m, ds, { repeats: 3 }) as NonNullable<UnitsResult['importance']>;
      const top = [...r.features].sort((x, y) => y.importance - x.importance)[0];
      h.preview(s.id, top ? `가장 중요: ${top.name}` : '');
      h.panel((p) => ({ ...p, importance: r, focus: 'chart' }));
      return true;
    }
    case 'data_clients': {
      const px = need(h, s, t.px, '숫자 그림 데이터를 반으로 나눠요.');
      const train = need(h, s, px.train, "먼저 '훈련/테스트 나누기'로 나눠야 해요.");
      u.clients = { n: Number(a.N), mode: String(a.MODE) };
      const e = eng(h, s, 'splitClients');
      const parts = await e.splitClients(train, { n: u.clients.n, mode: u.clients.mode }) as { name: string; data: PixelDataset }[];
      const clients = parts.map((c) => { const cls = new Array(train.classNames.length).fill(0); for (const r of c.data.rows) cls[r.y as number]++; return { name: c.name, count: c.data.rows.length, classes: cls }; });
      h.preview(s.id, `반 ${parts.length}개`);
      h.panel((p) => ({ ...p, clients: { clients, history: [], mode: u.clients!.mode }, focus: 'chart' }));
      return true;
    }
    case 'train_dp': {
      u.dp = { noise: Number(a.NOISE), clip: Number(a.CLIP) };
      t.trackMetrics.dpNoise = u.dp.noise;
      h.preview(s.id, `노이즈 ${u.dp.noise}`);
      return true;
    }
    case 'train_federated': {
      const px = need(h, s, t.px, '숫자 그림 데이터가 있어야 해요.');
      const train = need(h, s, px.train, "먼저 '훈련/테스트 나누기'로 나눠야 해요.");
      const test = px.test ?? px.val ?? train;
      const c = need(h, s, u.clients, "먼저 '데이터를 반으로 나누기' 블록이 있어야 해요.");
      if (!u.layers?.length) h.fail(s, "연합학습은 '층 추가'만 쓴 신경망으로 해요 (합성곱 층은 안 돼요).");
      const e = eng(h, s, 'federatedTrain');
      h.preview(s.id, '학습 중…');
      const r = await e.federatedTrain(train, test, {
        clients: c.n, mode: c.mode, rounds: Number(a.ROUNDS), localEpochs: Number(a.EPOCHS), layers: u.layers, dp: u.dp, compare: false, seed: h.seed,
        onRound: (x: { round: number; average: number }) => h.preview(s.id, `${x.round}/${a.ROUNDS} 라운드 · ${pct(x.average)}`),
      }) as NonNullable<UnitsResult['clients']> & { accuracy: number; epsilon?: number | null };
      u.fed = { accuracy: r.accuracy };
      t.trackMetrics.testAccuracy = r.accuracy;
      if (u.dp) t.trackMetrics.dpNoise = u.dp.noise;
      h.preview(s.id, `합친 모델 ${pct(r.accuracy)}${r.epsilon ? ` · ε ${r.epsilon.toFixed(1)}` : ''}`);
      h.panel((p) => ({ ...p, clients: { clients: r.clients, history: r.history, accuracy: r.accuracy, epsilon: r.epsilon, mode: c.mode, dp: u.dp }, history: r.history.map((x) => ({ epoch: x.round, step: x.round, loss: 1 - x.average, accuracy: x.average })), showLoss: false, focus: 'chart' }));
      return true;
    }
    case 'train_epochs':
    case 'train_fit': {
      // DP 만 켜고 연합학습이 없으면: 순수 JS 신경망으로 개인정보 보호 학습
      if (!u.dp || u.clients || !t.px) return false;
      const px = t.px;
      const train = need(h, s, px.train, "먼저 '훈련/테스트 나누기'로 나눠야 해요.");
      if (!u.layers?.length) h.fail(s, "개인정보 보호 학습은 '층 추가'만 쓴 신경망으로 해요 (합성곱 층은 안 돼요).");
      const e = eng(h, s, 'trainPrivate');
      h.preview(s.id, '학습 중…');
      const r = await e.trainPrivate(train, px.test ?? px.val ?? train, { ...u.dp, epochs: Number(a.EPOCHS ?? 5), layers: u.layers, seed: h.seed });
      u.fed = { accuracy: r.accuracy };
      t.trackMetrics.testAccuracy = r.accuracy;
      t.trackMetrics.trainAccuracy = r.trainAccuracy;
      h.preview(s.id, `✔ ${pct(r.accuracy)}${r.epsilon ? ` · ε ${r.epsilon.toFixed(1)}` : ''}`);
      h.panel((p) => ({ ...p, history: (r.history as { epoch: number; accuracy: number }[]).map((x) => ({ epoch: x.epoch, step: x.epoch, loss: 1 - x.accuracy, accuracy: x.accuracy })) }));
      return true;
    }
    case 'eval_accuracy': {
      if (!u.fed) return false;
      h.preview(s.id, `테스트 ${pct(u.fed.accuracy)}`);
      h.panel((p) => ({ ...p, accuracy: { value: u.fed!.accuracy, on: '테스트', count: (t.px?.test ?? t.px?.data)?.rows.length ?? 0 }, focus: 'chart' }));
      return true;
    }
    case 'vis_clients': {
      h.panel((p) => ({ ...p, focus: 'chart' }));
      if (!u.clients) h.warn(s, "'데이터를 반으로 나누기' 다음에 놓아요.");
      return true;
    }
  }
  return false;
}
