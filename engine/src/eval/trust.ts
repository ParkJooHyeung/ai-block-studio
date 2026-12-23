import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { Dataset, EvalResult, PixelDataset, Prediction, TabularDataset } from '../types';

/**
 * v0.9 4단원 N33·N15: 적대적 공격(FGSM), 강조 지도, 순열 특징 중요도.
 * 모델(mlp·cnn)은 GradSource 만 채우면 같은 계산을 쓴다.
 */
export interface GradSource {
  classNames: string[];
  /** 그림이면 크기, 표면 특징 이름 */
  image?: { width: number; height: number; channels: number };
  features?: string[];
  /** 입력 → 확률 */
  probs(xs: ArrayLike<number>[]): Promise<number[][]>;
  /** 입력·정답 → ∂손실/∂입력 */
  grads(xs: ArrayLike<number>[], ys: number[]): Promise<ArrayLike<number>[]>;
}

export interface AttackResult {
  eps: number;
  /** 기울기를 잰 정답 (주지 않으면 모델이 처음 고른 답) */
  label: number;
  original: number[];
  adversarial: number[];
  /** adversarial − original (그림이면 −eps~eps) */
  noise: number[];
  before: Prediction;
  after: Prediction;
  /** 답이 바뀌었나 */
  fooled: boolean;
  width?: number;
  height?: number;
  channels?: number;
}

export interface AttackCurvePoint {
  eps: number;
  accuracy: number;
  /** 원래 맞힌 것 중 틀리게 된 비율 */
  attackSuccess: number;
}

export interface SaliencyResult {
  /** 그림: 픽셀마다(h×w, 채널 중 최댓값) 0~1. 표: 특징마다 0~1 */
  map: number[];
  /** 부호 있는 기울기 (그림은 채널 합, 표는 특징별) */
  signed: number[];
  label: number;
  prediction: Prediction;
  width?: number;
  height?: number;
  features?: string[];
}

export const DEFAULT_EPS = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3];

function toPred(p: number[], names: string[]): Prediction {
  let b = 0;
  for (let k = 1; k < p.length; k++) if (p[k] > p[b]) b = k;
  return { value: b, probs: p, label: names[b] };
}

function checkEps(eps: number) {
  if (!(eps >= 0 && eps <= 1)) throw new EngineError('BAD_CONFIG', '공격 세기(eps)는 0~1 사이여야 해요.');
}

/** x + eps·sign(g), 그림은 0~1 로 자른다 */
function perturb(x: ArrayLike<number>, g: ArrayLike<number>, eps: number, clip: boolean): number[] {
  const out = new Array<number>(x.length);
  for (let i = 0; i < x.length; i++) {
    let v = x[i] + eps * Math.sign(g[i]);
    if (clip) v = Math.min(1, Math.max(0, v));
    out[i] = v;
  }
  return out;
}

/** N33 FGSM 한 장(한 행): 손실이 커지는 쪽으로 모든 입력을 eps 씩 민다 */
export async function fgsmAttack(src: GradSource, x: ArrayLike<number>, opts: { eps?: number; label?: number } = {}): Promise<AttackResult> {
  const eps = opts.eps ?? 0.1;
  checkEps(eps);
  const [p0] = await src.probs([x]);
  const before = toPred(p0, src.classNames);
  const label = opts.label ?? before.value;
  const [g] = await src.grads([x], [label]);
  const adversarial = perturb(x, g, eps, !!src.image);
  const [p1] = await src.probs([adversarial]);
  const after = toPred(p1, src.classNames);
  const original = Array.from(x);
  return {
    eps,
    label,
    original,
    adversarial,
    noise: adversarial.map((v, i) => v - original[i]),
    before,
    after,
    fooled: after.value !== before.value,
    ...(src.image ?? {}),
  };
}

function rowsOf(data: Dataset, who: string): { x: ArrayLike<number>; y: number }[] {
  const d = data as PixelDataset | TabularDataset;
  if (!d || (d.kind !== 'pixels' && d.kind !== 'table') || !Array.isArray(d.rows)) throw new EngineError('BAD_INPUT', `${who}: 표 또는 그림 데이터가 필요해요.`);
  if (!d.rows.length) throw new EngineError('NO_DATA', `${who}: 데이터가 비어 있어요.`);
  return d.rows;
}

function pickRows<T>(rows: T[], n: number, seed: number): T[] {
  if (rows.length <= n) return rows;
  return new Rng(seed).shuffle(rows.slice()).slice(0, n);
}

/** N33 eps 별 정확도 곡선. 기울기는 한 번만 재고(FGSM 방향은 eps 와 무관) eps 마다 다시 예측한다 */
export async function fgsmCurve(src: GradSource, data: Dataset, opts: { eps?: number[]; n?: number; seed?: number } = {}): Promise<AttackCurvePoint[]> {
  const list = opts.eps ?? DEFAULT_EPS;
  list.forEach(checkEps);
  const rows = pickRows(rowsOf(data, '공격 곡선'), opts.n ?? 200, opts.seed ?? 1);
  const xs = rows.map((r) => r.x);
  const ys = rows.map((r) => r.y);
  const p0 = await src.probs(xs);
  const ok0 = p0.map((p, i) => toPred(p, src.classNames).value === ys[i]);
  const gs = await src.grads(xs, ys);
  const out: AttackCurvePoint[] = [];
  for (const eps of list) {
    const adv = eps === 0 ? xs : xs.map((x, i) => perturb(x, gs[i], eps, !!src.image));
    const ps = eps === 0 ? p0 : await src.probs(adv);
    let correct = 0;
    let flipped = 0;
    ps.forEach((p, i) => {
      const right = toPred(p, src.classNames).value === ys[i];
      if (right) correct++;
      else if (ok0[i]) flipped++;
    });
    const was = ok0.filter(Boolean).length;
    out.push({ eps, accuracy: correct / rows.length, attackSuccess: was ? flipped / was : 0 });
  }
  return out;
}

/** N33 보호: FGSM 예제를 만든 데이터 (include 면 원래 데이터 + 공격 예제, 적대적 학습용) */
export async function fgsmDataset<T extends PixelDataset | TabularDataset>(src: GradSource, data: T, opts: { eps?: number; include?: boolean; n?: number; seed?: number } = {}): Promise<T> {
  const eps = opts.eps ?? 0.1;
  checkEps(eps);
  const rows = rowsOf(data, '공격 데이터');
  const pick = pickRows(rows, opts.n ?? rows.length, opts.seed ?? 1);
  const gs = await src.grads(pick.map((r) => r.x), pick.map((r) => r.y));
  const adv = pick.map((r, i) => ({ ...r, x: perturb(r.x, gs[i], eps, !!src.image) }));
  return { ...data, name: `${data.name} + 공격(eps ${eps})`, rows: opts.include ? [...rows, ...adv] : adv, ...('raw' in data ? { raw: undefined } : {}) } as T;
}

/** N15 강조 지도: 입력이 조금 바뀔 때 정답 점수가 얼마나 바뀌나 (|기울기|, 최댓값 1) */
export async function saliency(src: GradSource, x: ArrayLike<number>, opts: { label?: number } = {}): Promise<SaliencyResult> {
  const [p0] = await src.probs([x]);
  const prediction = toPred(p0, src.classNames);
  const label = opts.label ?? prediction.value;
  const [g] = await src.grads([x], [label]);
  let map: number[];
  let signed: number[];
  if (src.image) {
    const { width, height, channels } = src.image;
    map = new Array(width * height).fill(0);
    signed = new Array(width * height).fill(0);
    for (let i = 0; i < width * height; i++)
      for (let c = 0; c < channels; c++) {
        // 손실 기울기의 반대 = 정답 점수를 올리는 쪽
        const v = -g[i * channels + c];
        map[i] = Math.max(map[i], Math.abs(v));
        signed[i] += v;
      }
  } else {
    signed = Array.from(g, (v) => -v);
    map = signed.map(Math.abs);
  }
  const mx = Math.max(...map, 1e-12);
  return {
    map: map.map((v) => v / mx),
    signed,
    label,
    prediction,
    ...(src.image ? { width: src.image.width, height: src.image.height } : { features: src.features }),
  };
}

export interface ImportanceResult {
  metric: 'accuracy' | 'r2';
  baseline: number;
  /** importance = 기준 점수 − 그 특징을 섞은 뒤 점수 (repeats 번 평균). 원래 특징 순서 */
  features: { name: string; importance: number; std: number }[];
}

/**
 * N15 순열 특징 중요도: 특징 한 열을 행끼리 섞으면 점수가 얼마나 떨어지나.
 * evaluate 만 쓰므로 표 데이터를 받는 모든 모델(knn·tree·logistic·mlp …)에 쓸 수 있다.
 */
export async function permutationImportance(model: { evaluate(d: Dataset): Promise<EvalResult> }, data: TabularDataset, opts: { repeats?: number; seed?: number } = {}): Promise<ImportanceResult> {
  if (!data || data.kind !== 'table') throw new EngineError('BAD_INPUT', '특징 중요도: 표 데이터가 필요해요.');
  if (!data.rows.length) throw new EngineError('NO_DATA', '특징 중요도: 데이터가 비어 있어요.');
  const repeats = Math.max(1, Math.min(20, Math.round(opts.repeats ?? 3)));
  const metric = data.task === 'regression' ? 'r2' : 'accuracy';
  const score = (e: EvalResult) => (metric === 'r2' ? e.r2 ?? 0 : e.accuracy ?? 0);
  const base: TabularDataset = { ...data, raw: undefined };
  const baseline = score(await model.evaluate(base));
  const rng = new Rng(opts.seed ?? 7);
  const features = [];
  for (let f = 0; f < data.features.length; f++) {
    const drops: number[] = [];
    for (let r = 0; r < repeats; r++) {
      const col = rng.shuffle(data.rows.map((row) => row.x[f]));
      const shuffled: TabularDataset = { ...base, rows: data.rows.map((row, i) => ({ ...row, x: row.x.map((v, j) => (j === f ? col[i] : v)) })) };
      drops.push(baseline - score(await model.evaluate(shuffled)));
    }
    const m = drops.reduce((a, b) => a + b, 0) / repeats;
    const sd = Math.sqrt(drops.reduce((a, b) => a + (b - m) ** 2, 0) / repeats);
    features.push({ name: data.features[f], importance: m, std: sd });
  }
  return { metric, baseline, features };
}
