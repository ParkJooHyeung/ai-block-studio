import type { EvalResult, LayerBlock, LayerSpec, ModelConfig, ModelType, StepInfo } from '../types';

/**
 * v0.9.6 캐릭터·화면 반응용 감지 이벤트 세 가지 (발산, 과적합, 편향)와 구조 요약.
 * 기준값은 SIGNAL_THRESHOLDS 한곳에 두고, 문서는 ml-engine/signals-v0.9.6.md.
 */
export type SignalKind = 'diverged' | 'overfit' | 'bias';
export type SignalLevel = 'mild' | 'strong';

export interface Signal {
  kind: SignalKind;
  /** mild = 조금 (캐릭터가 갸웃), strong = 크게 (캐릭터가 놀람) */
  level: SignalLevel;
  /** 감지한 값: diverged = 손실, overfit = 틈(정확도 차이 또는 손실 비), bias = 집단 정확도 차이 */
  value: number;
  /** 넘은 기준값 */
  threshold: number;
  epoch?: number;
  /** bias: 가장 낮은 집단 이름 */
  group?: string;
  /** 학생에게 보여 줄 한 줄 */
  message: string;
}

export const SIGNAL_THRESHOLDS = {
  diverge: {
    /** 손실이 지금까지 가장 낮았던 값의 이 배수를 넘으면 발산 (NaN·Infinity·엔진 diverged 표시는 바로 strong) */
    jumpRatio: 10,
    /** 이 걸음 수부터 배수 기준을 본다 (첫 걸음의 큰 손실은 정상) */
    minEpoch: 2,
  },
  overfit: {
    /** 분류: 훈련 정확도 − 검증(테스트) 정확도 */
    gapMild: 0.1,
    gapStrong: 0.2,
    /** 회귀: 검증 손실 ÷ 훈련 손실 */
    ratioMild: 2,
    ratioStrong: 4,
    /** 학습 중에는 이만큼 연속으로 넘어야 알린다 (한 번 튀는 것은 무시) */
    patience: 3,
    /** 이 에폭부터 본다 */
    minEpoch: 3,
  },
  bias: {
    /** 집단 정확도의 최대 − 최소 */
    gapMild: 0.1,
    gapStrong: 0.2,
    /** 이보다 적은 집단은 계산에서 뺀다 (몇 개로는 정확도가 크게 흔들림) */
    minCount: 3,
  },
} as const;

const T = SIGNAL_THRESHOLDS;
/** 1 − 0.9 = 0.0999… 같은 부동소수 오차로 기준을 놓치지 않게 */
const EPS = 1e-9;

export function divergeSignal(loss: number | undefined, bestLoss: number, epoch?: number, flagged = false): Signal | undefined {
  if (flagged || (loss !== undefined && !Number.isFinite(loss)))
    return { kind: 'diverged', level: 'strong', value: loss ?? Infinity, threshold: T.diverge.jumpRatio, epoch, message: '손실이 폭발했어요(발산). 학습률을 줄여 보세요.' };
  if (loss === undefined || !Number.isFinite(bestLoss) || (epoch ?? 0) < T.diverge.minEpoch) return undefined;
  if (bestLoss > 0 && loss > bestLoss * T.diverge.jumpRatio)
    return { kind: 'diverged', level: 'strong', value: loss, threshold: T.diverge.jumpRatio, epoch, message: '손실이 갑자기 크게 늘었어요. 학습률이 너무 클 수 있어요.' };
  return undefined;
}

/** 분류: train·test 는 정확도(0~1). 회귀: lossTrain·lossTest 로 부른다 */
export function overfitSignal(o: { train?: number; test?: number; lossTrain?: number; lossTest?: number; epoch?: number }): Signal | undefined {
  if (o.train !== undefined && o.test !== undefined) {
    const gap = o.train - o.test;
    if (gap >= T.overfit.gapStrong - EPS) return { kind: 'overfit', level: 'strong', value: gap, threshold: T.overfit.gapStrong, epoch: o.epoch, message: '훈련 데이터는 잘 맞히는데 새 데이터는 많이 틀려요. 외우고 있어요(과적합).' };
    if (gap >= T.overfit.gapMild - EPS) return { kind: 'overfit', level: 'mild', value: gap, threshold: T.overfit.gapMild, epoch: o.epoch, message: '훈련 점수와 새 데이터 점수 사이가 벌어지고 있어요.' };
    return undefined;
  }
  if (o.lossTrain !== undefined && o.lossTest !== undefined && o.lossTrain > 0 && Number.isFinite(o.lossTest)) {
    const r = o.lossTest / o.lossTrain;
    if (r >= T.overfit.ratioStrong - EPS) return { kind: 'overfit', level: 'strong', value: r, threshold: T.overfit.ratioStrong, epoch: o.epoch, message: '새 데이터에서 오차가 훈련보다 훨씬 커요. 외우고 있어요(과적합).' };
    if (r >= T.overfit.ratioMild - EPS) return { kind: 'overfit', level: 'mild', value: r, threshold: T.overfit.ratioMild, epoch: o.epoch, message: '새 데이터에서 오차가 훈련보다 커지고 있어요.' };
  }
  return undefined;
}

/** 집단별 정확도. evaluate(…, { groupBy }) 결과(EvalResult)나 {이름: 정확도} 를 받는다 */
export function biasSignal(src: Pick<EvalResult, 'groups'> | Record<string, number>): Signal | undefined {
  const groups = 'groups' in src && Array.isArray((src as EvalResult).groups)
    ? (src as EvalResult).groups!.filter((g) => g.count >= T.bias.minCount).map((g) => ({ name: g.name, accuracy: g.accuracy }))
    : Object.entries(src as Record<string, number>).map(([name, accuracy]) => ({ name, accuracy }));
  if (groups.length < 2) return undefined;
  const lo = groups.reduce((a, b) => (b.accuracy < a.accuracy ? b : a));
  const gap = Math.max(...groups.map((g) => g.accuracy)) - lo.accuracy;
  if (gap >= T.bias.gapStrong - EPS) return { kind: 'bias', level: 'strong', value: gap, threshold: T.bias.gapStrong, group: lo.name, message: `${lo.name} 집단에서 정확도가 크게 낮아요. 데이터가 한쪽으로 치우쳤을 수 있어요(편향).` };
  if (gap >= T.bias.gapMild - EPS) return { kind: 'bias', level: 'mild', value: gap, threshold: T.bias.gapMild, group: lo.name, message: `${lo.name} 집단에서 정확도가 조금 낮아요.` };
  return undefined;
}

/**
 * 학습 중 onStep 값을 차례로 넣으면, 새로 생긴 이벤트만 돌려준다.
 * 같은 종류·같은 세기는 한 번만 알리고, mild → strong 으로 커지면 다시 알린다.
 */
export class SignalTracker {
  private best = Infinity;
  private overRun = 0;
  private sent = new Map<SignalKind, SignalLevel>();

  push(s: StepInfo): Signal[] {
    const out: Signal[] = [];
    const d = divergeSignal(s.loss, this.best, s.epoch, !!s.diverged);
    if (s.loss !== undefined && Number.isFinite(s.loss)) this.best = Math.min(this.best, s.loss);
    if (d) this.emit(d, out);
    if ((s.epoch ?? 0) >= T.overfit.minEpoch) {
      const o = overfitSignal(s.accuracy !== undefined && s.valAccuracy !== undefined ? { train: s.accuracy, test: s.valAccuracy, epoch: s.epoch } : { lossTrain: s.loss, lossTest: s.valLoss, epoch: s.epoch });
      this.overRun = o ? this.overRun + 1 : 0;
      if (o && this.overRun >= T.overfit.patience) this.emit(o, out);
    }
    return out;
  }

  /** 학습 뒤 평가 값으로 한 번 더 본다 (KNN·트리처럼 한 번에 학습하는 모델) */
  afterEval(o: { train?: number; test?: number; lossTrain?: number; lossTest?: number; groups?: EvalResult['groups'] }): Signal[] {
    const out: Signal[] = [];
    const of = overfitSignal(o);
    if (of) this.emit(of, out);
    if (o.groups) { const b = biasSignal({ groups: o.groups }); if (b) this.emit(b, out); }
    return out;
  }

  reset() {
    this.best = Infinity;
    this.overRun = 0;
    this.sent.clear();
  }

  private emit(sig: Signal, out: Signal[]) {
    const prev = this.sent.get(sig.kind);
    if (prev === sig.level || prev === 'strong') return;
    this.sent.set(sig.kind, sig.level);
    out.push(sig);
  }
}

/** 캐릭터 모양 변화용 구조 요약. 모든 모델이 같은 모양으로 준다 (없는 값은 null, 목록은 빈 배열) */
export interface StructureSummary {
  type: ModelType;
  /** 은닉층(또는 합성곱·잔차 블록 포함 학습되는 층) 수 */
  layers: number;
  /** 완전연결 은닉층의 뉴런 수, 층 순서대로 */
  neurons: number[];
  /** 층마다 활성화 함수 (완전연결·합성곱 순서대로) */
  activations: string[];
  /** 합성곱·잔차 층의 필터 수 */
  filters: number[];
  /** 드롭아웃 비율 목록 */
  dropout: number[];
  k: number | null;
  depth: number | null;
  clusters: number | null;
  /** 순환·트랜스포머 계열 은닉 크기 */
  hidden: number | null;
}

export function describeStructure(type: ModelType, c: ModelConfig, blocks?: LayerBlock[]): StructureSummary {
  const s: StructureSummary = { type, layers: 0, neurons: [], activations: [], filters: [], dropout: [], k: null, depth: null, clusters: null, hidden: null };
  const dense = (l: LayerSpec | { units: number; activation?: string }) => {
    s.layers++;
    s.neurons.push(l.units);
    s.activations.push(l.activation ?? 'relu');
  };
  for (const l of c.layers ?? []) dense(l);
  for (const l of c.headLayers ?? []) dense(l);
  for (const b of c.blocks ?? blocks ?? []) {
    if (b.kind === 'dense') dense(b);
    else if (b.kind === 'conv') { s.layers++; s.filters.push(b.filters); s.activations.push(b.activation ?? 'relu'); }
    else if (b.kind === 'residual') for (let r = 0; r < (b.repeat ?? 1) * 2; r++) { s.layers++; s.filters.push(b.filters); s.activations.push('relu'); }
    else if (b.kind === 'dropout') s.dropout.push(b.rate);
  }
  if (type === 'knn') s.k = c.k ?? 3;
  if (type === 'tree') s.depth = c.maxDepth ?? 3;
  if (type === 'kmeans') s.clusters = c.clusters ?? 3;
  if (type === 'perceptron') { s.layers = 0; s.neurons = [1]; s.activations = ['step']; }
  if (c.hidden !== undefined) s.hidden = c.hidden;
  if (c.depth !== undefined && type !== 'tree') s.layers = Math.max(s.layers, Number(c.depth));
  return s;
}
