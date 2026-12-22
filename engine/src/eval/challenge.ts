import type { EvalResult, StepInfo } from '../types';

/**
 * 도전 카드 채점기 (F11). 엔진 결과만으로 판정하는 순수 함수.
 * 화면은 실행이 끝난 뒤 collectMetrics 로 지표를 모으고 gradeChallenge 로 카드를 채점한다.
 */
export type MetricName =
  | 'testAccuracy' | 'trainAccuracy' | 'valAccuracy' | 'testMse'
  | 'loss' | 'valLoss' | 'minValLoss' | 'valLossRise'
  | 'steps' | 'stepsToLoss' | 'blocks' | 'diverged' | 'inertia';

export interface ChallengeGoal {
  metric: MetricName;
  op: '<' | '<=' | '>' | '>=';
  value: number;
  /** stepsToLoss 전용: 이 손실 아래로 처음 내려간 걸음 수를 잰다 */
  threshold?: number;
  /** 화면에 보일 목표 설명 (없으면 엔진이 만든다) */
  label?: string;
}

export interface ChallengeCard {
  id: string;
  title?: string;
  goals: ChallengeGoal[];
  /** 블록 조건. 화면이 RunRecord.blockTypes 를 넘기면 채점기가 함께 확인한다 */
  constraints?: { requireBlocks?: string[]; forbidBlocks?: string[] };
}

export interface GoalResult {
  goal: ChallengeGoal;
  /** 잰 값. 잴 수 없으면 null (예: 평가 블록을 안 씀) */
  actual: number | null;
  passed: boolean;
  /** 학생에게 보일 한국어 문장 */
  message: string;
}

export interface BlockCheck {
  block: string;
  rule: 'require' | 'forbid';
  passed: boolean;
  message: string;
}

export interface ChallengeResult {
  id: string;
  passed: boolean;
  results: GoalResult[];
  /** constraints 확인 결과. blockTypes 를 넘기지 않으면 빈 배열 (화면이 따로 확인) */
  blocks: BlockCheck[];
}

export interface RunRecord {
  /** 학습 중 onStep 으로 받은 StepInfo 전부 (순서대로) */
  history: StepInfo[];
  train?: EvalResult;
  val?: EvalResult;
  test?: EvalResult;
  /** 작업대에 놓인 블록 수 (시작 블록 제외 여부는 화면이 정한다) */
  blocks?: number;
  /** 실행한 블록 종류 목록 (constraints 확인용) */
  blockTypes?: string[];
  /** 학습한 모델 종류. 'kmeans' 면 마지막 손실이 inertia 가 된다 */
  modelType?: string;
}

export type Metrics = Partial<Record<MetricName, number>> & { lossHistory?: number[]; blockTypes?: string[] };

/** 실행 기록 → 지표 표. 없는 지표는 빠진다 */
export function collectMetrics(run: RunRecord): Metrics & { lossHistory: number[] } {
  const h = run.history ?? [];
  const m: Metrics & { lossHistory: number[] } = {
    lossHistory: h.map((s) => s.loss).filter((v): v is number => v !== undefined),
  };
  const last = h[h.length - 1];
  if (run.test?.accuracy !== undefined) m.testAccuracy = run.test.accuracy;
  if (run.test?.mse !== undefined) m.testMse = run.test.mse;
  if (run.val?.accuracy !== undefined) m.valAccuracy = run.val.accuracy;
  else if (last?.valAccuracy !== undefined) m.valAccuracy = last.valAccuracy;
  if (run.train?.accuracy !== undefined) m.trainAccuracy = run.train.accuracy;
  else if (last?.accuracy !== undefined) m.trainAccuracy = last.accuracy;
  if (last?.loss !== undefined) m.loss = last.loss;
  const vl = h.map((s) => s.valLoss).filter((v): v is number => v !== undefined);
  if (vl.length) {
    m.valLoss = vl[vl.length - 1];
    m.minValLoss = Math.min(...vl);
    m.valLossRise = m.valLoss - m.minValLoss;
  }
  m.steps = h.length;
  m.diverged = h.some((s) => s.diverged) ? 1 : 0;
  if (run.blocks !== undefined) m.blocks = run.blocks;
  if (run.blockTypes) m.blockTypes = run.blockTypes.slice();
  const evalInertia = (run.train as { inertia?: number } | undefined)?.inertia;
  if (evalInertia !== undefined) m.inertia = evalInertia;
  else if (run.modelType === 'kmeans' && last?.loss !== undefined) m.inertia = last.loss;
  return m;
}

const NAMES: Record<MetricName, string> = {
  testAccuracy: '테스트 정확도',
  trainAccuracy: '훈련 정확도',
  valAccuracy: '검증 정확도',
  testMse: '테스트 평균제곱오차',
  loss: '마지막 손실',
  valLoss: '마지막 검증 손실',
  minValLoss: '가장 낮았던 검증 손실',
  valLossRise: '검증 손실이 최저점에서 다시 오른 양',
  steps: '학습 걸음 수',
  stepsToLoss: '손실이 목표 아래로 내려가기까지 걸음 수',
  blocks: '블록 수',
  diverged: '발산 여부',
  inertia: '관성(군집 내 제곱합)',
};
const OPS: Record<ChallengeGoal['op'], string> = { '<': '보다 작게', '<=': ' 이하로', '>': '보다 크게', '>=': ' 이상으로' };
const isPct = (m: MetricName) => m.endsWith('Accuracy');
const fmt = (m: MetricName, v: number) =>
  isPct(m) ? `${+(v * 100).toFixed(1)}%` : Number.isInteger(v) ? String(v) : String(+v.toFixed(4));

export function describeGoal(g: ChallengeGoal) {
  if (g.label) return g.label;
  if (g.metric === 'diverged') return g.value === 0 ? '발산하지 않게' : '발산시키기';
  if (g.metric === 'stepsToLoss') return `손실을 ${g.threshold} 아래로 ${g.value}걸음${g.op === '<' ? ' 미만' : ' 안'}에`;
  return `${NAMES[g.metric]} ${fmt(g.metric, g.value)}${OPS[g.op]}`;
}

/** 카드 채점. metrics 는 collectMetrics 결과 (stepsToLoss 계산에 lossHistory 를 쓴다) */
export function gradeChallenge(card: ChallengeCard, metrics: Metrics): ChallengeResult {
  const results = card.goals.map((g): GoalResult => {
    let actual: number | null = metrics[g.metric] ?? null;
    if (g.metric === 'stepsToLoss') {
      const lh = metrics.lossHistory ?? [];
      const i = lh.findIndex((l) => l < (g.threshold ?? 0));
      actual = lh.length ? (i >= 0 ? i + 1 : Infinity) : null;
    }
    const want = describeGoal(g);
    if (actual === null)
      return { goal: g, actual, passed: false, message: `${want}: 아직 잴 수 없어요. ${hint(g.metric)}` };
    const passed =
      g.op === '<' ? actual < g.value : g.op === '<=' ? actual <= g.value : g.op === '>' ? actual > g.value : actual >= g.value;
    const shown =
      g.metric === 'stepsToLoss' && actual === Infinity ? '목표 손실에 닿지 못함' : g.metric === 'diverged' ? (actual ? '발산함' : '발산 안 함') : `지금 ${fmt(g.metric, actual)}`;
    return { goal: g, actual: Number.isFinite(actual) ? actual : null, passed, message: `${passed ? '✔' : '✘'} ${want} (${shown})` };
  });
  const blocks: BlockCheck[] = [];
  const used = metrics.blockTypes;
  if (card.constraints && used) {
    for (const b of card.constraints.requireBlocks ?? [])
      blocks.push({ block: b, rule: 'require', passed: used.includes(b), message: used.includes(b) ? `✔ '${b}' 블록 사용` : `✘ '${b}' 블록을 꼭 써야 해요` });
    for (const b of card.constraints.forbidBlocks ?? [])
      blocks.push({ block: b, rule: 'forbid', passed: !used.includes(b), message: used.includes(b) ? `✘ '${b}' 블록은 쓰지 않아야 해요` : `✔ '${b}' 블록 안 씀` });
  }
  return { id: card.id, passed: results.every((r) => r.passed) && blocks.every((b) => b.passed), results, blocks };
}

function hint(m: MetricName) {
  if (m.startsWith('test')) return '테스트 데이터로 평가하는 블록을 넣어 보세요.';
  if (m.startsWith('val') || m === 'minValLoss') return '검증 데이터를 나누고 학습할 때 함께 넣어 보세요.';
  if (m === 'blocks') return '블록 수는 화면에서 세어 넘겨야 해요.';
  return '학습을 먼저 실행해 보세요.';
}
