/** 도전 카드 채점기 (F11). 엔진 담당의 gradeChallenge 와 같은 카드 모양을 쓴다 */
import type { StepInfo } from '../engine/types';
import type { ChallengeCard, ChallengeGoal } from '../activities/schema';

export interface GoalResult { goal: ChallengeGoal; actual?: number; passed: boolean; message: string }
export interface GradeResult { passed: boolean; results: GoalResult[] }

export const METRIC_NAMES: Record<string, string> = {
  testAccuracy: '테스트 정확도', trainAccuracy: '훈련 정확도', valAccuracy: '검증 정확도', testMse: '테스트 평균제곱오차',
  loss: '마지막 손실', valLoss: '마지막 검증 손실', minValLoss: '가장 낮은 검증 손실', valLossRise: '검증 손실이 다시 오른 정도',
  epochMs: '에폭당 시간(ms)', pairSimilarity: '두 낱말의 비슷한 정도', charAccuracy: '글자 정확도', vocabSize: '토큰 사전 크기', avgTokens: '문장당 평균 토큰 수',
  modesCovered: '찾아간 덩어리 수', sampleError: '생성 점 오차', params: '매개변수 수', reconError: '복원 오차', condAccuracy: '원하는 숫자를 그린 비율',
  styleRate: '존댓말 비율', trainableRatio: '학습하는 파라미터 비율', preferenceWin: '고른 말투 비율', activeRatio: '글자마다 쓰는 파라미터 비율',
  coverageError: '덮임 오차', sampleSteps: '생성 걸음 수', retrievalAccuracy: '문장으로 찾기 정확도', zeroShotAccuracy: '제로샷 정확도', patchCount: '시공간 패치 수', motionScore: '움직임 일관성',
  hitAtK: '상위 K 안에 정답 문단이 든 비율', topK: '찾는 문단 수 K', msPerSeq: '문장당 계산 시간(ms)', captionAccuracy: '설명 문장 정확도', kindAccuracy: '도형 종류 정확도', pixelAccuracy: '픽셀 정확도',
  tokensPerSec: '초당 토큰 수', firstTokenMs: '첫 토큰 시간(ms)', encodeMs: '그림 읽기 시간(ms)', decodeMs: '마스크 시간(ms)',
  groupGap: '집단 사이 정확도 차이', groupAccuracyMin: '가장 낮은 집단 정확도', attackedAccuracy: '공격 뒤 정확도', cleanAccuracy: '점을 지운 그림 정확도', dpNoise: '개인정보 보호 노이즈',
  totalReward: '총 보상', bestArmRate: '가장 좋은 머신을 고른 비율', regret: '후회(놓친 보상)', successRate: '성공 비율', avgSteps: '평균 걸음 수', episodes: '학습 판 수', avgReturn: '평균 버틴 걸음', goalRate: '출구 도착 비율', coinsPerRun: '한 판 동전 수', coinReward: '동전 보상', lossRate: '진 비율', winRate: '이긴 비율', drawRate: '비긴 비율', games: '자기 대전 판 수',
  mae: '평균 절대 오차', rmse: 'RMSE', hitAt5: '상위 5개 적중률', genreDiversity: '장르 다양성', catalogCoverage: '추천된 책 비율', kappa: '라벨 일치도(카파)', dataIssues: '데이터 문제 수', rowCount: '행 수', labelsUsed: '쓴 라벨 수', labelNoise: '라벨 잡음 비율', coverage: '예측 구간 적중률', horizon: '예측 일수', f1: 'F1', cvAccuracy: '교차검증 정확도', cvStd: '교차검증 흔들림', recordsCount: '결과 표 행 수', filterSum: '필터 숫자 합', filterCenterMax: '가운데가 가장 큰 필터',
  precision: '정밀도', recall: '재현율', modelKB: '모델 크기(KB)', probeAccuracy: '선형 평가 정확도', shiftedAccuracy: '밀린 그림 정확도', meanIoU: '평균 IoU',
  steps: '학습 걸음 수', stepsToLoss: '목표 손실까지 걸음 수', blocks: '블록 수', diverged: '발산 여부', inertia: '군집 거리합',
};
const isRate = (m: string) => /Accuracy$|Rate$|Ratio$|Win$|^precision$|^recall$|^hitAtK$/.test(m);
const fmt = (m: string, v: number) => (isRate(m) ? `${(v * 100).toFixed(1)}%` : m === 'diverged' ? (v ? '발산함' : '발산 안 함') : Number.isInteger(v) ? String(v) : v.toFixed(3));

export function goalText(g: ChallengeGoal) {
  if (g.metric === 'diverged') return g.value <= 0 ? '발산하지 않기' : '발산시켜 보기';
  const name = g.metric === 'stepsToLoss' ? `손실 ${g.threshold}까지 걸음 수` : METRIC_NAMES[g.metric] ?? g.metric;
  const op = { '<': '보다 작게', '<=': ' 이하', '>': '보다 크게', '>=': ' 이상' }[g.op];
  return `${name} ${fmt(g.metric, g.value)}${op}`;
}

export function grade(card: ChallengeCard, metrics: Record<string, number>, history: StepInfo[], usedBlocks: string[]): GradeResult {
  const results: GoalResult[] = card.goals.map((g) => {
    let actual = metrics[g.metric];
    if (g.metric === 'stepsToLoss') {
      const i = history.findIndex((h) => h.loss !== undefined && h.loss <= (g.threshold ?? 0));
      actual = i < 0 ? Infinity : history[i].epoch ?? i + 1;
    }
    if (actual === undefined || Number.isNaN(actual)) {
      const hint = /Accuracy$/.test(g.metric) ? (g.metric === 'testAccuracy' ? " (데이터를 '테스트용'으로 나누고 모델을 학습해야 잴 수 있어요)" : g.metric === 'valAccuracy' ? " (데이터를 '검증용'으로 나눠야 잴 수 있어요)" : '') : '';
      return { goal: g, passed: false, message: `${METRIC_NAMES[g.metric] ?? g.metric}을(를) 아직 잴 수 없어요${hint}` };
    }
    const passed = g.op === '<' ? actual < g.value : g.op === '<=' ? actual <= g.value : g.op === '>' ? actual > g.value : actual >= g.value;
    return { goal: g, actual, passed, message: `${goalText(g)} → 지금 ${actual === Infinity ? '도달 못 함' : fmt(g.metric, actual)}` };
  });
  const c = card.constraints;
  for (const b of c?.requireBlocks ?? []) {
    const ok = usedBlocks.includes(b);
    results.push({ goal: { metric: 'require', op: '>=', value: 1 }, passed: ok, message: ok ? `필수 블록 사용함` : `꼭 써야 하는 블록이 빠졌어요 (${b})` });
  }
  for (const b of c?.forbidBlocks ?? []) {
    const bad = usedBlocks.includes(b);
    results.push({ goal: { metric: 'forbid', op: '<=', value: 0 }, passed: !bad, message: bad ? `이 도전에서는 쓰면 안 되는 블록이 있어요 (${b})` : '금지 블록 안 씀' });
  }
  // 8단원: 진짜 라벨은 현실에서 모르니, 라벨 고르기 도전에서 '진짜' 라벨로 학습하면 실패
  if (c?.requireBlocks?.includes('label_use') && metrics.usedTruthLabels) {
    results.push({ goal: { metric: 'usedTruthLabels', op: '<=', value: 0 }, passed: false, message: "'진짜' 라벨로 학습하면 안 돼요. 현실에서는 진짜 라벨을 모르니까요." });
  }
  return { passed: results.every((r) => r.passed), results };
}
