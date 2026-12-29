import { BLOCK_MAP } from '../blocks/catalog';
import { BUILTIN_ACTIVITIES } from './builtin';
import type { ActivityDef, BlockNode } from './schema';

/** 콘텐츠 담당 JSON: src/activities/content/H1.json … (있으면 같은 id 의 임시 정의를 덮어쓴다) */
const contentFiles = import.meta.glob('./content/*.json', { eager: true, import: 'default' }) as Record<string, Partial<ActivityDef>>;

function validNodes(nodes: unknown): nodes is BlockNode[] {
  if (!Array.isArray(nodes) || !nodes.length) return false;
  const ok = (n: BlockNode): boolean => !!BLOCK_MAP[n.type] && Object.values(n.inputs ?? {}).every((c) => c.every(ok));
  return (nodes as BlockNode[]).every(ok);
}

function merge(base: ActivityDef | undefined, c: Partial<ActivityDef>): ActivityDef {
  const toolbox = (c.toolbox ?? []).filter((t) => BLOCK_MAP[t]);
  const unknown = (c.toolbox ?? []).filter((t) => !BLOCK_MAP[t]);
  if (unknown.length) console.warn(`[활동 ${c.id}] 블록 사전에 없는 type:`, unknown);
  return {
    ...(base as ActivityDef),
    ...c,
    toolbox: toolbox.length ? toolbox : base?.toolbox ?? [],
    startBlocks: validNodes(c.startBlocks) ? c.startBlocks : base?.startBlocks ?? [{ type: 'flow_start' }],
    solution: validNodes(c.solution) ? c.solution : base?.solution,
    steps: c.steps?.length ? c.steps : base?.steps ?? [],
    lane: c.lane ?? (c.branch ? (c.branch === 'language' ? 'language' : 'vision') : base?.lane),
  } as ActivityDef;
}

const byId = new Map(BUILTIN_ACTIVITIES.map((a) => [a.id, a]));
for (const c of Object.values(contentFiles)) {
  if (c?.id) byId.set(c.id, merge(byId.get(c.id), c));
}

export const ACTIVITIES: ActivityDef[] = [...byId.values()].sort((a, b) => a.id[0].localeCompare(b.id[0]) || Number(a.id.slice(1)) - Number(b.id.slice(1)));
export type Tier = 'basic' | 'advanced' | 'challenge';
export const TIER_NAMES: Record<Tier, string> = { basic: '기초', advanced: '심화', challenge: '도전' };

/** 기획서의 단원 × 단계 지도. 정의가 있는 활동만 열 수 있고, 나머지는 '준비 중' */
export const ALL_TITLES: { id: string; unit: number; tier: Tier; title: string }[] = [
  { id: 'H1', unit: 1, tier: 'basic', title: '블록 작업대와 데이터' }, { id: 'H2', unit: 1, tier: 'basic', title: '가까운 이웃과 결정 경계' },
  { id: 'H3', unit: 1, tier: 'basic', title: '결정트리와 모델 채점' }, { id: 'H10', unit: 1, tier: 'basic', title: '비슷한 것끼리' },
  { id: 'H13', unit: 1, tier: 'advanced', title: '특징 스케일링' }, { id: 'H14', unit: 1, tier: 'advanced', title: '교차검증과 값 찾기' },
  { id: 'H22', unit: 1, tier: 'challenge', title: '반 안 미니 대회' },
  { id: 'H4', unit: 2, tier: 'basic', title: '손실의 산 내려가기' }, { id: 'H5', unit: 2, tier: 'basic', title: '퍼셉트론 스위치' },
  { id: 'H15', unit: 2, tier: 'advanced', title: '로지스틱 회귀와 확률' }, { id: 'H16', unit: 2, tier: 'advanced', title: '옵티마이저 경주' },
  { id: 'H6', unit: 3, tier: 'basic', title: '신경망 놀이터' }, { id: 'H7', unit: 3, tier: 'basic', title: '외우기 vs 이해하기' },
  { id: 'H9', unit: 3, tier: 'basic', title: '전이학습 이미지 분류' },
  { id: 'H8', unit: 3, tier: 'advanced', title: 'CNN 들여다보기' }, { id: 'H17', unit: 3, tier: 'advanced', title: '역전파 한 걸음씩' },
  { id: 'H18', unit: 3, tier: 'advanced', title: '데이터 증강과 드롭아웃' }, { id: 'H19', unit: 3, tier: 'advanced', title: '문장 감정 분류' },
  { id: 'H21', unit: 3, tier: 'challenge', title: '오토인코더로 숫자 만들기' },
  { id: 'H11', unit: 4, tier: 'basic', title: '편향을 숫자로' }, { id: 'H23', unit: 4, tier: 'basic', title: '눈에 안 보이는 공격' },
  { id: 'H20', unit: 4, tier: 'advanced', title: 'AI는 왜 그렇게 판단했나' }, { id: 'H24', unit: 4, tier: 'advanced', title: '개인정보를 지키는 학습' },
  { id: 'H25', unit: 5, tier: 'basic', title: '슬롯머신 고르기' }, { id: 'H26', unit: 5, tier: 'basic', title: '미로 탈출' },
  { id: 'H27', unit: 5, tier: 'advanced', title: '막대 세우기' }, { id: 'H28', unit: 5, tier: 'advanced', title: '보상을 잘못 주면' },
  { id: 'H29', unit: 5, tier: 'challenge', title: '틱택토 자기 대전' },
  { id: 'H30', unit: 6, tier: 'basic', title: '창으로 자르기와 기준선' }, { id: 'H31', unit: 6, tier: 'basic', title: '계절을 타는 매점 판매' },
  { id: 'H32', unit: 6, tier: 'advanced', title: 'LSTM으로 다음 주 예측' }, { id: 'H33', unit: 6, tier: 'advanced', title: '이상한 날 찾기' },
  { id: 'H34', unit: 7, tier: 'basic', title: '취향이 비슷한 친구 찾기' }, { id: 'H35', unit: 7, tier: 'basic', title: '취향 지도' },
  { id: 'H36', unit: 7, tier: 'advanced', title: '처음 온 사람' }, { id: 'H37', unit: 7, tier: 'advanced', title: '필터 버블과 다양성' },
  { id: 'H38', unit: 8, tier: 'basic', title: '라벨이 엇갈릴 때' }, { id: 'H40', unit: 8, tier: 'basic', title: '지저분한 데이터 고치기' },
  { id: 'H39', unit: 8, tier: 'advanced', title: '똑똑하게 라벨 붙이기' }, { id: 'H41', unit: 8, tier: 'advanced', title: '데이터 카드 쓰기' },
  { id: 'H42', unit: 9, tier: 'basic', title: '문제와 평가 기준 정하기' }, { id: 'H43', unit: 9, tier: 'advanced', title: '모델 비교 실험 설계' },
  { id: 'H12', unit: 9, tier: 'challenge', title: '데이터 과학 프로젝트' }, { id: 'H44', unit: 9, tier: 'challenge', title: '발표와 데모 모드' },
];

/** 활동의 단계: 활동 JSON 의 tier 가 있으면 그것, 없으면 지도 */
export function tierOf(id: string): Tier {
  return getActivity(id)?.tier ?? ALL_TITLES.find((t) => t.id === id)?.tier ?? 'basic';
}

/** 단계 잠금: 기초는 늘 열림. 심화는 그 단원의 (만들어진) 기초를 모두 끝내면, 도전은 심화를 모두 끝내면 열린다 */
export function isUnlocked(id: string, completed: Set<string>, teacherMode: boolean): boolean {
  if (teacherMode) return true;
  if (id.startsWith('T')) return trackUnlocked(completed);
  const t = ALL_TITLES.find((x) => x.id === id);
  if (!t || t.tier === 'basic') return true;
  const order: Tier[] = ['basic', 'advanced', 'challenge'];
  const prev = order.slice(0, order.indexOf(t.tier));
  return ALL_TITLES.filter((x) => x.unit === t.unit && prev.includes(x.tier) && getActivity(x.id)).every((x) => completed.has(x.id));
}
export const UNIT_NAMES = ['', '데이터와 머신러닝', '학습의 원리', '딥러닝', '책임 있는 AI', '강화학습', '시계열 예측과 이상 탐지', '추천 시스템', '데이터 수집과 라벨링', '나만의 AI 프로젝트'];
/** 단계 지도에 보이는 단원 순서 */
export const UNIT_ORDER = [1, 2, 3, 4, 5, 6, 7, 8, 9];

// ---------- 중학교 (기획서 12월 29일 확정: 4단원 16개, 45분) ----------
export const MIDDLE_UNIT_NAMES = ['', '데이터와 분류', '예측과 오차', '신경망과 이미지', 'AI와 사회'];
export const MIDDLE_TITLES: { id: string; unit: number; title: string }[] = [
  { id: 'M1', unit: 1, title: '데이터 표와 특징' }, { id: 'M2', unit: 1, title: '가까운 이웃 찾기' }, { id: 'M3', unit: 1, title: '스무고개 트리' }, { id: 'M4', unit: 1, title: '모델 채점하기' },
  { id: 'M5', unit: 2, title: '직선으로 예측하기' }, { id: 'M6', unit: 2, title: '오차 언덕 내려가기' }, { id: 'M7', unit: 2, title: '비슷한 것끼리 모으기' }, { id: 'M8', unit: 2, title: '우리 반 예측 미니 프로젝트' },
  { id: 'M9', unit: 3, title: '뉴런 스위치' }, { id: 'M10', unit: 3, title: '층을 쌓으면' }, { id: 'M11', unit: 3, title: '웹캠 분류기' }, { id: 'M12', unit: 3, title: '그림 속 무늬 찾기' },
  { id: 'M13', unit: 4, title: '치우친 데이터' }, { id: 'M14', unit: 4, title: 'AI는 그림을 어떻게 만들까' }, { id: 'M15', unit: 4, title: '챗봇은 다음 말을 어떻게 고를까' }, { id: 'M16', unit: 4, title: '우리 학교 문제 해결 프로젝트' },
];

// ---------- 초등 (기획서 12월 29일 확정: 5~6학년, 3단원 12개, 40분) ----------
export const ELEM_UNIT_NAMES = ['', '컴퓨터는 어떻게 배울까', '예측하고 고르는 AI', 'AI와 함께 살기'];
export const ELEM_TITLES: { id: string; unit: number; title: string; emoji: string }[] = [
  { id: 'E1', unit: 1, title: '과일 카드 나누기', emoji: '🍎' }, { id: 'E2', unit: 1, title: '내가 그린 모양 맞히기', emoji: '✏️' }, { id: 'E3', unit: 1, title: '예시를 더 주면?', emoji: '🎒' }, { id: 'E4', unit: 1, title: '헷갈린 그림 모아 보기', emoji: '🔍' },
  { id: 'E5', unit: 2, title: '아이스크림 판매 예측', emoji: '🍦' }, { id: 'E6', unit: 2, title: '스무고개 로봇', emoji: '🐶' }, { id: 'E7', unit: 2, title: '미로 로봇', emoji: '🧭' }, { id: 'E8', unit: 2, title: '손뼉·휘파람 구별', emoji: '👏' },
  { id: 'E9', unit: 3, title: '한쪽만 배운 로봇', emoji: '🍏' }, { id: 'E10', unit: 3, title: '진짜일까 AI가 만들었을까', emoji: '🎨' }, { id: 'E11', unit: 3, title: '내 정보 지키기', emoji: '🔒' }, { id: 'E12', unit: 3, title: '우리 반 분류기', emoji: '🏆' },
];

export function getActivity(id: string) {
  return ACTIVITIES.find((a) => a.id === id);
}

// ---------- 모델 역사 트랙 (기획서 T1~T15) ----------
export interface TrackItem { id: string; model: string; year: number; lane: 'vision' | 'language' | 'both' | 'generation' | 'llm' | 'mvision' | 'speech'; idea: string; priority: 1 | 2 | 3; era?: 'modern'; demo?: boolean }
export const HISTORY_TRACK: TrackItem[] = [
  { id: 'T9', model: 'RNN', year: 1990, lane: 'language', idea: '순서가 있는 데이터를 은닉 상태에 쌓아 가며 읽는다', priority: 1 },
  { id: 'T10', model: 'LSTM', year: 1997, lane: 'language', idea: '게이트가 무엇을 기억하고 잊을지 정해 먼 앞내용까지 기억한다', priority: 1 },
  { id: 'T1', model: 'LeNet', year: 1998, lane: 'vision', idea: '합성곱·풀링으로 위치가 바뀌어도 같은 무늬를 찾는다', priority: 1 },
  { id: 'T2', model: 'AlexNet', year: 2012, lane: 'vision', idea: '더 깊은 망 + ReLU + 드롭아웃 + GPU가 이미지 인식을 바꿨다', priority: 2 },
  { id: 'T5', model: '창 훑기·IoU', year: 2013, lane: 'vision', idea: '분류기로 창을 옮겨 가며 물체 위치를 찾고 겹친 정도를 잰다', priority: 1 },
  { id: 'T11', model: 'Word2Vec', year: 2013, lane: 'language', idea: '뜻이 비슷한 단어를 가까운 점으로 바꾼다', priority: 2 },
  { id: 'T6', model: 'R-CNN', year: 2014, lane: 'vision', idea: '후보 영역을 먼저 뽑고 각각 분류한다. 정확하지만 느리다', priority: 3 },
  { id: 'T12', model: '어텐션', year: 2014, lane: 'language', idea: '번역할 때 입력의 어느 부분을 볼지 매번 고른다', priority: 2 },
  { id: 'T3', model: 'ResNet', year: 2015, lane: 'vision', idea: '지름길 연결로 아주 깊은 망도 학습된다', priority: 1 },
  { id: 'T7', model: 'YOLO', year: 2015, lane: 'vision', idea: '격자로 나눠 한 번에 모든 상자를 예측해 실시간으로 찾는다', priority: 1 },
  { id: 'T8', model: 'U-Net', year: 2015, lane: 'vision', idea: '상자가 아니라 픽셀 하나하나를 분류한다', priority: 3 },
  { id: 'T13', model: '트랜스포머', year: 2017, lane: 'language', idea: '순환 없이 셀프 어텐션으로 문장 전체를 한 번에 본다', priority: 2 },
  { id: 'T14', model: 'BERT·GPT', year: 2018, lane: 'language', idea: '큰 말뭉치로 미리 학습하고 작업에 맞게 조금 더 학습한다', priority: 3 },
  { id: 'T4', model: 'ViT', year: 2020, lane: 'vision', idea: '이미지를 패치로 잘라 단어처럼 트랜스포머에 넣는다', priority: 3 },
  { id: 'T15', model: 'CLIP', year: 2021, lane: 'both', idea: '사진과 문장을 같은 공간에 놓아 문장으로 사진을 찾는다', priority: 3 },
  // ---------- 현대 모델 트랙 (기획서 T16~T36) ----------
  { id: 'T16', model: 'VAE', year: 2013, lane: 'generation', era: 'modern', idea: '그림을 지도 위의 점으로 줄였다가 다시 그린다', priority: 2 },
  { id: 'T17', model: 'GAN', year: 2014, lane: 'generation', era: 'modern', idea: '위조범(생성자)과 감별사(판별자)가 경쟁하며 배운다', priority: 2 },
  { id: 'T18', model: '디퓨전', year: 2020, lane: 'generation', era: 'modern', idea: '노이즈를 한 단계씩 되돌려 그림을 만든다', priority: 2 },
  { id: 'T19', model: '텍스트→이미지', year: 2022, lane: 'generation', era: 'modern', idea: '조건(“3을 그려 줘”)을 받아 원하는 그림을 만든다', priority: 2 },
  { id: 'T20', model: '흐름 매칭', year: 2022, lane: 'generation', era: 'modern', idea: '잡음에서 그림까지 곧은 길로 몇 걸음 만에 옮긴다', priority: 3 },
  { id: 'T21', model: '영상 생성', year: 2024, lane: 'generation', era: 'modern', idea: '시간까지 패치로 잘라 프레임을 함께 만든다', priority: 3 },
  { id: 'T22', model: 'BPE 토큰화', year: 2019, lane: 'llm', era: 'modern', idea: '자주 붙어 나오는 글자 조각을 합쳐 토큰 사전을 만든다', priority: 2 },
  { id: 'T23', model: '규모의 법칙', year: 2020, lane: 'llm', era: 'modern', idea: '모델을 키울수록 손실이 일정한 비율로 줄어든다', priority: 2 },
  { id: 'T28', model: 'RAG', year: 2020, lane: 'llm', era: 'modern', idea: '먼저 관련 문단을 찾아보고 그 근거로 답한다', priority: 3 },
  { id: 'T24', model: 'LoRA', year: 2021, lane: 'llm', era: 'modern', idea: '큰 모델은 얼리고 작은 어댑터만 학습한다', priority: 2 },
  { id: 'T25', model: 'RLHF·DPO', year: 2022, lane: 'llm', era: 'modern', idea: '사람이 고른 답 쪽으로 모델을 기운다', priority: 2 },
  { id: 'T26', model: '전문가 혼합', year: 2023, lane: 'llm', era: 'modern', idea: '전문가 여럿 중 몇 명만 골라 써서 크지만 가볍다', priority: 2 },
  { id: 'T30', model: '상태공간 모델', year: 2023, lane: 'llm', era: 'modern', idea: '긴 순서를 일정한 크기의 상태로 가볍게 읽는다', priority: 3 },
  { id: 'T27', model: '추론 모델', year: 2024, lane: 'llm', era: 'modern', idea: '바로 답하지 않고 풀이를 쓰고 답한다', priority: 2 },
  { id: 'T31', model: '작은 LLM', year: 2024, lane: 'llm', era: 'modern', idea: '공개된 작은 언어 모델을 브라우저에서 직접 돌린다', priority: 3, demo: true },
  { id: 'T32', model: '자기지도 학습', year: 2020, lane: 'mvision', era: 'modern', idea: '이름표 없이 같은 그림의 두 변형을 가깝게 배운다', priority: 2 },
  { id: 'T33', model: 'DETR', year: 2020, lane: 'mvision', era: 'modern', idea: '쿼리마다 물체 하나씩, NMS 없이 찾는다', priority: 3 },
  { id: 'T29', model: '양자화', year: 2022, lane: 'mvision', era: 'modern', idea: '가중치 숫자를 줄여 작고 빠르게 만든다', priority: 2 },
  { id: 'T34', model: '무엇이든 분할', year: 2023, lane: 'mvision', era: 'modern', idea: '점 하나만 찍어도 물체를 잘라 낸다', priority: 3 },
  { id: 'T35', model: '이미지 설명 VLM', year: 2023, lane: 'mvision', era: 'modern', idea: '그림을 보고 문장으로 설명한다', priority: 3 },
  { id: 'T36', model: '음성 인식', year: 2022, lane: 'speech', era: 'modern', idea: '소리를 그림(멜 스펙트로그램)으로 바꾸고 글로 옮긴다', priority: 3 },
];

/** 트랙은 기초 단계의 퍼셉트론(H5)과 신경망 놀이터(H6)를 끝내면 열린다 */
export const TRACK_PREREQ = ['H5', 'H6'];
export function trackUnlocked(completed: Set<string>) {
  return TRACK_PREREQ.every((id) => !getActivity(id) || completed.has(id));
}
