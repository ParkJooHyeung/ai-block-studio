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
  { id: 'H11', unit: 4, tier: 'advanced', title: '편향을 숫자로' }, { id: 'H20', unit: 4, tier: 'advanced', title: 'AI는 왜 그렇게 판단했나' },
  { id: 'H12', unit: 4, tier: 'challenge', title: '데이터 과학 프로젝트' },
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
export const UNIT_NAMES = ['', '데이터와 머신러닝', '학습의 원리', '딥러닝', '책임 있는 AI와 프로젝트'];

export function getActivity(id: string) {
  return ACTIVITIES.find((a) => a.id === id);
}

// ---------- 모델 역사 트랙 (기획서 T1~T15) ----------
export interface TrackItem { id: string; model: string; year: number; lane: 'vision' | 'language' | 'both'; idea: string; priority: 1 | 2 | 3 }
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
];

/** 트랙은 기초 단계의 퍼셉트론(H5)과 신경망 놀이터(H6)를 끝내면 열린다 */
export const TRACK_PREREQ = ['H5', 'H6'];
export function trackUnlocked(completed: Set<string>) {
  return TRACK_PREREQ.every((id) => !getActivity(id) || completed.has(id));
}
