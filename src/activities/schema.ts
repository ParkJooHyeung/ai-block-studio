/**
 * 활동 정의 JSON 스키마 (콘텐츠 ↔ 프론트엔드 계약) v0.3 (v0.2 tier·challenges + 모델 역사 트랙 track·lane·year·model)
 * 활동 하나 = 파일 하나. 콘텐츠 담당은 이 모양의 JSON 을 만들면 된다.
 */

/** 시작 블록을 쉽게 쓰기 위한 간단한 모양. 배열 순서대로 아래로 이어 붙는다 */
export interface BlockNode {
  type: string;
  fields?: Record<string, string | number>;
  /** 문 입력(예: 반복 블록의 DO, 신경망의 LAYERS) 안에 넣을 블록들 */
  inputs?: Record<string, BlockNode[]>;
  /** startLayout "half" 에서 떼어 흩어 둘 블록 */
  loose?: boolean;
}

export type StepCheck =
  | { type: 'hasBlock'; block: string }
  | { type: 'ran' }
  | { type: 'accuracyAtLeast'; value: number }
  | { type: 'runs'; count: number };

export interface ActivityStep {
  kind: 'intro' | 'task' | 'observe' | 'quiz';
  text: string;
  minutes?: number;
  hint?: string;
  /** 이 단계에서 열어 둘 결과 패널 탭: 'data' | 'chart' | 'webcam' | 'code' (그 밖의 값은 무시) */
  widget?: string | null;
  /** 다음 단계로 넘어가는 조건 (없거나 null 이면 학생이 '다음'을 누른다) */
  check?: StepCheck | null;
  /** 흩어진 블록을 조립하는 단계 */
  assemble?: boolean;
  /** quiz */
  choices?: string[];
  answer?: number;
  explain?: string;
  /** 초등: 읽어 주기 문장 (없으면 text) */
  read?: string;
  /** 초등: 단계 위에 크게 보일 그림 이모지 */
  picture?: string;
  /** 교사 진행 모드에서 'run' 이면 실행 전까지 다음 단계 잠금 */
  lock?: 'run';
}

export interface ChallengeGoal {
  /** testAccuracy, trainAccuracy, valAccuracy, testMse, loss, valLoss, minValLoss, valLossRise, steps, stepsToLoss, blocks, diverged, inertia */
  metric: string;
  op: '<' | '<=' | '>' | '>=';
  value: number;
  /** stepsToLoss: 목표 손실 */
  threshold?: number;
}

/** 도전 카드 (F11): 실행이 끝난 결과로 자동 채점. 목표는 모두 통과해야 한다 */
export interface ChallengeCard {
  id: string;
  title: string;
  text: string;
  goals: ChallengeGoal[];
  hint?: string;
  constraints?: { requireBlocks?: string[]; forbidBlocks?: string[] };
}

export interface ActivityDef {
  id: string; // 'H1'
  level: 'high' | 'middle' | 'elementary';
  unit: 1 | 2 | 3 | 4;
  /** 단계 지도(F10): 기초 → 심화 → 도전 */
  tier?: 'basic' | 'advanced' | 'challenge';
  challenges?: ChallengeCard[];
  title: string;
  minutes: number;
  summary: string;
  goals?: string[];
  concepts?: string[];
  /** 정보용. 실제 데이터·모델은 블록이 정한다 */
  dataset?: string;
  engine?: { type: string; config?: Record<string, unknown> };
  explanation?: { title: string; body: string[]; formula?: string | null };
  /** 툴박스에 보일 블록 type (flow_start 는 항상 포함) */
  toolbox: string[];
  /** 처음에 놓아 둘 블록 (flow_start 로 시작하는 한 줄) */
  startBlocks: BlockNode[];
  /** 모범 답안 (Q2 자동 테스트용) */
  solution?: BlockNode[];
  steps: ActivityStep[];
  /** AI 윤리 토의 질문 */
  ethics?: string;
  /** 텍스트 코드 보기 허용 */
  showCode?: boolean;
  /** v0.3 모델 역사 트랙 (T1~T15): 연표에 놓일 자리 */
  track?: 'history';
  /** 문제 은행의 조립 문제를 활동 화면으로 열 때 */
  problem?: { activity: string; difficulty: number };
  lane?: 'vision' | 'language';
  year?: number;
  model?: string;
  /** 콘텐츠 담당의 갈래 이름 (vision / detection / language). lane 이 없으면 이것으로 정한다 */
  branch?: string;
  prerequisites?: string[];
  /** 역사 이야기: 이전 모델의 한계 → 새 아이디어 → 그 뒤 */
  history?: { before?: string; idea?: string; after?: string; people?: string };
  /** 모범 답안의 다른 부분 (예: T7 웹캠 탐지) */
  solutionParts?: Record<string, BlockNode[]>;
  /** 조립 힌트용 완성 구조 */
  assembleGuide?: BlockNode[];
  /** 초등: 시작 작업대 모양 (startJson) */
  startLayout?: 'parts' | 'half';
  /** 초등: 2단계 값 바꾸기 {"model_knn.K": [1, 3]} */
  twoSteps?: Record<string, [number, number]>;
  /** 초등: 블록 아이콘·이름 바꾸기 */
  blockIcons?: Record<string, string>;
  blockNames?: Record<string, string>;
}

/**
 * 학습자가 직접 조립하도록: '▶ 실행하면' 블록만 제자리에 두고, 나머지 시작 블록은 하나씩 떼어
 * 오른쪽에 흩어 놓는다 (안쪽 층 블록도 따로). 순서는 섞되 활동마다 같게.
 */
export function toPartsJson(stack: BlockNode[]) {
  const parts: BlockNode[] = [];
  const walk = (nodes: BlockNode[]) => nodes.forEach((n) => {
    if (n.type !== 'flow_start') parts.push({ type: n.type, fields: n.fields });
    Object.values(n.inputs ?? {}).forEach(walk);
  });
  walk(stack);
  // 정해진 섞기 (같은 활동은 늘 같은 배치)
  let seed = parts.length * 7 + 3;
  const rnd = () => ((seed = (seed * 9301 + 49297) % 233280) / 233280);
  for (let i = parts.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [parts[i], parts[j]] = [parts[j], parts[i]]; }
  const blocks: Record<string, unknown>[] = [{ type: 'flow_start', x: 30, y: 30 }];
  parts.forEach((p, i) => {
    const b: Record<string, unknown> = { type: p.type, x: 40 + (i % 2) * 24, y: 150 + i * 58 };
    if (p.fields) b.fields = strFields(p.fields);
    blocks.push(b);
  });
  return { blocks: { languageVersion: 0, blocks } };
}

/**
 * 시작 작업대. 기본은 모든 부품을 흩어 둔다.
 * startLayout "half"(초등): startBlocks 의 쌓인 순서는 그대로 두고, loose: true 인 블록만 떼어 흩어 둔다.
 */
export function startJson(a: { startBlocks: BlockNode[]; startLayout?: 'parts' | 'half' }) {
  if (a.startLayout !== 'half') return toPartsJson(a.startBlocks);
  const loose: BlockNode[] = [];
  const keep = (nodes: BlockNode[]): BlockNode[] => nodes.flatMap((n) => {
    if (n.loose) { loose.push({ type: n.type, fields: n.fields }); return []; }
    return [{ ...n, inputs: n.inputs ? Object.fromEntries(Object.entries(n.inputs).map(([k, v]) => [k, keep(v)])) : undefined }];
  });
  const stack = keep(a.startBlocks);
  const j = toWorkspaceJson(stack) as { blocks: { blocks: Record<string, unknown>[] } };
  // 떼어 둔 블록은 쌓인 줄 아래쪽에 (작업대가 좁은 태블릿에서도 보이게)
  let n = 0; const count = (ns: BlockNode[]) => ns.forEach((x) => { n++; Object.values(x.inputs ?? {}).forEach(count); });
  count(stack);
  loose.forEach((p, i) => {
    const b: Record<string, unknown> = { type: p.type, x: 60 + (i % 2) * 40, y: 30 + n * 42 + 50 + i * 62 };
    if (p.fields) b.fields = strFields(p.fields);
    j.blocks.blocks.push(b);
  });
  return j;
}

/** 드롭다운 값은 글자여야 해서 (예: 16 → '16') 모두 글자로 넘긴다. 숫자 칸도 글자를 받는다 */
const strFields = (f: Record<string, string | number>) => Object.fromEntries(Object.entries(f).map(([k, v]) => [k, String(v)]));

/** BlockNode[] → Blockly 직렬화 JSON */
export function toWorkspaceJson(stack: BlockNode[], x = 30, y = 30) {
  const build = (nodes: BlockNode[]): Record<string, unknown> | undefined => {
    if (!nodes.length) return undefined;
    const [head, ...rest] = nodes;
    const out: Record<string, unknown> = { type: head.type };
    if (head.fields) out.fields = strFields(head.fields);
    if (head.inputs) {
      const inputs: Record<string, unknown> = {};
      for (const [k, v] of Object.entries(head.inputs)) {
        const b = build(v);
        if (b) inputs[k] = { block: b };
      }
      out.inputs = inputs;
    }
    const next = build(rest);
    if (next) out.next = { block: next };
    return out;
  };
  const top = build(stack);
  return { blocks: { languageVersion: 0, blocks: top ? [{ ...top, x, y }] : [] } };
}
