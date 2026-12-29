import type { ActivityDef, BlockNode, ChallengeGoal } from '../activities/schema';
import { getActivity } from '../activities';
import raw from './problems.json';
import rawMiddle from './middle.json';
import { levelOfId, type Level } from '../level';
/** 초등 문제(EP…)는 있으면 함께 읽는다 */
const rawElem = Object.values(import.meta.glob('./elementary.json', { eager: true, import: 'default' }))[0] as { problems: Problem[] } | undefined;

export interface Problem {
  id: string;
  activity: string;
  unit: number;
  tier: 'basic' | 'advanced' | 'challenge';
  kind: 'build' | 'choice' | 'number';
  title: string;
  text: string;
  difficulty: 1 | 2 | 3;
  /** 초등: 큰 그림과 읽어 주기 문장 */
  picture?: string;
  read?: string;
  // build
  toolbox?: string[];
  startBlocks?: BlockNode[];
  goals?: ChallengeGoal[];
  constraints?: { requireBlocks?: string[]; forbidBlocks?: string[] };
  hint?: string;
  solution?: BlockNode[];
  assembleGuide?: BlockNode[];
  basis?: string;
  // choice
  choices?: string[];
  answer?: number;
  explain?: string;
  // number
  tolerance?: number;
  unitLabel?: string;
}

/** 아직 화면에 없는 활동(현대 모델 트랙 등)의 문제는 그 활동이 열릴 때 함께 보인다 */
export const PROBLEMS: Problem[] = [...(raw as { problems: Problem[] }).problems, ...(rawMiddle as { problems: Problem[] }).problems, ...(rawElem?.problems ?? [])]
  .filter((p) => !!getActivity(p.activity))
  .sort((a, b) => a.id.localeCompare(b.id, undefined, { numeric: true }));

export const getProblem = (id: string) => PROBLEMS.find((p) => p.id === id);
/** 중학교 문제(MP…)인지 */
export const isMiddleProblem = (p: Problem) => p.activity.startsWith('M');
export const levelOfProblem = (p: Problem): Level => levelOfId(p.activity);
export const problemsFor = (level: Level) => PROBLEMS.filter((p) => levelOfProblem(p) === level);

/** 문제 은행에서 이 문제가 통과로 기록되는 키 */
export const solvedKey = (id: string) => `${id}/p`;

/** "50,890" · " 1 234 " · "0.5" 같은 입력을 숫자로 */
export function parseNumber(s: string): number {
  const t = s.replace(/[,\s]/g, '').replace(/[^\d.eE+-]+$/, '');
  return t === '' ? NaN : Number(t);
}

/** 조립 문제를 활동 화면에서 열 수 있게 ActivityDef 로 바꾼다 */
export function problemToActivity(p: Problem): ActivityDef {
  const base = getActivity(p.activity);
  return {
    id: p.id,
    level: levelOfProblem(p),
    unit: (p.unit as 1 | 2 | 3 | 4) ?? 1,
    tier: p.tier,
    title: p.title,
    minutes: 10,
    summary: p.text,
    toolbox: p.toolbox ?? base?.toolbox ?? [],
    startBlocks: p.startBlocks?.length ? p.startBlocks : [{ type: 'flow_start' }],
    solution: p.solution,
    assembleGuide: p.difficulty < 3 ? (p.assembleGuide ?? p.solution) : undefined,
    steps: [{ kind: 'task', text: p.text, hint: p.hint, assemble: p.difficulty < 3 }],
    challenges: [{ id: 'p', title: p.title, text: '목표를 모두 넘으면 문제를 푼 거예요.', goals: p.goals ?? [], hint: p.hint, constraints: p.constraints }],
    problem: { activity: p.activity, difficulty: p.difficulty },
  } as ActivityDef;
}
