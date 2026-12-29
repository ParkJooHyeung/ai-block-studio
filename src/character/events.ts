/**
 * 사건 → 캐릭터 상태와 대사. 대사는 콘텐츠의 lines.json(학교급별)과 활동 JSON 의 stage.moments 를 따른다.
 * 고등(high)은 lines.json 에 대사가 있는 중요한 사건(발산·과적합·편향)에만 말풍선을 띄운다.
 */
import type { CharState } from './Robot';

export type CharEventName = 'blockSnap' | 'blockReject' | 'dataIn' | 'trainStart' | 'trainStep' | 'trainEnd' | 'runEnd' | 'diverged' | 'overfit' | 'bias'
  | 'predictRight' | 'predictWrong' | 'goalDone' | 'hint' | 'runError';
type Line = { state: CharState; say: string[] | Record<string, string[]> };
type LineSet = Record<string, Line | { mild?: Line; strong?: Line }>;
export interface Lines { middle: LineSet; high: LineSet; elementary?: LineSet }
export type CharLevel = 'elementary' | 'middle' | 'high';
export interface StageMoment { on: CharEventName; level?: 'mild' | 'strong'; if?: { metric?: string; op?: string; value?: number; field?: string; eq?: unknown }; state?: CharState; say?: string; once?: boolean }
export interface Stage { intensity?: 'strong' | 'normal' | 'light'; scene?: string; props?: string[]; shape?: string[]; intro?: { state?: CharState; say?: string }; moments?: StageMoment[]; walk?: boolean; note?: string }

/** 기본 상태 (대사 파일이 없을 때도 표정은 바뀐다) */
export const DEFAULT_STATE: Record<CharEventName, CharState> = {
  blockSnap: 'receive', blockReject: 'puzzled', dataIn: 'receive', trainStart: 'think', trainStep: 'think', trainEnd: 'joy', runEnd: 'joy',
  diverged: 'dizzy', overfit: 'panic', bias: 'puzzled', predictRight: 'joy', predictWrong: 'puzzled', goalDone: 'celebrate', hint: 'receive', runError: 'puzzled',
};
/** 다음 실행까지 남는 사건 */
export const STICKY: CharEventName[] = ['diverged', 'overfit', 'bias'];

let linesP: Promise<Lines | null> | null = null;
export function loadLines(): Promise<Lines | null> {
  linesP ??= fetch(`${import.meta.env.BASE_URL}content/common/character/lines.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  return linesP;
}

const OPS: Record<string, (a: number, b: number) => boolean> = { '>=': (a, b) => a >= b, '<=': (a, b) => a <= b, '>': (a, b) => a > b, '<': (a, b) => a < b, '==': (a, b) => a === b };

export interface PickCtx {
  level: CharLevel;
  lines: Lines | null;
  stage?: Stage;
  metrics: Record<string, number>;
  blocks: { type: string; fields: Record<string, unknown> }[];
  vars?: Record<string, string | number>;
  cap?: string;
  /** 발산·과적합·편향의 세기 */
  strength?: 'mild' | 'strong';
  usedOnce: Set<string>;
}
function fill(t: string, vars?: Record<string, string | number>) {
  return t.replace(/\{(\w+)\}/g, (_, k) => String(vars?.[k] ?? ''));
}
function cond(m: StageMoment, c: PickCtx) {
  const w = m.if;
  if (!w) return true;
  if (w.metric) { const v = c.metrics[w.metric]; return v != null && (OPS[w.op ?? '>=']?.(v, Number(w.value)) ?? false); }
  if (w.field) {
    const [bt, f] = w.field.split('.');
    const b = c.blocks.find((x) => x.type === bt);
    return !!b && String(b.fields[f]) === String(w.eq);
  }
  return true;
}
/** 사건 하나에 대한 상태와 대사. say 가 빈 문자열이면 표정만 */
export function pick(ev: CharEventName, c: PickCtx): { state: CharState; say?: string } | null {
  const moments = (c.stage?.moments ?? []).filter((m) => m.on === ev && (!m.level || m.level === c.strength));
  for (const [i, m] of moments.entries()) {
    const key = `${ev}#${i}`;
    if (m.once && c.usedOnce.has(key)) continue;
    if (!cond(m, c)) continue;
    if (m.once) c.usedOnce.add(key);
    return { state: m.state ?? DEFAULT_STATE[ev], say: m.say ? fill(m.say, c.vars) : undefined };
  }
  const raw = (c.lines?.[c.level] ?? c.lines?.middle)?.[ev] as (Line & { mild?: Line; strong?: Line }) | undefined;
  const set: Line | undefined = raw && ('mild' in raw || 'strong' in raw) ? (raw[c.strength ?? 'strong'] ?? raw.strong ?? raw.mild) : raw;
  const state = set?.state ?? DEFAULT_STATE[ev];
  let pool: string[] = [];
  if (set) pool = Array.isArray(set.say) ? set.say : (set.say[c.cap ?? 'default'] ?? set.say.default ?? []);
  const say = pool.length ? fill(pool[Math.floor(Math.random() * pool.length)], c.vars) : undefined;
  return { state, say };
}
