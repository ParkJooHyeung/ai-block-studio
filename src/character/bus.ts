/** 캐릭터 이벤트 버스: 블록 편집기·실행기·채점에서 일어난 일을 캐릭터에게 알린다 */
export type CharEvent =
  | { kind: 'connect'; block: string }
  | { kind: 'badDrop'; block: string; reason?: string; cap?: string }
  | { kind: 'runStart' }
  | { kind: 'runEnd'; ok: boolean }
  | { kind: 'error'; message: string }
  | { kind: 'warn'; message: string }
  | { kind: 'pass'; card: string; unlocked?: string }
  | { kind: 'hint'; group?: string }
  | { kind: 'predict'; correct: boolean }
  | { kind: 'signal'; signal: 'diverged' | 'overfit' | 'bias'; level: 'mild' | 'strong' };

type Fn = (e: CharEvent) => void;
const subs = new Set<Fn>();
export function charEmit(e: CharEvent) { for (const f of subs) f(e); }
export function charOn(f: Fn) { subs.add(f); return () => { subs.delete(f); }; }
