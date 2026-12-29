/** 캐릭터 설정과 꾸미기 보상: 이 기기(localStorage)에만 저장 */
export interface CharPrefs { off: boolean; reduceMotion: boolean; sound: boolean; equipped: string | null; unlocked: string[] }
const KEY = 'mlblocks:character';
const DEF: CharPrefs = { off: false, reduceMotion: false, sound: false, equipped: null, unlocked: [] };
type Fn = (p: CharPrefs) => void;
const subs = new Set<Fn>();
export function getPrefs(): CharPrefs {
  try { return { ...DEF, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') }; } catch { return { ...DEF }; }
}
export function setPrefs(p: Partial<CharPrefs>) {
  const v = { ...getPrefs(), ...p };
  try { localStorage.setItem(KEY, JSON.stringify(v)); } catch { /* 저장 공간 없음 */ }
  for (const f of subs) f(v);
  return v;
}
export function onPrefs(f: Fn) { subs.add(f); return () => { subs.delete(f); }; }

/** 꾸미기 소품: 도전 카드나 활동을 마칠 때마다 순서대로 하나씩 열린다 */
export const ITEMS: { id: string; name: string }[] = [
  { id: 'cap', name: '야구 모자' }, { id: 'scarf', name: '목도리' }, { id: 'star', name: '별 배지' }, { id: 'bow', name: '나비 리본' },
  { id: 'headset', name: '헤드셋' }, { id: 'cape', name: '망토' }, { id: 'flower', name: '안테나 꽃' }, { id: 'crown', name: '왕관' },
];
/** 하나를 더 연다. 연 소품 id 를 돌려준다 (다 열었으면 undefined) */
export function unlockNext(): string | undefined {
  const p = getPrefs();
  const next = ITEMS.find((i) => !p.unlocked.includes(i.id));
  if (!next) return undefined;
  setPrefs({ unlocked: [...p.unlocked, next.id], equipped: p.equipped ?? next.id });
  return next.id;
}
export function systemReducedMotion() {
  return typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
}
