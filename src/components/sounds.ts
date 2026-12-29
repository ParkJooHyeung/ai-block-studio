/** 녹음한 소리는 숫자 무늬(특징 17개)로만 메모리에 둔다. 원래 소리는 남기지 않고, 새로고침하면 사라진다 */
const feats = new Map<string, number[][]>();
const listeners = new Set<() => void>();
export const soundKey = (name: string, test = false) => `${test ? 'soundtest' : 'sound'}:${name}`;
export const soundStore = {
  get: (key: string) => feats.get(key) ?? [],
  add(key: string, f: number[]) { feats.set(key, [...this.get(key), f]); listeners.forEach((l) => l()); },
  clear(key: string) { feats.delete(key); listeners.forEach((l) => l()); },
  subscribe(fn: () => void) { listeners.add(fn); return () => { listeners.delete(fn); }; },
};
