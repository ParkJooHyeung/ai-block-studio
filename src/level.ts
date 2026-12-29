/** 학교급: 'high'(고등) | 'middle'(중학교). 활동 화면은 활동의 level 로, 첫 화면은 저장된 선택으로 정한다. */
export type Level = 'high' | 'middle';
let current: Level = 'high';
export function getLevel(): Level { return current; }
export function setLevel(l: Level) {
  current = l;
  if (typeof document !== 'undefined') document.documentElement.dataset.level = l;
}
export const LEVEL_NAMES: Record<Level, string> = { high: '고등학교', middle: '중학교' };
