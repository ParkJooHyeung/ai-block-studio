/** 학교급: 'high'(고등) | 'middle'(중학교) | 'elementary'(초등). 활동 화면은 활동의 level 로, 첫 화면은 저장된 선택으로 정한다. */
export type Level = 'high' | 'middle' | 'elementary';
let current: Level = 'high';
export function getLevel(): Level { return current; }
export function setLevel(l: Level) {
  current = l;
  if (typeof document !== 'undefined') document.documentElement.dataset.level = l;
}
export const LEVEL_NAMES: Record<Level, string> = { high: '고등학교', middle: '중학교', elementary: '초등학교' };
/** 활동·문제 id 로 학교급: E… 초등, M… 중학교, 나머지 고등 (EP·MP 문제 포함) */
export function levelOfId(id: string): Level {
  return /^E/i.test(id) ? 'elementary' : /^M/i.test(id) ? 'middle' : 'high';
}
/** 학교급별 주소 */
export const HOME: Record<Level, string> = { high: '#high', middle: '#middle', elementary: '#elementary' };
export const PROBLEMS_HASH: Record<Level, string> = { high: '#problems', middle: '#middle-problems', elementary: '#elementary-problems' };
export const TEACHER_HASH: Record<Level, string> = { high: '#teacher', middle: '#middle-teacher', elementary: '#elementary-teacher' };
/** 숫자 칸을 쉬운 고르기로 바꾸고 수식·코드를 숨기는 학교급 */
export const isSimple = (l: Level = current) => l !== 'high';
