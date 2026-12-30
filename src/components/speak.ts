/** 글자 읽어 주기: 브라우저 음성(ko-KR). 소리는 기기 안에서만 만들어지고 밖으로 보내지 않는다 */
import { platform } from '../platform';

const KEY = 'mlblocks:speak';
export const canSpeak = () => !!platform.speak || typeof window !== 'undefined' && 'speechSynthesis' in window;
export function autoSpeak(): boolean { try { return localStorage.getItem(KEY) === '1'; } catch { return false; } }
export function setAutoSpeak(v: boolean) { try { localStorage.setItem(KEY, v ? '1' : '0'); } catch { /* 저장 못 해도 괜찮다 */ } }

/** 이모지·괄호 속 숫자 같은 읽기 어려운 것을 덜어 낸다 */
export function plain(t: string) {
  return t.replace(/\p{Extended_Pictographic}|\uFE0F/gu, '').replace(/[*_`#>]/g, '').replace(/\s+/g, ' ').trim();
}
export function speak(text: string) {
  if (!canSpeak() || !text) return;
  if (platform.speak) { platform.speak(plain(text)); return; }
  const s = window.speechSynthesis;
  s.cancel();
  const u = new SpeechSynthesisUtterance(plain(text));
  u.lang = 'ko-KR';
  u.rate = 0.95;
  const v = s.getVoices().find((x) => x.lang?.startsWith('ko') && x.localService) ?? s.getVoices().find((x) => x.lang?.startsWith('ko'));
  if (v) u.voice = v;
  s.speak(u);
}
export function stopSpeak() { if (platform.stopSpeak) platform.stopSpeak(); else if (canSpeak()) window.speechSynthesis.cancel(); }
