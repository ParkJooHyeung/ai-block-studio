/** 휴대폰 기능 연결: 파일 저장·공유, 읽어 주기, 뒤로 가기, 작품 백업 */
import { Capacitor } from '@capacitor/core';
import { App as NativeApp } from '@capacitor/app';
import { Directory, Encoding, Filesystem } from '@capacitor/filesystem';
import { Share } from '@capacitor/share';
import { TextToSpeech } from '@capacitor-community/text-to-speech';
import { setPlatform, saveTextFile } from '../../src/platform';
import { closeTopLayer } from './layers';

const native = Capacitor.isNativePlatform();
const BACKUP = 'mlblocks-backup.json';
const isOurs = (k: string) => k.startsWith('mlblocks');

function snapshot() {
  const out: Record<string, string> = {};
  for (let i = 0; i < localStorage.length; i++) { const k = localStorage.key(i)!; if (isOurs(k)) out[k] = localStorage.getItem(k)!; }
  return out;
}

/** 휴대폰은 용량이 모자라면 웹 저장소를 비울 수 있다. 그때 앱 전용 폴더의 백업에서 되살린다 */
export async function restoreBackup() {
  if (!native || Object.keys(snapshot()).length) return;
  try {
    const r = await Filesystem.readFile({ path: BACKUP, directory: Directory.Data, encoding: Encoding.UTF8 });
    for (const [k, v] of Object.entries(JSON.parse(r.data as string) as Record<string, string>)) if (isOurs(k)) localStorage.setItem(k, v);
  } catch { /* 첫 실행: 백업이 없다 */ }
}

let last = '';
async function backup() {
  const data = JSON.stringify(snapshot());
  if (data === last || data === '{}') return;
  try { await Filesystem.writeFile({ path: BACKUP, directory: Directory.Data, encoding: Encoding.UTF8, data }); last = data; } catch (e) { console.warn('백업 실패', e); }
}

/** 파일을 임시 폴더에 쓰고 공유 창을 연다 (파일에 저장, 메신저, 메일 …) */
async function shareFile(name: string, content: string) {
  const path = name.replace(/[\\/:*?"<>|]/g, '_');
  const { uri } = await Filesystem.writeFile({ path, directory: Directory.Cache, encoding: Encoding.UTF8, data: content });
  try { await Share.share({ title: name, files: [uri] }); } catch { /* 사용자가 공유 창을 닫음 */ }
}

const isRoot = () => ['', '#', '#level', '#high', '#middle', '#elementary'].includes(location.hash);

/** 안드로이드 뒤로 가기: 열린 창 → 이전 화면 → 앱 내리기 */
export function goBack() {
  if (closeTopLayer()) return;
  if (isRoot()) { if (native) void NativeApp.minimizeApp(); return; }
  const back = document.querySelector<HTMLAnchorElement>('a.back');
  if (back) back.click(); else history.back();
}

export function setupNative() {
  // 지도안 같은 앱 안의 파일 링크: 웹뷰는 내려받기를 못 하므로 내용을 읽어 공유 창으로 넘긴다
  document.addEventListener('click', (e) => {
    const a = (e.target as Element).closest?.<HTMLAnchorElement>('a[download]');
    if (!a || !native) return;
    e.preventDefault();
    fetch(a.href).then((r) => r.text()).then((t) => saveTextFile(decodeURIComponent(a.pathname.split('/').pop() || '파일.md'), t, 'text/plain')).catch(() => {});
  });
  if (!native) return;
  setPlatform({
    noPrint: true,
    saveFile: (name, content) => { void shareFile(name, content); },
    speak: (text) => { void TextToSpeech.stop().catch(() => {}).then(() => TextToSpeech.speak({ text, lang: 'ko-KR', rate: 0.95 })).catch(() => {}); },
    stopSpeak: () => { void TextToSpeech.stop().catch(() => {}); },
  });
  void NativeApp.addListener('backButton', goBack);
  void NativeApp.addListener('pause', () => { void backup(); void TextToSpeech.stop().catch(() => {}); });
  setInterval(() => void backup(), 30_000);
}
