/** 자동 시험(QA)용 예시: 그림·소리·사진을 대신 넣는다. 화면에는 쓰지 않는다 */
import { soundFeatures, synthSound } from '../../engine/src';
import { photoStore } from './photos';
import { soundKey, soundStore } from './sounds';

function shape(kind: number, k: number) {
  const c = document.createElement('canvas'); c.width = 112; c.height = 112;
  const x = c.getContext('2d', { willReadFrequently: true })!;
  x.fillStyle = '#fff'; x.fillRect(0, 0, 112, 112); x.strokeStyle = '#111'; x.lineWidth = 6;
  const r = 24 + (k % 4) * 6, cx = 56 + ((k * 7) % 11) - 5, cy = 56 + ((k * 5) % 9) - 4;
  x.beginPath();
  if (kind === 0) x.arc(cx, cy, r, 0, Math.PI * 2);
  else if (kind === 1) { x.moveTo(cx, cy - r); x.lineTo(cx + r, cy + r * 0.8); x.lineTo(cx - r, cy + r * 0.8); x.closePath(); }
  else x.rect(cx - r, cy - r, 2 * r, 2 * r);
  x.stroke();
  const d = x.getImageData(0, 0, 112, 112);
  return { img: { width: 112, height: 112, data: d.data }, thumb: c.toDataURL() };
}
const KIND = (name: string, i: number) => (/동그라미|원/.test(name) ? 0 : /세모|삼각/.test(name) ? 1 : /네모|사각/.test(name) ? 2 : i % 3);
const SND = (name: string): 'clap' | 'whistle' | 'quiet' => (/손뼉|박수/.test(name) ? 'clap' : /휘파람|우~/.test(name) ? 'whistle' : 'quiet');

export function seedFixtures(blocks: { type: string; cls: string }[]) {
  let i = 0;
  for (const b of blocks) {
    if (b.type === 'data_doodle') {
      const kind = KIND(b.cls, i++);
      photoStore.clear(`draw:${b.cls}`); photoStore.clear(`drawtest:${b.cls}`);
      for (let k = 0; k < 6; k++) { const s = shape(kind, k); photoStore.add(`draw:${b.cls}`, s.img, s.thumb); }
      for (let k = 6; k < 9; k++) { const s = shape(kind, k); photoStore.add(`drawtest:${b.cls}`, s.img, s.thumb); }
    } else if (b.type === 'data_sound') {
      const kind = SND(b.cls);
      soundStore.clear(soundKey(b.cls)); soundStore.clear(soundKey(b.cls, true));
      for (let k = 0; k < 8; k++) soundStore.add(soundKey(b.cls), soundFeatures(synthSound(kind, { seed: k + 1, sampleRate: 16000 }), 16000));
      for (let k = 0; k < 5; k++) soundStore.add(soundKey(b.cls, true), soundFeatures(synthSound(kind, { seed: 500 + k, sampleRate: 16000 }), 16000));
    } else if (b.type === 'data_webcam') {
      const kind = KIND(b.cls, i++);
      photoStore.clear(b.cls);
      for (let k = 0; k < 8; k++) { const s = shape(kind, k); photoStore.add(b.cls, s.img, s.thumb); }
    }
  }
}
