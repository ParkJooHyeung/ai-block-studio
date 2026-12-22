import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { PixelDataset } from '../types';

/**
 * v0.7 T36 소리: 멜 스펙트로그램과 합성 소리.
 * 멜 스펙트로그램 = 25ms 창을 10ms 씩 옮기며 FFT → 사람 귀처럼 낮은 소리는 촘촘하게, 높은 소리는 성기게 나눈 melBins 칸의 에너지 → log.
 * 그림(높이 melBins × 너비 프레임 수, 흑백 0~1)으로 만들어 CNN 에 넣는다.
 */
export interface AudioClip {
  samples: Float32Array | number[];
  sampleRate: number;
  label?: number;
}

function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len)
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k);
        const wi = Math.sin(ang * k);
        const a = i + k;
        const b = a + len / 2;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
  }
}

const hz2mel = (f: number) => 2595 * Math.log10(1 + f / 700);
const mel2hz = (m: number) => 700 * (10 ** (m / 2595) - 1);

/** 삼각 멜 필터 [melBins][nfft/2+1] */
function melFilters(sr: number, nfft: number, bins: number, fmin = 0, fmax = sr / 2) {
  const pts = Array.from({ length: bins + 2 }, (_, i) => mel2hz(hz2mel(fmin) + ((hz2mel(fmax) - hz2mel(fmin)) * i) / (bins + 1)));
  const bin = pts.map((f) => Math.floor(((nfft + 1) * f) / sr));
  return Array.from({ length: bins }, (_, m) => {
    const row = new Float64Array(nfft / 2 + 1);
    for (let k = bin[m]; k < bin[m + 1]; k++) row[k] = (k - bin[m]) / Math.max(1, bin[m + 1] - bin[m]);
    for (let k = bin[m + 1]; k < bin[m + 2]; k++) row[k] = (bin[m + 2] - k) / Math.max(1, bin[m + 2] - bin[m + 1]);
    return row;
  });
}

/**
 * 멜 스펙트로그램: mel[프레임][칸] = log(에너지 + 1e-6). 창 frameMs(25), 이동 hopMs(10), 해닝 창.
 */
export function melSpectrogram(clip: AudioClip, { melBins = 40, frameMs = 25, hopMs = 10 }: { melBins?: number; frameMs?: number; hopMs?: number } = {}) {
  const sr = clip.sampleRate;
  const x = clip.samples;
  if (!(sr >= 4000 && sr <= 96000)) throw new EngineError('BAD_INPUT', '샘플레이트는 4000~96000 사이여야 해요.');
  const win = Math.round((sr * frameMs) / 1000);
  const hop = Math.round((sr * hopMs) / 1000);
  let nfft = 1;
  while (nfft < win) nfft <<= 1;
  const fb = melFilters(sr, nfft, melBins);
  const hann = Float64Array.from({ length: win }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (win - 1)));
  const frames: number[][] = [];
  for (let s = 0; s + win <= x.length; s += hop) {
    const re = new Float64Array(nfft);
    const im = new Float64Array(nfft);
    for (let i = 0; i < win; i++) re[i] = x[s + i] * hann[i];
    fft(re, im);
    const pow = Array.from({ length: nfft / 2 + 1 }, (_, k) => (re[k] * re[k] + im[k] * im[k]) / nfft);
    frames.push(fb.map((f) => Math.log(f.reduce((a, w, k) => a + w * pow[k], 0) + 1e-6)));
  }
  return { mel: frames, frames: frames.length, melBins, hopMs, frameMs };
}

/** 여러 소리 → 멜 그림 데이터 (높이 = melBins, 아래가 낮은 소리, 너비 = 프레임 수, 0~1). 길이가 다르면 frames 에 맞춰 자르거나 채운다 */
export function audioToPixels(clips: AudioClip[], { classNames, melBins = 40, frames, name = '소리' }: { classNames: string[]; melBins?: number; frames?: number; name?: string }): PixelDataset {
  if (!clips.length) throw new EngineError('NO_DATA', '소리가 하나도 없어요.');
  const mels = clips.map((c) => melSpectrogram(c, { melBins }).mel);
  const W = frames ?? Math.max(...mels.map((m) => m.length));
  // 전체 데이터의 log 에너지 범위로 0~1 맞추기 (아주 작은 값은 바닥으로)
  let hi = -Infinity;
  for (const m of mels) for (const f of m) for (const v of f) hi = Math.max(hi, v);
  const lo = hi - 9;
  const rows = mels.map((m, i) => {
    const x = new Float32Array(melBins * W);
    for (let t = 0; t < Math.min(W, m.length); t++)
      for (let b = 0; b < melBins; b++) x[(melBins - 1 - b) * W + t] = Math.min(1, Math.max(0, (m[t][b] - lo) / (hi - lo)));
    return { x, y: clips[i].label ?? 0 };
  });
  return { kind: 'pixels', name, width: W, height: melBins, channels: 1, classNames: classNames.slice(), rows };
}

/**
 * 합성 말소리 (마이크 대신 자동 테스트용). 낱말마다 음절 수와 높낮이 모양이 다르다.
 * 음절 = 기본음 + 배음 2개 + 포먼트처럼 강조한 대역, 앞뒤로 부드럽게 커지고 작아짐. 사람마다 다른 목소리처럼 기본음 높이·빠르기·시작 시각·잡음을 흔든다.
 */
export const SYNTH_WORDS: Record<string, { pitch: number[]; formant: number[] }[]> = {
  예: [{ pitch: [220, 260], formant: [500, 1800] }],
  아니요: [
    { pitch: [240, 240], formant: [800, 1200] },
    { pitch: [230, 210], formant: [300, 2200] },
    { pitch: [210, 180], formant: [350, 2000] },
  ],
  다음: [
    { pitch: [200, 230], formant: [750, 1250] },
    { pitch: [230, 170], formant: [350, 1000] },
  ],
};

export function synthSpeech({ words = ['예', '아니요', '다음'], n = 60, sampleRate = 16000, seconds = 1, seed = 1, noise = 0.02 }: { words?: string[]; n?: number; sampleRate?: number; seconds?: number; seed?: number; noise?: number } = {}): AudioClip[] {
  const rng = new Rng(seed);
  const out: AudioClip[] = [];
  for (let i = 0; i < n; i++)
    words.forEach((w, label) => {
      const syl = SYNTH_WORDS[w] ?? SYNTH_WORDS['예'];
      const L = Math.round(sampleRate * seconds);
      const x = new Float32Array(L);
      const voice = 0.8 + rng.next() * 0.45; // 목소리 높낮이
      const speed = 0.8 + rng.next() * 0.4;
      const sylLen = Math.round(sampleRate * 0.18 * speed);
      let pos = Math.round(rng.next() * sampleRate * 0.25);
      for (const s of syl) {
        let phase = 0;
        for (let k = 0; k < sylLen && pos + k < L; k++) {
          const u = k / sylLen;
          const f0 = voice * (s.pitch[0] + (s.pitch[1] - s.pitch[0]) * u);
          phase += (2 * Math.PI * f0) / sampleRate;
          const env = Math.sin(Math.PI * u) ** 0.6;
          let v = 0;
          for (let h = 1; h <= 12; h++) {
            const fh = f0 * h;
            if (fh > sampleRate / 2) break;
            // 포먼트(입 모양) 근처 배음을 키운다
            const g = s.formant.reduce((a, F) => a + Math.exp(-(((fh - F * voice ** 0.3) / 200) ** 2)), 0.08);
            v += (g * Math.sin(h * phase)) / h;
          }
          x[pos + k] += 0.3 * env * v;
        }
        pos += sylLen + Math.round(sampleRate * 0.04 * speed);
      }
      for (let k = 0; k < L; k++) x[k] += noise * rng.normal();
      out.push({ samples: x, sampleRate, label });
    });
  return out;
}
