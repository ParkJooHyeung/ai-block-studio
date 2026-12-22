import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import type { Box, PixelDataset } from '../types';
import { inside } from './pixels';

/**
 * v0.5 합성 데이터 (T2, T8, T11, T12). 실존 사진·문서가 아니라 라이선스 걱정이 없다.
 */

export const COLOR_SHAPE_NAMES = ['동그라미', '네모', '세모', '별', '십자'];

/** 별(5꼭짓점)과 십자 판정. kind 0~2 는 pixels.ts 의 inside */
function insideAny(kind: number, px: number, py: number, cx: number, cy: number, r: number) {
  if (kind < 3) return inside(kind, px, py, cx, cy, r);
  const dx = px - cx;
  const dy = py - cy;
  if (kind === 4) return (Math.abs(dx) <= r * 0.3 && Math.abs(dy) <= r) || (Math.abs(dy) <= r * 0.3 && Math.abs(dx) <= r);
  // 별: 극좌표에서 반지름이 각도에 따라 r 과 0.45r 사이를 오간다
  const d = Math.hypot(dx, dy);
  if (d > r) return false;
  const a = Math.atan2(dy, dx) + Math.PI / 2;
  const k = ((a / ((2 * Math.PI) / 5)) % 1 + 1) % 1; // 0~1, 0 과 1 이 꼭짓점
  const t = Math.abs(k - 0.5) * 2; // 꼭짓점 1, 오목한 곳 0
  return d <= r * (0.45 + 0.55 * t);
}

function hsv(h: number, s: number, v: number): [number, number, number] {
  const f = (n: number) => {
    const k = (n + h * 6) % 6;
    return v - v * s * Math.max(0, Math.min(k, 4 - k, 1));
  };
  return [f(5), f(3), f(1)];
}

/**
 * T2: 컬러 도형 (기본 32×32×3). 도형 색·배경 색·배경 무늬(줄무늬, 점)가 제각각이라
 * 색이 아니라 모양으로 구분해야 한다. 클래스 5종.
 */
export function generateColorShapes({ n = 2000, size = 32, seed = 1, noise = 0.04 }: { n?: number; size?: number; seed?: number; noise?: number }): PixelDataset {
  if (!(n >= 5 && n <= 20000)) throw new EngineError('BAD_CONFIG', '그림 개수는 5~20000 사이여야 해요.');
  const S = Math.max(16, Math.min(64, Math.round(size)));
  const rng = new Rng(seed);
  const rows: PixelDataset['rows'] = [];
  for (let i = 0; i < n; i++) {
    const kind = i % 5;
    const x = new Float32Array(S * S * 3);
    const bg = hsv(rng.next(), 0.2 + rng.next() * 0.4, 0.25 + rng.next() * 0.4);
    // 무늬 색은 바탕과 비슷한 밝기 (도형보다 눈에 덜 띄게)
    const bg2 = bg.map((v) => Math.min(1, Math.max(0, v + (rng.next() - 0.5) * 0.25))) as [number, number, number];
    const pattern = rng.int(3); // 0 민무늬, 1 줄무늬, 2 점
    const period = 3 + rng.int(4);
    const fg = hsv(rng.next(), 0.5 + rng.next() * 0.5, 0.75 + rng.next() * 0.25);
    const r = S * (0.28 + rng.next() * 0.12);
    const cx = r + rng.next() * (S - 2 * r);
    const cy = r + rng.next() * (S - 2 * r);
    for (let yy = 0; yy < S; yy++)
      for (let xx = 0; xx < S; xx++) {
        const alt = pattern === 1 ? Math.floor((xx + yy) / period) % 2 === 1 : pattern === 2 ? xx % period === 0 && yy % period === 0 : false;
        const c = insideAny(kind, xx + 0.5, yy + 0.5, cx, cy, r) ? fg : alt ? bg2 : bg;
        for (let k = 0; k < 3; k++) x[(yy * S + xx) * 3 + k] = Math.min(1, Math.max(0, c[k] + rng.normal() * noise));
      }
    rows.push({ x, y: kind, boxes: [{ x: (cx - r) / S, y: (cy - r) / S, w: (2 * r) / S, h: (2 * r) / S, cls: kind }] });
  }
  return { kind: 'pixels', name: `컬러 도형 ${n}장 (${S}×${S})`, width: S, height: S, channels: 3, classNames: COLOR_SHAPE_NAMES.slice(), rows: rng.shuffle(rows) };
}

// ===================== T8 분할 =====================

export interface SegmentationDataset {
  kind: 'segmentation';
  name: string;
  width: number;
  height: number;
  channels: 1 | 3;
  classNames: string[];
  /** mask: width*height 개 클래스 번호 (0 = 배경) */
  rows: { x: Float32Array | number[]; y: number; mask: Uint8Array | number[]; boxes?: Box[] }[];
}

export const SEG_NAMES = ['배경', '동그라미', '네모', '세모'];

/** T8: 도형 장면(기본 32×32, 흑백) + 픽셀마다 정답. 도형끼리 겹칠 수 있고 나중에 그린 것이 위 */
export function generateSegmentation({ n, size = 32, maxObjects = 3, seed = 1, noise = 0.05 }: { n: number; size?: number; maxObjects?: number; seed?: number; noise?: number }): SegmentationDataset {
  if (!(n >= 1 && n <= 10000)) throw new EngineError('BAD_CONFIG', '그림 개수는 1~10000 사이여야 해요.');
  const S = Math.max(16, Math.min(64, Math.round(size)));
  const rng = new Rng(seed);
  const rows: SegmentationDataset['rows'] = [];
  for (let i = 0; i < n; i++) {
    const x = new Float32Array(S * S);
    const mask = new Uint8Array(S * S);
    const k = 1 + rng.int(Math.max(1, maxObjects));
    const boxes: Box[] = [];
    for (let o = 0; o < k; o++) {
      const kind = rng.int(3);
      const r = S * (0.1 + rng.next() * 0.12);
      const cx = r + rng.next() * (S - 2 * r);
      const cy = r + rng.next() * (S - 2 * r);
      // 도형마다 밝기가 달라 밝기만으로는 종류를 알 수 없다
      const ink = 0.5 + rng.next() * 0.5;
      for (let yy = 0; yy < S; yy++)
        for (let xx = 0; xx < S; xx++)
          if (inside(kind, xx + 0.5, yy + 0.5, cx, cy, r)) {
            x[yy * S + xx] = ink;
            mask[yy * S + xx] = kind + 1;
          }
      boxes.push({ x: (cx - r) / S, y: (cy - r) / S, w: (2 * r) / S, h: (2 * r) / S, cls: kind });
    }
    for (let p = 0; p < x.length; p++) x[p] = Math.min(1, Math.max(0, x[p] + rng.normal() * noise));
    rows.push({ x, y: boxes[0].cls, mask, boxes });
  }
  return { kind: 'segmentation', name: `도형 분할 ${n}장 (${S}×${S})`, width: S, height: S, channels: 1, classNames: SEG_NAMES.slice(), rows };
}

// ===================== T11 낱말 =====================

export interface WordCorpus {
  kind: 'words';
  name: string;
  vocab: string[];
  counts: number[];
  sentences: number[][];
}

export const UNK = '?';

/** 띄어쓰기 기준 낱말 나누기. 조사·문장 부호는 그대로 붙여 둔다 ("학교에서", "찼다." 가 한 낱말). 줄 하나 = 문장 하나 */
export function textToWords(text: string | string[], { minCount = 1, name = '낱말 묶음' }: { minCount?: number; name?: string } = {}): WordCorpus {
  const lines = Array.isArray(text) ? text : text.split(/\n/);
  const toks = lines.map((l) => l.split(/\s+/).filter(Boolean)).filter((t) => t.length);
  if (!toks.length) throw new EngineError('NO_DATA', '낱말이 하나도 없어요.');
  const cnt = new Map<string, number>();
  for (const t of toks) for (const w of t) cnt.set(w, (cnt.get(w) ?? 0) + 1);
  const keep = [...cnt.entries()].filter(([, c]) => c >= minCount).sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  const vocab = keep.map(([w]) => w);
  const counts = keep.map(([, c]) => c);
  const hasUnk = keep.length < cnt.size;
  if (hasUnk) {
    vocab.push(UNK);
    counts.push([...cnt.values()].filter((c) => c < minCount).reduce((a, b) => a + b, 0));
  }
  const id = new Map(vocab.map((w, i) => [w, i]));
  const sentences = toks.map((t) => t.map((w) => id.get(w) ?? id.get(UNK)!));
  return { kind: 'words', name, vocab, counts, sentences };
}

// ===================== T12 날짜 =====================

export interface Seq2SeqDataset {
  kind: 'seq2seq';
  name: string;
  srcVocab: string[];
  tgtVocab: string[];
  /** 글자 번호. tgt 끝에 END(번호 0) */
  pairs: { src: number[]; tgt: number[] }[];
  srcText: string[];
  tgtText: string[];
}

export const S2S_END = '■';
export const DATE_FORMATS = ['ko', 'ko_short', 'dot', 'slash_dmy', 'slash_ymd', 'ko_md_y'];

function fmtDate(f: string, y: number, m: number, d: number) {
  const p = (v: number) => String(v).padStart(2, '0');
  switch (f) {
    case 'ko':
      return `${y}년 ${m}월 ${d}일`;
    case 'ko_short':
      return `${String(y).slice(2)}년 ${m}월 ${d}일`;
    case 'dot':
      return `${y}.${m}.${d}`;
    case 'slash_dmy':
      return `${p(d)}/${p(m)}/${y}`;
    case 'slash_ymd':
      return `${y}/${p(m)}/${p(d)}`;
    case 'ko_md_y':
      return `${m}월 ${d}일, ${y}년`;
    default:
      throw new EngineError('BAD_CONFIG', `날짜 형식 '${f}'은(는) 없어요. (${DATE_FORMATS.join(', ')})`);
  }
}

/** T12: 여러 형식의 날짜 → "YYYY-MM-DD". 연도 1950~2049 (ko_short 는 50~99 → 19xx, 00~49 → 20xx) */
export function generateDateTask({ n, seed = 1, formats = DATE_FORMATS }: { n: number; seed?: number; formats?: string[] }): Seq2SeqDataset {
  if (!(n >= 2 && n <= 20000)) throw new EngineError('BAD_CONFIG', '문제 수는 2~20000 사이여야 해요.');
  formats.forEach((f) => fmtDate(f, 2000, 1, 1));
  const rng = new Rng(seed);
  const days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  const srcText: string[] = [];
  const tgtText: string[] = [];
  for (let i = 0; i < n; i++) {
    const y = 1950 + rng.int(100);
    const m = 1 + rng.int(12);
    const leap = (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0;
    const d = 1 + rng.int(m === 2 && leap ? 29 : days[m - 1]);
    srcText.push(fmtDate(formats[rng.int(formats.length)], y, m, d));
    tgtText.push(`${y}-${String(m).padStart(2, '0')}-${String(d).padStart(2, '0')}`);
  }
  const vocabOf = (texts: string[]) => [S2S_END, ...[...new Set(texts.join(''))].sort()];
  const srcVocab = vocabOf(srcText);
  const tgtVocab = vocabOf(tgtText);
  const enc = (v: string[], t: string) => [...t].map((c) => v.indexOf(c));
  return {
    kind: 'seq2seq',
    name: `날짜 형식 바꾸기 ${n}개`,
    srcVocab,
    tgtVocab,
    pairs: srcText.map((s, i) => ({ src: enc(srcVocab, s), tgt: [...enc(tgtVocab, tgtText[i]), 0] })),
    srcText,
    tgtText,
  };
}

export function splitPairs(d: Seq2SeqDataset, ratio = 0.8, seed = 42): { train: Seq2SeqDataset; test: Seq2SeqDataset } {
  const r = ratio > 1 ? ratio / 100 : ratio;
  const idx = new Rng(seed).shuffle(d.pairs.map((_, i) => i));
  const cut = Math.max(1, Math.min(idx.length - 1, Math.round(idx.length * r)));
  const pick = (ids: number[]): Seq2SeqDataset => ({ ...d, pairs: ids.map((i) => d.pairs[i]), srcText: ids.map((i) => d.srcText[i]), tgtText: ids.map((i) => d.tgtText[i]) });
  return { train: pick(idx.slice(0, cut)), test: pick(idx.slice(cut)) };
}
