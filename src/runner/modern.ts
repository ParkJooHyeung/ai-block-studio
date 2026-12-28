/**
 * 엔진 v0.5 블록: 역사 트랙 나머지와 현대 모델 트랙 묶음 A
 * (T2 AlexNet, T11 Word2Vec, T12 어텐션, T13 트랜스포머, T17 GAN, T18 디퓨전, T22 BPE, T23 규모의 법칙).
 * runner.ts 가 execTrack 보다 먼저 부른다. 처리했으면 true.
 */
import type { Dataset, ModelHandle, PixelDataset, SequenceDataset, StepInfo, TabularDataset } from '../engine/types';
import { rawEngine } from '../engine';
import type { PlanStep } from './plan';
import { countBoxes, showDet, type DetState, type TrackCtx, type TrackHooks } from './track';
import type { Box } from '../engine/types';
import type { LlmHandle, SamHandle, AsrHandle, VlmHandle } from '../../engine/src/pretrained/hf';
import type { MLEngine as MLEngineC, CaptionDataset, ShapeCaptionDataset, VideoDataset, SegmentationDataset, AudioClip, RagIndex, RagHit } from '../../engine/src/types';

// ---------- 엔진 v0.5 모양 (engine/src/types.ts 의 필요한 부분만) ----------
export interface WordCorpus { kind: 'words'; name: string; vocab: string[]; counts: number[]; sentences: number[][] }
export interface Seq2SeqDataset { kind: 'seq2seq'; name: string; srcVocab: string[]; tgtVocab: string[]; pairs: { src: number[]; tgt: number[] }[]; srcText: string[]; tgtText: string[] }
interface BPEResult { data: SequenceDataset; merges: { a: string; b: string; token: string; count: number }[]; vocabSize: number; avgTokens: number; avgChars: number }
interface SizeResult { size: { depth: number; dim: number; heads: number; context: number }; params: number; loss: number; valLoss?: number; ms: number }
interface V05Engine {
  generatePixels(kind: 'color_shapes', o: { n?: number; size?: number; seed?: number }): Promise<PixelDataset>;
  textToWords(text: string[], o?: { minCount?: number; name?: string }): Promise<WordCorpus>;
  generateDateTask(o: { n: number; seed?: number }): Promise<Seq2SeqDataset>;
  splitPairs(d: Seq2SeqDataset, ratio?: number, seed?: number): Promise<{ train: Seq2SeqDataset; test: Seq2SeqDataset }>;
  splitAny<T>(d: T, ratio: number, seed?: number): Promise<{ train: T; test: T }>;
  setBackend(name: 'webgl' | 'cpu'): Promise<string>;
  getBackend(): Promise<string>;
  bpe(text: string[], o?: { merges?: number; name?: string }): Promise<BPEResult>;
  trainSizes(data: SequenceDataset, sizes: { depth?: number; dim?: number; heads?: number; context?: number }[], o?: { epochs?: number; validation?: SequenceDataset; seed?: number; onProgress?: (r: SizeResult) => void }): Promise<SizeResult[]>;
  createModel(type: string, config: Record<string, unknown>): Promise<ModelHandle>;
  labelSentences(text: string[], task: 'animal', o?: { vocab?: string[]; seed?: number }): Promise<SequenceDataset>;
  configurePretrained?(o: { koGptUrl?: string }): Promise<void>;
  pretrained(name: string): Promise<ModelHandle>;
  generateArithTask(o: { digits?: number; mode?: 'direct' | 'steps'; op?: 'add'; seed?: number; n?: number }): Promise<SequenceDataset>;
  arithMode(d: SequenceDataset, mode: 'direct' | 'steps'): Promise<SequenceDataset>;
}
type V05Model = ModelHandle & {
  similar?(w: string, k?: number): Promise<{ word: string; score: number }[]>;
  analogy?(a: string, b: string, c: string, k?: number): Promise<{ word: string; score: number }[]>;
  translate?(text: string): Promise<{ output: string; attention?: number[][] }>;
  sample?(n: number, o?: { seed?: number; steps?: number }): Promise<{ images: number[][]; trajectory?: number[][][]; ms: number }>;
};

/** 결과 패널에 더하는 칸 */
export interface ModernResult {
  hfLoad?: { name: string; loadedMB: number; totalMB: number; done?: boolean; device?: string; loadMs?: number };
  llmText?: { prompt: string; text: string; running: boolean; tokensPerSec?: number; firstTokenMs?: number };
  nextTokens?: { prompt: string; items: { token: string; prob: number }[] };
  transcripts?: { word: string; text: string; ms: number; real: boolean }[];
  seg?: { items: { image: number[]; truth: number[]; pred?: number[] }[]; w: number; h: number; classNames: string[]; title: string };
  segScore?: { pixelAccuracy?: number; classIoU?: number[]; meanIoU?: number; classNames: string[] };
  captions?: { items: { image: number[]; text: string; truth?: string }[]; w: number; h: number; title: string; plain?: boolean };
  captionExamples?: { truth: string; caption: string }[];
  retrieved?: { text: string; items: { image: number[]; score: number; label: string }[]; w: number; h: number };
  video?: { videos: number[][]; w: number; h: number; frames: number; title: string };
  spacetime?: { video: number[]; w: number; h: number; frames: number; patch: number; tpatch: number; count: number; grid: [number, number, number] };
  rag?: { docs: number; question: string; hits: RagHit[]; prompt?: string };
  ragEval?: { hitAtK: Record<string, number>; k: number; missed: { q: string; answer: string; top: string[] }[]; total: number };
  cost?: { model: string; length: number; msPerSeq: number; accuracy?: number }[];
  queries?: { items: { image: number[]; preds: QueryPred[] }[]; w: number; h: number; classNames: string[] };
  mel?: { name: string; mel: number[][] }[];
  micClasses?: string[];
  rlRewards?: { step: number; reward: number }[];
  patches?: { image: number[]; w: number; h: number; patch: number };
  vitAttn?: { image: number[]; w: number; h: number; grid: [number, number]; heads: number[][] };
  fills?: { text: string; out: { position: number; candidates: { token: string; prob: number }[] }[] }[];
  recon?: { pairs: { orig: number[]; rec: number[] }[]; w: number; h: number; error?: number };
  latent?: { points: { x: number; y: number; label: number }[]; classNames?: string[]; title: string };
  latentGrid?: { grid: number[][][]; w: number; h: number };
  genImages?: { images: number[][]; w: number; h: number; title: string; score?: string };
  params?: { total: number; trainable: number; active: number; trainableRatio: number; activeRatio: number; loraRank: number; title: string };
  style?: { rate: number; samples: string[]; title: string }[];
  prefs?: { pairs: PreferencePair[]; pending: boolean };
  compare?: { before: string[]; after: string[]; beforeRate: number; afterRate: number };
  router?: { tokens: string[]; layers: { picks: number[][]; probs: number[][]; usage: number[] }[]; experts: number };
  arith?: { accuracy?: number; examples: { problem: string; output: string; correct: boolean }[]; byCarry?: { carry: boolean; count: number; accuracy: number }[]; mode?: string };
  sizes?: { bits: number; modelKB: number; params: number; accuracy?: number }[];
  probe?: { accuracy: number; labels: number; count: number };
  wordCounts?: { word: string; count: number }[];
  pairsPreview?: { src: string[]; tgt: string[]; total: number };
  embedding?: { points: { word: string; x: number; y: number; count: number }[]; highlight?: string[] };
  wordResults?: { kind: 'similar' | 'pair' | 'analogy'; query: string; items: { word: string; score: number }[] }[];
  attention?: { input: string[]; output: string[]; weights: number[][]; attn: boolean };
  translations?: { input: string; output: string }[];
  heads?: { tokens: string[]; attention: number[][][][] };
  tokens?: { merges: BPEResult['merges']; vocabSize: number; avgTokens: number; avgChars: number; samples: { text: string; pieces: string[] }[] };
  scaling?: { rows: { dim: number; params: number; loss: number; valLoss?: number; ms: number }[]; epochs: number; running?: boolean };
  samples?: { data: number[][]; generated: number[][]; label: string };
  diffusion?: { data: number[][]; T: number; generated?: number[][]; trajectory?: number[][][]; flow?: boolean };
  timing?: { rows: { epoch: number; ms: number; backend?: string }[]; backend?: string };
}

export interface PreferencePair { prompt: string; a: string; b: string; chosen: 'a' | 'b' | null }
/** '내가 고르기' 카드가 고른 결과를 실행 중인 블록에 돌려준다 */
export const prefBridge: { resolve: ((c: ('a' | 'b' | null)[]) => void) | null } = { resolve: null };
/** 한쪽만 '요.'로 끝날 때만 고른다 (둘 다 같으면 고르지 않음) */
export function autoPick(q: PreferencePair): 'a' | 'b' | null {
  const pa = /요\.\s*$/.test(q.a), pb = /요\.\s*$/.test(q.b);
  return pa === pb ? null : pa ? 'a' : 'b';
}

export interface ModernCtx {
  aug?: { augShift: number; augNoise: number };
  prefs?: PreferencePair[];
  styleBefore?: { rate: number; samples: string[] };
  koGptVocab?: string[];
  tpatch?: number;
  rag?: RagIndex;
  audio?: { classNames: string[]; clips: AudioClip[] };
  hf?: 'llm' | 'sam' | 'asr' | 'vlm';
  patch?: number;
  pretrainVocab?: string[];
  cond?: boolean;
  frozen?: boolean;
  paramsPending?: string;
  arithMode?: string;
  bpe?: BPEResult;
  diffSteps?: number;
  backend?: string;
}

const BASE = import.meta.env.BASE_URL;
interface ParamCountsT { total: number; trainable: number; active: number; trainableRatio: number; activeRatio: number; loraRank: number }
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

type EngC = MLEngineC;
/** v0.8 공개 모델은 크니까 한 번 내려받으면 다시 실행해도 그대로 쓴다 */
const HF_NAME: Record<string, 'llm' | 'sam' | 'asr' | 'vlm'> = { smollm2_135m: 'llm', sam_lite: 'sam', whisper_tiny: 'asr', florence2: 'vlm' };
const HF_LOADER = { llm: 'loadLLM', sam: 'loadSAM', asr: 'loadASR', vlm: 'loadVLM' } as const;
const HF_MB = { llm: 118, sam: 14, asr: 41, vlm: 215 };
const HF_TITLE = { llm: 'SmolLM2-135M', sam: 'SlimSAM', asr: 'whisper-tiny', vlm: 'Florence-2' };
const hfCache: { llm?: LlmHandle; sam?: SamHandle; asr?: AsrHandle; vlm?: VlmHandle } = {};
const setM = (h: TrackHooks, m: unknown) => h.setModel(m as ModelHandle);
function vc(h: TrackHooks, s: PlanStep): EngC {
  const e = rawEngine() as EngC | null;
  if (!e || typeof e.ragIndex !== 'function') h.fail(s, '이 블록은 새 엔진(v0.7)에서만 돌아가요. 주소에서 ?engine=mock 을 지우고 다시 열어 주세요.');
  return e as EngC;
}
type QueryPred = { query: number; box: { x: number; y: number; w: number; h: number }; cls: number; label?: string; score: number; noObject?: number };
/** 🎙 녹음 카드가 모은 소리 (낱말 → 녹음들) */
export const micStore = new Map<string, AudioClip[]>();
type Split<T> = { data: T; train?: T; test?: T };
function capOf(t: TrackCtx) { const d = t.ot?.data as unknown as { kind?: string } | undefined; return d?.kind === 'captions' ? (t.ot as unknown as Split<CaptionDataset & ShapeCaptionDataset>) : undefined; }
function segOf(t: TrackCtx) { const d = t.ot?.data as unknown as { kind?: string } | undefined; return d?.kind === 'segmentation' ? (t.ot as unknown as Split<SegmentationDataset>) : undefined; }
function vidOf(t: TrackCtx) { const d = t.ot?.data as unknown as { kind?: string } | undefined; return d?.kind === 'video' ? (t.ot as unknown as Split<VideoDataset>) : undefined; }

function v05(h: TrackHooks, s: PlanStep): V05Engine {
  const e = rawEngine() as V05Engine | null;
  if (!e || typeof e.textToWords !== 'function') h.fail(s, '이 블록은 새 엔진(v0.5)에서만 돌아가요. 주소에서 ?engine=mock 을 지우고 다시 열어 주세요.');
  return e as V05Engine;
}
function need<T>(h: TrackHooks, s: PlanStep, v: T | undefined | null, msg: string): T {
  if (v === undefined || v === null) h.fail(s, msg);
  return v as T;
}
function model(h: TrackHooks, s: PlanStep, msg = '먼저 모델을 만들고 학습해야 해요.'): V05Model {
  return need(h, s, h.getModel(), msg) as V05Model;
}
function points(ds: TabularDataset): number[][] { return ds.rows.map((r) => r.x.slice(0, 2)); }

/** BPE 합치기 규칙을 새 문장에 그대로 적용 (엔진과 같은 규칙: 띄어쓰기는 경계) */
export function bpeEncode(text: string, merges: BPEResult['merges']): string[] {
  let q = [...text];
  for (const m of merges) {
    const out: string[] = [];
    for (let i = 0; i < q.length; i++) {
      if (i < q.length - 1 && q[i] === m.a && q[i + 1] === m.b && q[i] !== ' ' && q[i + 1] !== ' ') { out.push(m.token); i++; } else out.push(q[i]);
    }
    q = out;
  }
  return q;
}

/** 순방향 노이즈: x_t = √ᾱ x + √(1−ᾱ) ε, β 는 1e-4 ~ 0.02 선형 (엔진과 같은 일정) */
export function forwardNoise(data: number[][], T: number, t: number, seed = 1): number[][] {
  let abar = 1;
  for (let i = 1; i <= t; i++) { const beta = 1e-4 + ((0.02 - 1e-4) * (i - 1)) / Math.max(1, T - 1); abar *= 1 - beta; }
  let st = seed * 9301 + 49297;
  const rnd = () => ((st = (st * 9301 + 49297) % 233280) / 233280);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(2 * Math.PI * rnd());
  return data.map((p) => p.map((v) => Math.sqrt(abar) * v + Math.sqrt(1 - abar) * gauss()));
}

/** 주성분 2개로 줄이기 (거듭제곱법) */
function pca2(X: number[][]): [number, number][] {
  const n = X.length, d = X[0]?.length ?? 0;
  const mean = Array(d).fill(0);
  X.forEach((r) => r.forEach((v, j) => { mean[j] += v / n; }));
  const C = X.map((r) => r.map((v, j) => v - mean[j]));
  const comps: number[][] = [];
  for (let c = 0; c < 2; c++) {
    let v = Array.from({ length: d }, (_, j) => Math.sin(j + 1 + c));
    for (let it = 0; it < 60; it++) {
      const w = Array(d).fill(0);
      for (const r of C) { const p = r.reduce((s2, x, j) => s2 + x * v[j], 0); r.forEach((x, j) => { w[j] += p * x; }); }
      for (const u of comps) { const dot = w.reduce((s2, x, j) => s2 + x * u[j], 0); u.forEach((x, j) => { w[j] -= dot * x; }); }
      const nrm = Math.sqrt(w.reduce((s2, x) => s2 + x * x, 0)) || 1;
      v = w.map((x) => x / nrm);
    }
    comps.push(v);
  }
  return C.map((r) => [r.reduce((s2, x, j) => s2 + x * comps[0][j], 0), r.reduce((s2, x, j) => s2 + x * comps[1][j], 0)]);
}

function cosine(a: number[], b: number[]) {
  let d = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return d / (Math.sqrt(na * nb) || 1);
}

function wordsOf(t: TrackCtx): WordCorpus | undefined {
  const d = t.ot?.data as unknown as WordCorpus | undefined;
  return d?.kind === 'words' ? d : undefined;
}
function pairsOf(t: TrackCtx): { data: Seq2SeqDataset; train?: Seq2SeqDataset; test?: Seq2SeqDataset } | undefined {
  const d = t.ot?.data as unknown as Seq2SeqDataset | undefined;
  return d?.kind === 'seq2seq' ? (t.ot as never) : undefined;
}

function compileTransformer(a: Record<string, unknown>) {
  return { depth: Number(a.DEPTH), heads: Number(a.HEADS), dim: Number(a.DIM), positional: a.POS !== 'off' };
}

export async function execModern(s: PlanStep, t: TrackCtx & { md?: ModernCtx }, h: TrackHooks): Promise<boolean> {
  const a = s.args;
  const md = (t.md ??= {});
  switch (s.op) {
    // ---------- 데이터 ----------
    case 'data_sample': {
      if (a.NAME === 'ko_polite') {
        const e = v05(h, s);
        let lines: string[] = [];
        try { const r = await fetch(`${BASE}content/high/datasets/history/ko_polite.json`); const j = await r.json(); lines = Array.isArray(j) ? j : j.sentences ?? j.lines ?? []; } catch { /* */ }
        if (!lines.length) h.fail(s, '존댓말 문장 파일을 불러오지 못했어요.');
        // 작은 한국어 GPT 가 앞 40문장을 이미 봤으므로 41번째부터 쓴다
        if (lines.length > 40) lines = lines.slice(40, 120);
        const ds = await (e as unknown as { textToSequences(t: string[], o: { vocab?: string[]; name?: string }): Promise<SequenceDataset> }).textToSequences(lines, { vocab: md.koGptVocab, name: '존댓말 문장' });
        h.clearTable();
        Object.assign(t, { sq: { data: ds }, px: undefined, ot: undefined, det: undefined, textLines: lines });
        h.preview(s.id, `문장 ${lines.length}개`);
        if (!md.koGptVocab) h.warn(s, "'작은 한국어 GPT'를 먼저 불러오면 그 모델의 글자 사전으로 바꿔요.");
        h.panel((p) => ({ ...p, sequence: { ds }, pixels: undefined, focus: 'data' }));
        return true;
      }
      if (a.NAME !== 'color_shapes') return false;
      const e = v05(h, s);
      h.preview(s.id, '만드는 중…');
      const ds = await e.generatePixels('color_shapes', { n: 2000, size: 16, seed: 7 }) // 16×16: GPU 없는 기기에서 5에폭이 2분 안에 (32×32 는 5분);
      h.clearTable();
      Object.assign(t, { px: { data: ds }, sq: undefined, ot: undefined, shifted: false, det: undefined });
      h.preview(s.id, `🖼 ${ds.rows.length}장 · ${ds.classNames.length}종`);
      h.panel((p) => ({ ...p, pixels: { ds, label: ds.name }, sequence: undefined, focus: 'data' }));
      return true;
    }
    case 'data_words': {
      const lines = need(h, s, t.textLines, "낱말 사전은 '짧은 한국어 문장' 같은 문장 데이터 다음에 놓아요.");
      const e = v05(h, s);
      const corpus = await e.textToWords(lines, { minCount: Number(a.MIN), name: '낱말 사전' });
      Object.assign(t, { ot: { data: corpus as unknown as Dataset }, sq: undefined, px: undefined });
      h.preview(s.id, `낱말 ${corpus.vocab.length}개`);
      const top = corpus.vocab.map((w, i) => ({ word: w, count: corpus.counts[i] })).sort((x, y) => y.count - x.count).slice(0, 40);
      h.panel((p) => ({ ...p, embedding: undefined, wordResults: [], wordCounts: top, focus: 'data' }));
      return true;
    }
    case 'data_date_task': {
      const e = v05(h, s);
      const ds = await e.generateDateTask({ n: Number(a.N), seed: 5 });
      h.clearTable();
      Object.assign(t, { ot: { data: ds as unknown as Dataset }, sq: undefined, px: undefined, det: undefined });
      h.preview(s.id, `${ds.pairs.length}쌍`);
      h.panel((p) => ({ ...p, pairsPreview: { src: ds.srcText.slice(0, 12), tgt: ds.tgtText.slice(0, 12), total: ds.pairs.length }, translations: [], attention: undefined, focus: 'data' }));
      return true;
    }
    case 'data_split': {
      if (!t.ot || t.px || t.sq) return false;
      const e = v05(h, s);
      const ratio = Number(a.RATIO) / 100;
      const d = t.ot.data as unknown as Seq2SeqDataset | WordCorpus;
      const sd = a.SEED != null && a.SEED !== '' && Number(a.SEED) !== 0 ? Number(a.SEED) : h.seed;
      const r = d.kind === 'seq2seq' ? await e.splitPairs(d, ratio, sd) : await e.splitAny(d, ratio, sd);
      t.ot = { data: t.ot.data, train: r.train as unknown as Dataset, ...(a.AS === 'val' ? { val: r.test as unknown as Dataset } : { test: r.test as unknown as Dataset }) };
      const n = (x: unknown) => ((x as Seq2SeqDataset).pairs ?? (x as WordCorpus).sentences ?? (x as { rows: unknown[] }).rows).length;
      h.preview(s.id, `훈련 ${n(r.train)} · ${a.AS === 'val' ? '검증' : '테스트'} ${n(r.test)}`);
      return true;
    }
    case 'tok_bpe': {
      const lines = need(h, s, t.textLines, "BPE는 '짧은 한국어 문장' 같은 문장 데이터 다음에 놓아요.");
      const e = v05(h, s);
      const r = await e.bpe(lines, { merges: Number(a.MERGES), name: `BPE ${a.MERGES}번` });
      md.bpe = r;
      t.sq = { data: r.data };
      t.trackMetrics.vocabSize = r.vocabSize;
      t.trackMetrics.avgTokens = r.avgTokens;
      h.preview(s.id, `사전 ${r.vocabSize} · 문장당 ${r.avgTokens.toFixed(2)}토큰`);
      const samples = lines.slice(0, 5).map((l) => ({ text: l, pieces: bpeEncode(l, r.merges) }));
      h.panel((p) => ({ ...p, tokens: { merges: r.merges, vocabSize: r.vocabSize, avgTokens: r.avgTokens, avgChars: r.avgChars, samples }, focus: 'chart' }));
      return true;
    }
    case 'vis_tokens': {
      const r = need(h, s, md.bpe, "먼저 '가장 흔한 쌍 합치기'로 토큰 사전을 만들어야 해요.");
      const text = String(a.TEXT ?? '');
      const pieces = bpeEncode(text, r.merges);
      h.preview(s.id, `${pieces.filter((x) => x !== ' ').length}토큰`);
      h.panel((p) => {
        const cur = p.tokens as ModernResult['tokens'];
        const samples = [{ text, pieces }, ...(cur?.samples ?? []).filter((x) => x.text !== text)].slice(0, 6);
        return { ...p, tokens: { ...(cur ?? { merges: r.merges, vocabSize: r.vocabSize, avgTokens: r.avgTokens, avgChars: r.avgChars }), samples }, focus: 'chart' };
      });
      return true;
    }
    case 'diff_noise': {
      const T = Number(a.STEPS);
      md.diffSteps = T;
      if (t.px || vidOf(t)) { h.preview(s.id, `T = ${T}`); return true; }
      const tab = need(h, s, h.table().train, '노이즈를 더할 점 데이터(또는 그림 데이터)를 먼저 만들어야 해요.');
      h.preview(s.id, `T = ${T}`);
      h.panel((p) => ({ ...p, diffusion: { data: points(tab), T }, focus: 'chart' }));
      return true;
    }

    // ---------- 모델 ----------
    case 'model_word2vec': {
      need(h, s, wordsOf(t), "낱말 벡터 모델 앞에 '낱말 사전 만들기'가 있어야 해요.");
      const e = v05(h, s);
      h.setModel(await e.createModel('word2vec', { dim: Number(a.DIM), window: Number(a.WINDOW), seed: h.seed }));
      return true;
    }
    case 'model_seq2seq': {
      need(h, s, pairsOf(t), "번역 모델 앞에 '날짜 바꾸기 과제' 같은 바꾸기 쌍 데이터가 있어야 해요.");
      const e = v05(h, s);
      h.setModel(await e.createModel('seq2seq', { hidden: Number(a.HIDDEN), attention: a.ATTN !== 'off', seed: h.seed }));
      return true;
    }
    case 'model_transformer': {
      const sq = need(h, s, t.sq, "트랜스포머 앞에 '짧은 한국어 문장' 같은 문장 데이터가 있어야 해요.");
      if (sq.data.task !== 'next') h.fail(s, '트랜스포머(GPT)는 다음 글자 맞히기 데이터로 학습해요.');
      const e = v05(h, s);
      h.setModel(await e.createModel('transformer', { ...compileTransformer(a), seed: h.seed }));
      return true;
    }
    case 'model_gan': {
      need(h, s, h.table().train, 'GAN 앞에 점 데이터(예: 원 위 8덩어리)가 있어야 해요.');
      const e = v05(h, s);
      h.setModel(await e.createModel('gan', { hidden: Math.max(Number(a.G), Number(a.D)), dim: 16, seed: h.seed }));
      return true;
    }
    case 'model_denoiser': {
      if (!t.px) need(h, s, h.table().train, '노이즈 예측 모델 앞에 점 데이터나 그림 데이터가 있어야 해요.');
      const e = v05(h, s);
      md.cond = false;
      h.setModel(await e.createModel('diffusion', { hidden: Number(a.UNITS), timesteps: md.diffSteps ?? 100, seed: h.seed, ...(t.px ? { conditional: false } : {}) }));
      return true;
    }

    // ---------- 학습 ----------
    case 'sys_backend': {
      const e = v05(h, s);
      const got = await e.setBackend(a.DEVICE === 'cpu' ? 'cpu' : 'webgl');
      md.backend = got;
      h.preview(s.id, got === 'cpu' ? '지금 CPU' : `지금 ${got === 'webgl' ? 'GPU (WebGL)' : got}`);
      if (got !== a.DEVICE) h.warn(s, '이 기기에서는 GPU를 쓸 수 없어서 CPU로 계산해요.');
      return true;
    }
    case 'train_gan': {
      const m = model(h, s, '먼저 GAN 모델 블록이 있어야 해요.');
      const tab = need(h, s, h.table().train, '학습할 점 데이터가 없어요.');
      const steps = Number(a.STEPS);
      const perEpoch = Math.max(1, Math.ceil(tab.rows.length / 64));
      const epochs = Math.max(1, Math.ceil(steps / perEpoch));
      const st = await m.fit(tab, {
        epochs, signal: h.signal,
        onStep: (info: StepInfo) => {
          h.pushHistory({ ...info, epoch: info.epoch * perEpoch });
          h.preview(s.id, `${Math.min(steps, info.epoch * perEpoch)}/${steps}번`);
        },
      });
      t.trackMetrics.steps = steps;
      (t as unknown as { lastFit?: StepInfo }).lastFit = st;
      return true;
    }
    case 'exp_scaling': {
      const sq = need(h, s, t.sq, "크기 비교 앞에 '짧은 한국어 문장' 같은 문장 데이터가 있어야 해요.");
      const inner = s.body?.DO ?? [];
      const tf = inner.find((x) => x.op === 'model_transformer');
      if (!tf) h.fail(s, "안쪽에 '트랜스포머' 블록을 넣어 기본 모양을 정해 주세요. 차원만 크기마다 바뀌어요.");
      const tr = inner.find((x) => x.op === 'train_epochs');
      const epochs = tr ? Number(tr.args.EPOCHS) : 5;
      inner.forEach((x) => h.highlight(x.id));
      const base = compileTransformer(tf!.args);
      const dims = String(a.SIZES ?? '').split(/[,\s]+/).map(Number).filter((x) => x > 0);
      if (!dims.length || dims.length > 6) h.fail(s, '크기는 쉼표로 1~6개 적어요. 예: 8,16,32');
      if (dims.some((d) => d % base.heads !== 0)) h.fail(s, `차원은 헤드 수(${base.heads})로 나누어떨어져야 해요.`);
      const e = v05(h, s);
      const rows: NonNullable<ModernResult['scaling']>['rows'] = [];
      h.panel((p) => ({ ...p, scaling: { rows: [], epochs, running: true }, focus: 'chart' }));
      const res = await e.trainSizes(sq.train ?? sq.data, dims.map((dim) => ({ depth: base.depth, heads: base.heads, dim })), {
        epochs, validation: sq.test ?? sq.val, seed: h.seed,
        onProgress: (r) => {
          rows.push({ dim: r.size.dim, params: r.params, loss: r.loss, valLoss: r.valLoss, ms: r.ms });
          h.preview(s.id, `${rows.length}/${dims.length} 크기`);
          h.panel((p) => ({ ...p, scaling: { rows: [...rows], epochs, running: rows.length < dims.length }, focus: 'chart' }));
        },
      });
      const last = res[res.length - 1];
      t.trackMetrics.loss = last.loss;
      t.trackMetrics.params = last.params;
      if (last.valLoss !== undefined) t.trackMetrics.valLoss = last.valLoss;
      h.panel((p) => ({ ...p, scaling: { rows: res.map((r) => ({ dim: r.size.dim, params: r.params, loss: r.loss, valLoss: r.valLoss, ms: r.ms })), epochs, running: false }, focus: 'chart' }));
      h.preview(s.id, `가장 큰 모델 손실 ${last.loss.toFixed(2)}`);
      return true;
    }

    // ---------- 평가·보기 ----------
    case 'eval_time': {
      const hist = ((t as unknown as { history?: StepInfo[] }).history ?? []).filter((x) => x.ms !== undefined);
      if (!hist.length) h.fail(s, '학습한 다음에 놓아요. 그림 모델(합성곱)의 에폭마다 걸린 시간을 보여 줘요.');
      const avg = hist.reduce((x, y) => x + (y.ms ?? 0), 0) / hist.length;
      t.trackMetrics.epochMs = avg;
      const backend = hist[hist.length - 1].backend ?? md.backend;
      h.preview(s.id, `에폭당 ${Math.round(avg)}ms`);
      h.panel((p) => ({ ...p, timing: { rows: hist.map((x) => ({ epoch: x.epoch, ms: x.ms!, backend: x.backend })), backend }, focus: 'chart' }));
      return true;
    }
    case 'vis_embedding': {
      const m = model(h, s);
      if ((m.type as string) === 'contrastive') {
        const px = need(h, s, t.px, '그림 데이터가 없어요.');
        const ds = px.test ?? px.data;
        const sub = { ...ds, rows: ds.rows.slice(0, 500) };
        const emb = await (m as V05Model & { embeddings?(d: PixelDataset): Promise<number[][]> }).embeddings!(sub);
        const xy = pca2(emb);
        h.panel((p) => ({ ...p, latent: { points: xy.map(([x, y], i) => ({ x, y, label: sub.rows[i].y })), classNames: ds.classNames, title: '표현 지도 (이름표 없이 배운 표현을 2차원으로)' }, focus: 'chart' }));
        return true;
      }
      if ((m.type as string) === 'clip') {
        const c = need(h, s, capOf(t), '그림-설명 데이터가 없어요.');
        const ds = c.test ?? c.data;
        const rows = ds.rows.slice(0, 300);
        const emb = await (m as V05Model & { imageEmbeddings(d: { x: ArrayLike<number> }[]): Promise<number[][]> }).imageEmbeddings(rows);
        const xy = pca2(emb);
        h.panel((p) => ({ ...p, latent: { points: xy.map(([x, y], i) => ({ x, y, label: rows[i].y })), classNames: ds.classNames, title: '그림 임베딩 지도 (같은 색 = 같은 숫자, 문장과 같은 공간)' }, focus: 'chart' }));
        return true;
      }
      const ins = await m.inspect() as unknown as { projection?: NonNullable<ModernResult['embedding']>['points'] };
      const pts = need(h, s, ins.projection, '낱말 벡터 모델을 학습한 다음에 놓아요.');
      h.panel((p) => ({ ...p, embedding: { points: pts }, focus: 'chart' }));
      return true;
    }
    case 'eval_similar': {
      const m = model(h, s);
      if (typeof m.similar !== 'function') h.fail(s, '비슷한 낱말 찾기는 낱말 벡터 모델에서 써요.');
      const w = String(a.WORD).trim();
      const corpus = wordsOf(t);
      if (corpus && !corpus.vocab.includes(w)) h.fail(s, `'${w}'는 낱말 사전에 없어요. 데이터 표에서 자주 나온 낱말을 골라 보세요.`);
      const items = await m.similar!(w, Number(a.K));
      h.preview(s.id, items[0] ? `1위 ${items[0].word}` : '');
      addWord(h, { kind: 'similar', query: w, items }, items.map((x) => x.word).concat(w));
      return true;
    }
    case 'eval_pair': {
      const m = model(h, s);
      const corpus = need(h, s, wordsOf(t), "낱말 사전이 있어야 해요.");
      const A = String(a.A).trim(), B = String(a.B).trim();
      for (const w of [A, B]) if (!corpus.vocab.includes(w)) h.fail(s, `'${w}'는 낱말 사전에 없어요.`);
      const ins = await m.inspect() as unknown as { embeddings?: number[][] };
      const emb = need(h, s, ins.embeddings, '낱말 벡터 모델을 학습한 다음에 놓아요.');
      const sim = cosine(emb[corpus.vocab.indexOf(A)], emb[corpus.vocab.indexOf(B)]);
      t.trackMetrics.pairSimilarity = sim;
      h.preview(s.id, sim.toFixed(2));
      addWord(h, { kind: 'pair', query: `${A} · ${B}`, items: [{ word: B, score: sim }] }, [A, B]);
      return true;
    }
    case 'eval_analogy': {
      const m = model(h, s);
      if (typeof m.analogy !== 'function') h.fail(s, '낱말 계산은 낱말 벡터 모델에서 써요.');
      const [A, B, C] = [a.A, a.B, a.C].map((x) => String(x).trim());
      const corpus = wordsOf(t);
      for (const w of [A, B, C]) if (corpus && !corpus.vocab.includes(w)) h.fail(s, `'${w}'는 낱말 사전에 없어요.`);
      const items = await m.analogy!(A, B, C, 5);
      h.preview(s.id, items[0] ? `→ ${items[0].word}` : '');
      addWord(h, { kind: 'analogy', query: `${A} − ${B} + ${C}`, items }, [A, B, C, ...items.slice(0, 1).map((x) => x.word)]);
      return true;
    }
    case 'vis_attention':
    case 'eval_translate': {
      const m = model(h, s, '먼저 번역 모델을 학습해야 해요.');
      if (typeof m.translate !== 'function') h.fail(s, '이 블록은 번역 모델(seq2seq)에서 써요.');
      const pr = pairsOf(t);
      const text = s.op === 'eval_translate' ? String(a.TEXT) : (pr?.test ?? pr?.data)?.srcText[0] ?? '2026년 12월 21일';
      const r = await m.translate!(text);
      const attn = m.config.attention !== false;
      if (s.op === 'eval_translate') h.preview(s.id, `→ ${r.output}`);
      h.panel((p) => ({
        ...p,
        translations: s.op === 'eval_translate' ? [...((p.translations as ModernResult['translations']) ?? []), { input: text, output: r.output }].slice(-6) : p.translations,
        attention: r.attention ? { input: [...text], output: [...r.output], weights: r.attention, attn } : p.attention,
        focus: 'chart',
      }));
      if (s.op === 'vis_attention' && !r.attention) h.warn(s, '어텐션을 끈 모델이라 볼 어텐션 지도가 없어요.');
      return true;
    }
    case 'vis_attention_heads': {
      const m = model(h, s, '먼저 트랜스포머를 학습해야 해요.');
      if (m.type !== ('transformer' as never) && m.type !== ('vit' as never)) h.fail(s, '헤드별 어텐션은 트랜스포머에서 볼 수 있어요.');
      if ((m.type as string) === 'vit') {
        const px = need(h, s, t.px, '그림 데이터가 없어요.');
        const ds = px.test ?? px.data;
        const row = ds.rows[0];
        const ins = await m.inspect({ featureMapsFor: row.x } as never) as unknown as { attention?: number[][][][]; patchGrid?: [number, number] };
        const att = need(h, s, ins.attention, '어텐션을 꺼낼 수 없어요.');
        const last = att[att.length - 1];
        h.panel((p) => ({ ...p, vitAttn: { image: Array.from(row.x), w: ds.width, h: ds.height, grid: ins.patchGrid ?? [4, 4], heads: last.map((hd) => hd[0].slice(1)) }, focus: 'chart' }));
        return true;
      }
      const first = t.textLines?.[0] ?? '나는 아침에 공을 찼다.';
      const ins = await m.inspect({ statesFor: first.slice(0, 20) } as never) as unknown as { attention?: number[][][][]; tokens?: string[] };
      const att = need(h, s, ins.attention, '어텐션을 꺼낼 수 없어요.');
      h.panel((p) => ({ ...p, heads: { tokens: ins.tokens ?? [...first.slice(0, 20)], attention: att }, focus: 'chart' }));
      return true;
    }
    case 'vis_samples': {
      const m = model(h, s, '먼저 생성 모델을 학습해야 해요.');
      if (t.px) {
        if (typeof m.sample !== 'function') h.fail(s, '생성 결과는 생성 모델에서 볼 수 있어요.');
        const r = await m.sample!(16, { seed: h.seed });
        h.panel((p) => (p.genImages ? { ...p, focus: 'chart' } : { ...p, genImages: { images: r.images, w: t.px!.data.width, h: t.px!.data.height, title: '새로 만든 그림 16장' }, focus: 'chart' }));
        return true;
      }
      const tab = need(h, s, h.table().train, '점 데이터가 없어요.');
      if (typeof m.sample !== 'function') h.fail(s, '생성 결과는 GAN·디퓨전 같은 생성 모델에서 볼 수 있어요.');
      const r = await m.sample!(500, { seed: h.seed });
      h.panel((p) => ({ ...p, samples: { data: points(tab), generated: r.images, label: m.type.toUpperCase() }, focus: 'chart' }));
      return true;
    }
    case 'diff_sample': {
      const m = model(h, s, '먼저 노이즈 예측 모델을 학습해야 해요.');
      const vid = vidOf(t);
      if (vid) {
        const r = await (m as unknown as { sample(n: number, o?: { seed?: number }): Promise<{ videos: number[][]; motionScore: number; ms: number }> }).sample(Number(a.N), { seed: h.seed });
        t.trackMetrics.motionScore = r.motionScore;
        h.preview(s.id, `영상 ${r.videos.length}개 · 움직임 ${r.motionScore.toFixed(2)}`);
        h.panel((p) => ({ ...p, video: { videos: r.videos, w: vid.data.width, h: vid.data.height, frames: vid.data.frames, title: `만든 영상 (움직임 일관성 ${r.motionScore.toFixed(2)})` }, focus: 'chart' }));
        return true;
      }
      const tab = need(h, s, h.table().train, '점 데이터가 없어요.');
      if (typeof m.sample !== 'function') h.fail(s, '되돌리기는 디퓨전(노이즈 예측) 모델에서 써요.');
      const r = await m.sample!(Number(a.N), { seed: h.seed });
      h.preview(s.id, `${r.images.length}개 · ${Math.round(r.ms)}ms`);
      h.panel((p) => ({ ...p, diffusion: { data: points(tab), T: md.diffSteps ?? 100, generated: r.images, trajectory: r.trajectory }, samples: { data: points(tab), generated: r.images, label: '디퓨전' }, focus: 'chart' }));
      return true;
    }
    case 'vis_diffusion': {
      const tab = need(h, s, h.table().train, '점 데이터가 없어요.');
      h.panel((p) => ({ ...p, diffusion: { ...(p.diffusion as ModernResult['diffusion'] ?? {}), data: points(tab), T: md.diffSteps ?? 100 }, focus: 'chart' }));
      return true;
    }
    // ================= v0.6 묶음 B =================
    case 'vis_patches': {
      const px = need(h, s, t.px, '패치로 자를 그림 데이터(손글씨 숫자 등)를 먼저 불러와야 해요.');
      const ds = px.train ?? px.data;
      const row = ds.rows[0];
      h.panel((p) => ({ ...p, patches: { image: Array.from(row.x), w: ds.width, h: ds.height, patch: md.patch ?? 7 }, focus: 'chart' }));
      return true;
    }
    case 'model_vit': {
      need(h, s, t.px, 'ViT 앞에 그림 데이터(손글씨 숫자 등)가 있어야 해요.');
      const e = v05(h, s);
      md.patch = Number(a.PATCH);
      h.setModel(await e.createModel('vit', { patch: Number(a.PATCH), ...compileTransformer(a), seed: h.seed }));
      h.panel((p) => (p.patches ? { ...p, patches: { ...(p.patches as NonNullable<ModernResult['patches']>), patch: Number(a.PATCH) } } : p));
      return true;
    }
    case 'pretrain_lm': {
      const sq = need(h, s, t.sq, "사전학습 앞에 '짧은 한국어 문장' 같은 문장 데이터가 있어야 해요.");
      const e = v05(h, s);
      const m = await e.createModel('transformer', { objective: a.KIND === 'next' ? 'next' : 'mask', seed: h.seed });
      h.setModel(m);
      const epochs = Number(a.EPOCHS);
      // 사전학습은 문장 전체 길이(기본 문맥 40)로 다시 만든다: 짧은 창이면 뒤쪽 위치 정보를 못 배운다
      let pre: SequenceDataset = sq.train ?? sq.data;
      if (t.textLines) { pre = await (e as unknown as { textToSequences(t: string[], o: { name?: string }): Promise<SequenceDataset> }).textToSequences(t.textLines, { name: '사전학습 문장' }); t.sq = { data: pre }; }
      await m.fit(pre, { epochs, signal: h.signal, onStep: (st) => { h.pushHistory(st); h.preview(s.id, `${st.epoch}/${epochs} · 손실 ${st.loss?.toFixed(2)}`); } });
      md.pretrainVocab = sq.data.vocab;
      return true;
    }
    case 'eval_fill': {
      const m = model(h, s, "먼저 '사전학습'으로 빈칸 맞히기 모델을 만들어야 해요.") as V05Model & { fillMask?(t: string, k?: number): Promise<{ position: number; candidates: { token: string; prob: number }[] }[]> };
      if (typeof m.fillMask !== 'function' || (m.config as { objective?: string }).objective !== 'mask') h.fail(s, "빈칸 맞히기는 '빈칸 맞히기 (BERT)'로 사전학습한 모델에서 써요.");
      const raw = String(a.TEXT);
      const text = raw.replace(/\[\?\]|\?/g, '_');
      const out = await m.fillMask!(text, 5);
      h.preview(s.id, out[0]?.candidates[0] ? `→ ${out[0].candidates[0].token}` : '');
      h.panel((p) => ({ ...p, fills: [...((p.fills as ModernResult['fills']) ?? []), { text: raw, out }].slice(-4), focus: 'chart' }));
      return true;
    }
    case 'data_label_task': {
      const lines = need(h, s, t.textLines, "문장 분류 과제는 '짧은 한국어 문장' 데이터 다음에 놓아요.");
      const e = v05(h, s);
      const ds = await e.labelSentences(lines, 'animal', { vocab: md.pretrainVocab ?? t.sq?.data.vocab, seed: 3 });
      t.sq = { data: ds };
      h.clearTable();
      const pos = ds.labels?.filter((x) => x === 1).length ?? 0;
      h.preview(s.id, `${ds.sequences.length}문장 (동물 ${pos})`);
      h.panel((p) => ({ ...p, sequence: { ds }, focus: 'data' }));
      return true;
    }
    case 'model_finetune': {
      const m = model(h, s, "먼저 '사전학습' 블록으로 모델을 만들어야 해요.") as V05Model & { freeze?(): void; unfreeze?(): void };
      if (m.type !== ('transformer' as never)) h.fail(s, '분류 머리는 사전학습한 트랜스포머에 붙여요.');
      if (a.FREEZE !== 'off') m.freeze?.(); else m.unfreeze?.();
      h.setModel(m);
      return true;
    }
    case 'model_vae': {
      need(h, s, t.px, 'VAE 앞에 그림 데이터(손글씨 숫자 등)가 있어야 해요.');
      const e = v05(h, s);
      h.setModel(await e.createModel('vae', { dim: Number(a.LATENT), hidden: Number(a.UNITS), kl: a.KL !== 'off', seed: h.seed }));
      return true;
    }
    case 'vis_recon': {
      const m = model(h, s, '먼저 VAE를 학습해야 해요.') as V05Model & { reconstruct?(x: number[] | Float32Array): Promise<number[]> };
      const px = need(h, s, t.px, '그림 데이터가 없어요.');
      if (typeof m.reconstruct !== 'function') h.fail(s, '복원 그림은 VAE에서 볼 수 있어요.');
      const ds = px.test ?? px.data;
      const pairs: { orig: number[]; rec: number[] }[] = [];
      for (const r of ds.rows.slice(0, 8)) pairs.push({ orig: Array.from(r.x), rec: await m.reconstruct!(r.x) });
      h.panel((p) => ({ ...p, recon: { pairs, w: ds.width, h: ds.height }, focus: 'chart' }));
      return true;
    }
    case 'vis_latent': {
      const m = model(h, s, '먼저 VAE를 학습해야 해요.') as V05Model & { latent?(d: PixelDataset): Promise<{ x: number; y: number; label: number }[]> };
      const px = need(h, s, t.px, '그림 데이터가 없어요.');
      if (typeof m.latent !== 'function') h.fail(s, '잠재 지도는 VAE에서 볼 수 있어요.');
      const ds = px.test ?? px.data;
      const pts = await m.latent!({ ...ds, rows: ds.rows.slice(0, 600) });
      h.panel((p) => ({ ...p, latent: { points: pts, classNames: ds.classNames, title: '잠재 지도 (앞 두 차원)' }, focus: 'chart' }));
      return true;
    }
    case 'gen_from_latent': {
      const m = model(h, s, '먼저 VAE를 학습해야 해요.');
      const px = need(h, s, t.px, '그림 데이터가 없어요.');
      const ins = await m.inspect() as unknown as { latentGrid?: number[][][] };
      const grid = need(h, s, ins.latentGrid, '잠재 지도 격자를 그릴 수 없어요. 잠재 차원을 2로 해 보세요.');
      h.panel((p) => ({ ...p, latentGrid: { grid, w: px.data.width, h: px.data.height }, focus: 'chart' }));
      return true;
    }
    case 'cond_label': {
      const m = model(h, s, "먼저 '노이즈 예측 모델' 블록이 있어야 해요.");
      if (m.type !== ('diffusion' as never)) h.fail(s, '조건은 디퓨전(노이즈 예측) 모델에 넣어요.');
      m.configure({ conditional: true } as never);
      md.cond = true;
      return true;
    }
    case 'diff_sample_cond': {
      const m = model(h, s, '먼저 노이즈 예측 모델을 학습해야 해요.') as V05Model & { condAccuracy?(label: number, o?: { n?: number; guidance?: number; seed?: number }): Promise<{ condAccuracy: number; diversity: number; images: number[][]; ms: number }> };
      const px = need(h, s, t.px, '그림 데이터가 없어요.');
      if (typeof m.condAccuracy !== 'function') h.fail(s, '조건 그리기는 그림 디퓨전 모델에서 써요.');
      if (!md.cond) h.warn(s, "'조건 넣기' 없이 학습한 모델이라 원하는 숫자를 고를 수 없어요.");
      const label = Number(a.LABEL), n = Number(a.N), guidance = Number(a.GUIDE);
      h.preview(s.id, '그리는 중…');
      const r = await m.condAccuracy!(label, { n, guidance, seed: h.seed });
      t.trackMetrics.condAccuracy = r.condAccuracy;
      h.preview(s.id, `숫자 ${label} 맞힌 비율 ${pct(r.condAccuracy)}`);
      h.panel((p) => ({ ...p, genImages: { images: r.images, w: px.data.width, h: px.data.height, title: `‘${label}’을 그려 줘 · 안내 강도 ${guidance}`, score: `분류기가 ${label}(으)로 본 비율 ${pct(r.condAccuracy)} · 다양성 ${r.diversity.toFixed(2)}` }, focus: 'chart' }));
      return true;
    }
    case 'model_pretrained': {
      if (HF_NAME[String(a.NAME)]) {
        const key = HF_NAME[String(a.NAME)];
        const eng = rawEngine() as Record<string, unknown> | null;
        const loader = eng?.[HF_LOADER[key]] as ((o: unknown) => Promise<unknown>) | undefined;
        const load = loader ?? ((await import('../../engine/src')) as unknown as Record<string, (o: unknown) => Promise<unknown>>)[HF_LOADER[key]];
        if (!hfCache[key]) {
          h.preview(s.id, '내려받기 준비 중…');
          try {
            // 엔진이 쓰는 Transformers.js 사본에 ort wasm 위치를 알려 준다 (앱 쪽 사본에 정하면 엔진은 jsdelivr 로 간다)
            const wasmPaths = import.meta.env.DEV ? '/node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist/' : new URL(`${BASE}ort-hf/`, location.href).href;
            const conf = (eng?.configureHf ?? ((await import('../../engine/src')) as unknown as Record<string, unknown>).configureHf) as ((o: unknown) => Promise<void>) | undefined;
            await conf?.({ wasmPaths });
          } catch { /* 엔진이 오류를 알려 준다 */ }
          const files = new Map<string, { loadedMB: number; totalMB: number }>();
          try {
            hfCache[key] = await load({
              onProgress: (p: { file: string; progress: number; loadedMB: number; totalMB: number }) => {
                files.set(p.file, { loadedMB: p.loadedMB, totalMB: p.totalMB });
                const got = [...files.values()].reduce((n, f) => n + f.loadedMB, 0), all = [...files.values()].reduce((n, f) => n + f.totalMB, 0);
                h.preview(s.id, `내려받는 중 ${got.toFixed(0)}/${Math.max(all, HF_MB[key]).toFixed(0)}MB`);
                h.panel((pp) => ({ ...pp, hfLoad: { name: HF_TITLE[key], loadedMB: got, totalMB: Math.max(all, HF_MB[key]) }, focus: 'chart' }));
              },
            }) as never;
          } catch (err) {
            h.fail(s, `모델을 내려받지 못했어요. 학교 인터넷에서 huggingface.co가 막혀 있지 않은지 확인해 주세요. (${String((err as Error)?.message ?? err).slice(0, 120)})`);
          }
        }
        const hd = hfCache[key] as { loadMs?: number; device?: string };
        h.setModel(undefined);
        md.hf = key;
        h.preview(s.id, `✔ ${HF_TITLE[key]} 준비됨 · ${hd.device ?? ''}`);
        h.panel((pp) => ({ ...pp, hfLoad: { name: HF_TITLE[key], loadedMB: HF_MB[key], totalMB: HF_MB[key], done: true, device: hd.device, loadMs: hd.loadMs }, focus: 'chart' }));
        return true;
      }
      if (a.NAME !== 'ko_gpt') return false;
      const e = v05(h, s);
      h.preview(s.id, '모델 내려받는 중…');
      await e.configurePretrained?.({ koGptUrl: `${BASE}models/ko_gpt.json` });
      const m = await e.pretrained('ko_gpt') as V05Model & { getVocab?(): Promise<string[]> | string[] };
      h.setModel(m);
      md.koGptVocab = await m.getVocab?.();
      const pc = await (m as V05Model & { paramCounts?(): Promise<ParamCountsT> | ParamCountsT }).paramCounts?.();
      h.preview(s.id, pc ? `매개변수 ${pc.total.toLocaleString()}개` : '준비됨');
      return true;
    }
    case 'lora_freeze': {
      const m = model(h, s, '먼저 사전학습 모델을 불러와야 해요.') as V05Model & { freeze?(): void };
      if (typeof m.freeze !== 'function') h.fail(s, '얼리기는 트랜스포머 모델에서 써요.');
      m.freeze!();
      md.frozen = true;
      h.preview(s.id, '🧊 얼림');
      return true;
    }
    case 'lora_adapter': {
      const m = model(h, s, '먼저 사전학습 모델을 불러와야 해요.') as V05Model & { addLoRA?(r: number): void };
      if (typeof m.addLoRA !== 'function') h.fail(s, 'LoRA 어댑터는 트랜스포머 모델에 붙여요.');
      if (!md.frozen) h.warn(s, "'가중치 얼리기'를 먼저 하면 어댑터만 학습해요. (어댑터를 붙이면 자동으로 얼려요)");
      m.addLoRA!(Number(a.RANK));
      h.preview(s.id, `랭크 ${a.RANK}`);
      return true;
    }
    case 'eval_trainable': {
      const m = model(h, s) as V05Model & { paramCounts?(): Promise<ParamCountsT> | ParamCountsT };
      if (typeof m.paramCounts !== 'function') h.fail(s, '파라미터 수 보기는 트랜스포머 모델에서 써요.');
      let pc: ParamCountsT | undefined;
      try { pc = await m.paramCounts!(); } catch { /* 학습 전에는 아직 몸통이 없다 */ }
      if (!pc || !Number.isFinite(pc.activeRatio) || !Number.isFinite(pc.trainableRatio)) { md.paramsPending = s.id; h.preview(s.id, '학습한 뒤에 셀게요'); return true; }
      showParams(h, s.id, t, pc);
      return true;
    }
    case 'eval_style':
    case 'eval_preference': {
      const m = model(h, s) as V05Model & { styleRate?(o?: { seed?: number }): Promise<{ rate: number; samples: string[] }> };
      if (typeof m.styleRate !== 'function') h.fail(s, '말투 비율은 한국어 GPT 모델에서 잴 수 있어요.');
      const r = await m.styleRate!({ seed: h.seed });
      if (s.op === 'eval_style') t.trackMetrics.styleRate = r.rate; else t.trackMetrics.preferenceWin = r.rate;
      h.preview(s.id, `존댓말 ${pct(r.rate)}`);
      h.panel((p) => ({ ...p, style: [...((p.style as ModernResult['style']) ?? []), { ...r, title: s.op === 'eval_style' ? '‘저는’으로 시작한 20문장' : '선호 학습 뒤 20문장' }].slice(-3), focus: 'chart' }));
      return true;
    }
    case 'pref_collect': {
      const m = model(h, s, "먼저 '작은 한국어 GPT'를 불러와야 해요.") as V05Model & { collectPreferences?(o: { n: number; mode: 'me' | 'auto'; seed?: number }): Promise<PreferencePair[]>; styleRate?(o?: { seed?: number }): Promise<{ rate: number; samples: string[] }> };
      if (typeof m.collectPreferences !== 'function') h.fail(s, '두 답 만들기는 한국어 GPT 모델에서 써요.');
      md.styleBefore = await m.styleRate?.({ seed: h.seed });
      const mode = a.MODE === 'auto' ? 'auto' : 'me';
      const pairs = await m.collectPreferences!({ n: Number(a.N), mode, seed: h.seed });
      if (mode === 'me') {
        const auto = (globalThis as { __autoPrefs?: boolean }).__autoPrefs;
        h.preview(s.id, '오른쪽에서 골라 주세요 ✋');
        h.panel((p) => ({ ...p, prefs: { pairs, pending: true }, focus: 'chart' }));
        const picks: ('a' | 'b' | null)[] = auto
          ? pairs.map(autoPick)
          : await new Promise((res, rej) => { prefBridge.resolve = res; h.signal.addEventListener('abort', () => rej(new Error('멈춤')), { once: true }); });
        prefBridge.resolve = null;
        pairs.forEach((q, i) => { q.chosen = picks[i]; });
      }
      md.prefs = pairs;
      h.panel((p) => ({ ...p, prefs: { pairs, pending: false } }));
      h.preview(s.id, `${pairs.filter((q) => q.chosen).length}/${pairs.length}쌍 고름`);
      return true;
    }
    case 'train_dpo': {
      const m = model(h, s) as V05Model & { dpo?(pairs: PreferencePair[], o: { beta: number; steps: number }): Promise<{ history: { step: number; loss: number; margin: number; accuracy: number }[]; ms: number }> };
      const pairs = need(h, s, md.prefs, "먼저 '두 답 만들고 고르기'로 선호 데이터를 모아야 해요.");
      if (typeof m.dpo !== 'function') h.fail(s, '선호 학습은 한국어 GPT 모델에서 써요.');
      const steps = Number(a.STEPS);
      h.preview(s.id, '학습 중…');
      const r = await m.dpo!(pairs.filter((q) => q.chosen), { beta: Number(a.BETA), steps });
      r.history.forEach((x) => h.pushHistory({ epoch: x.step, loss: x.loss, accuracy: x.accuracy }, true));
      h.preview(s.id, `${steps}번 · ${(r.ms / 1000).toFixed(1)}초`);
      return true;
    }
    case 'vis_compare': {
      const m = model(h, s) as V05Model & { styleRate?(o?: { seed?: number }): Promise<{ rate: number; samples: string[] }> };
      const before = need(h, s, md.styleBefore, "'두 답 만들고 고르기' 다음에 놓아요. 그때의 답을 학습 전 답으로 써요.");
      const after = await m.styleRate!({ seed: h.seed });
      h.panel((p) => ({ ...p, compare: { before: before.samples.slice(0, 8), after: after.samples.slice(0, 8), beforeRate: before.rate, afterRate: after.rate }, focus: 'chart' }));
      return true;
    }
    case 'model_moe': {
      const sq = need(h, s, t.sq, "전문가 혼합 모델 앞에 '짧은 한국어 문장' 같은 문장 데이터가 있어야 해요.");
      if (sq.data.task !== 'next') h.fail(s, '다음 글자 맞히기 데이터로 학습해요.');
      if (Number(a.TOPK) > Number(a.EXPERTS)) h.fail(s, '고르는 전문가 수는 전체 전문가 수보다 많을 수 없어요.');
      const e = v05(h, s);
      h.setModel(await e.createModel('transformer', { experts: Number(a.EXPERTS), topK: Number(a.TOPK), dim: Number(a.DIM), seed: h.seed }));
      return true;
    }
    case 'vis_router': {
      const m = model(h, s, '먼저 전문가 혼합 모델을 학습해야 해요.');
      const first = (t.textLines?.[0] ?? '나는 아침에 공을 찼다.').slice(0, 16);
      const ins = await m.inspect({ statesFor: first } as never) as unknown as { router?: NonNullable<ModernResult['router']>['layers']; tokens?: string[] };
      const router = need(h, s, ins.router, '라우터는 전문가 혼합(MoE) 모델에서 볼 수 있어요.');
      h.panel((p) => ({ ...p, router: { tokens: ins.tokens ?? [...first], layers: router, experts: router[0]?.usage.length ?? 0 }, focus: 'chart' }));
      return true;
    }
    case 'data_arith_task': {
      const e = v05(h, s);
      const ds = await e.generateArithTask({ digits: Number(a.DIGITS), mode: 'direct', op: 'add', seed: 9 });
      h.clearTable();
      Object.assign(t, { sq: { data: ds }, px: undefined, ot: undefined, det: undefined, textLines: undefined });
      h.preview(s.id, `${ds.sequences.length}문제`);
      h.panel((p) => ({ ...p, sequence: { ds }, pixels: undefined, focus: 'data' }));
      return true;
    }
    case 'train_mode': {
      const sq = need(h, s, t.sq, "먼저 '덧셈 과제' 데이터가 있어야 해요.");
      if (!(sq.data as SequenceDataset & { problems?: unknown }).problems) h.fail(s, '학습 방식은 덧셈 과제에서 바꿔요.');
      const e = v05(h, s);
      const mode = a.MODE === 'steps' ? 'steps' : 'direct';
      const conv = async (d?: SequenceDataset) => (d ? e.arithMode(d, mode) : d);
      t.sq = { data: (await conv(sq.data))!, train: await conv(sq.train), test: await conv(sq.test), val: await conv(sq.val) };
      md.arithMode = mode;
      h.preview(s.id, mode === 'steps' ? '예: 27+45=7+5=12,2+4+1=7,72' : '예: 27+45=72');
      h.panel((p) => ({ ...p, sequence: { ds: t.sq!.data }, focus: 'data' }));
      return true;
    }
    case 'train_rl': {
      const m = model(h, s, '먼저 트랜스포머를 학습해야 해요.') as V05Model & { trainRL?(d: SequenceDataset, o: { steps: number; seed?: number; onStep?: (x: { step: number; steps: number; reward: number; ms: number }) => void }): Promise<{ history: { step: number; reward: number }[]; ms: number }> };
      const sq = need(h, s, t.sq, '덧셈 과제 데이터가 없어요.');
      if (typeof m.trainRL !== 'function') h.fail(s, '보상 강화학습은 트랜스포머 모델에서 써요.');
      const steps = Number(a.STEPS);
      h.preview(s.id, '학습 중…');
      const live: { step: number; reward: number }[] = [];
      let lastDraw = 0;
      const r = await m.trainRL!(sq.train ?? sq.data, {
        steps, seed: h.seed,
        onStep: (x) => {
          live.push({ step: x.step, reward: x.reward });
          h.preview(s.id, `${Math.round((x.step / Math.max(1, x.steps)) * 100)}% · 보상 ${pct(x.reward)}`);
          const now = performance.now();
          if (now - lastDraw > 400) { lastDraw = now; h.panel((p) => ({ ...p, rlRewards: live.slice(), focus: 'chart' })); }
        },
      });
      const last = r.history[r.history.length - 1];
      h.preview(s.id, `보상 ${last ? pct(last.reward) : '-'} · ${(r.ms / 1000).toFixed(1)}초`);
      h.panel((p) => ({ ...p, rlRewards: r.history, focus: 'chart' }));
      return true;
    }
    case 'eval_accuracy': {
      const sq = t.sq;
      const m = h.getModel();
      if (!sq || !m || !(sq.data as SequenceDataset & { problems?: unknown }).problems) return false;
      const ds = sq.test ?? sq.val ?? sq.data;
      const r = await m.evaluate(ds) as unknown as { accuracy?: number; byCarry?: NonNullable<ModernResult['arith']>['byCarry']; examples?: NonNullable<ModernResult['arith']>['examples']; count: number };
      h.preview(s.id, r.accuracy !== undefined ? `${sq.test ? '테스트' : '훈련'} ${pct(r.accuracy)}` : '');
      if (r.accuracy !== undefined && sq.test) t.trackMetrics.testAccuracy = r.accuracy;
      h.panel((p) => ({ ...p, accuracy: { value: r.accuracy, on: sq.test ? '테스트' : '훈련', count: r.count }, arith: { accuracy: r.accuracy, examples: r.examples ?? [], byCarry: r.byCarry, mode: md.arithMode }, focus: 'chart' }));
      return true;
    }
    case 'quantize': {
      const m = model(h, s, '먼저 합성곱 신경망을 학습해야 해요.') as V05Model & { quantize?(bits: number): Promise<{ params: number; bits: number; modelKB: number }> };
      if (typeof m.quantize !== 'function') h.fail(s, '양자화는 합성곱 신경망(신경망 만들기 + 합성곱 층)에서 써요.');
      const r = await m.quantize!(Number(a.BITS));
      t.trackMetrics.modelKB = r.modelKB;
      h.preview(s.id, `${r.bits}비트 · ${r.modelKB.toFixed(1)}KB`);
      return true;
    }
    case 'eval_size': {
      const m = model(h, s) as V05Model & { sizeInfo?(): Promise<{ params: number; bits: number; modelKB: number }> | { params: number; bits: number; modelKB: number } };
      if (typeof m.sizeInfo !== 'function') h.fail(s, '모델 크기는 합성곱 신경망에서 볼 수 있어요.');
      const r = await m.sizeInfo!();
      t.trackMetrics.modelKB = r.modelKB;
      let acc: number | undefined;
      const ev = t.px?.test ?? t.px?.val;
      if (ev) { try { acc = (await m.evaluate(ev)).accuracy; } catch { /* */ } }
      h.preview(s.id, `${r.modelKB.toFixed(1)}KB`);
      h.panel((p) => ({ ...p, sizes: [...((p.sizes as ModernResult['sizes']) ?? []).filter((x) => x.bits !== r.bits), { ...r, accuracy: acc }].sort((x, y) => y.bits - x.bits), focus: 'chart' }));
      return true;
    }
    case 'aug_pair': {
      need(h, s, t.px, '변형을 만들 그림 데이터가 먼저 있어야 해요.');
      md.aug = { augShift: Number(a.SHIFT), augNoise: Number(a.NOISE) };
      h.preview(s.id, `±${a.SHIFT}칸 · 노이즈 ${a.NOISE}`);
      return true;
    }
    case 'model_contrastive': {
      need(h, s, t.px, '대조 학습 앞에 그림 데이터가 있어야 해요.');
      if (!md.aug) h.warn(s, "'같은 그림 두 변형 만들기'가 없어서 기본 변형(밀기 2, 노이즈 0.05)을 써요.");
      const e = v05(h, s);
      h.setModel(await e.createModel('contrastive', { dim: Number(a.DIM), ...(md.aug ?? {}), seed: h.seed }));
      return true;
    }
    case 'eval_linear_probe': {
      const m = model(h, s, '먼저 대조 학습 모델을 학습해야 해요.') as V05Model & { linearProbe?(tr: PixelDataset, te: PixelDataset, o: { n: number; seed?: number }): Promise<{ probeAccuracy: number; labels: number; count: number }> };
      const px = need(h, s, t.px, '그림 데이터가 없어요.');
      if (typeof m.linearProbe !== 'function') h.fail(s, '선형 평가는 대조 학습 모델에서 써요.');
      if (!px.test && !px.val) h.fail(s, "데이터를 '테스트용'으로 나눠야 평가할 수 있어요.");
      const r = await m.linearProbe!(px.train ?? px.data, (px.test ?? px.val)!, { n: Number(a.N), seed: h.seed });
      t.trackMetrics.probeAccuracy = r.probeAccuracy;
      h.preview(s.id, `이름표 ${r.labels}개로 ${pct(r.probeAccuracy)}`);
      h.panel((p) => ({ ...p, probe: { accuracy: r.probeAccuracy, labels: r.labels, count: r.count }, focus: 'chart' }));
      return true;
    }
    // ================= v0.7 묶음 C =================
    case 'detect_propose': {
      const px = need(h, s, t.px, '도형 장면 데이터가 있어야 해요.');
      const e = vc(h, s);
      const src = px.test ?? px.data;
      const images = src.rows.slice(0, 24);
      let ms = 0;
      const boxes: Box[][] = [];
      for (const img of images) {
        const r = await e.proposeRegions({ x: img.x, width: src.width, height: src.height, channels: src.channels } as never, { max: Number(a.MAX), seed: h.seed });
        boxes.push(r.boxes.map((b) => ({ ...b, score: 0 })) as Box[]);
        ms += r.ms;
      }
      const det: DetState = { images, boxes, stage: [], classNames: src.classNames, width: src.width, height: src.height, ms, checked: Number(a.MAX) };
      det.stage.push(`후보 영역 뽑기: 사진마다 최대 ${a.MAX}개, 모두 ${countBoxes(det)}개`);
      t.det = det;
      t.trackMetrics.windowsChecked = countBoxes(det) / Math.max(1, images.length);
      h.preview(s.id, `사진당 ${t.trackMetrics.windowsChecked.toFixed(0)}개`);
      showDet(h, det);
      return true;
    }
    case 'detect_classify': {
      const det = need(h, s, t.det, "먼저 '후보 영역 뽑기'로 후보 상자를 만들어야 해요.");
      const m = need(h, s, h.getModel(), "영역을 분류할 모델(예: '도형 분류기')이 있어야 해요.");
      const e = vc(h, s);
      let ms = 0, per = 0;
      const out: Box[][] = [];
      for (let i = 0; i < det.images.length; i++) {
        const r = await e.classifyRegions(m as never, { x: det.images[i].x, width: det.width, height: det.height, channels: 1 } as never, det.boxes[i] as never, { score: 0.5 });
        out.push(r.boxes as Box[]);
        ms += r.ms; per = r.perRegionMs;
      }
      const before = countBoxes(det);
      det.boxes = out;
      det.ms = (det.ms ?? 0) + ms;
      det.stage.push(`영역마다 분류: ${before}개 → 배경 빼고 ${countBoxes(det)}개 (영역당 ${per.toFixed(1)}ms)`);
      t.trackMetrics.detectMs = ms / Math.max(1, det.images.length);
      h.preview(s.id, `사진당 ${t.trackMetrics.detectMs.toFixed(0)}ms`);
      showDet(h, det);
      return true;
    }
    case 'data_segment': {
      const e = vc(h, s);
      const ds = await e.generateSegmentation({ n: Number(a.N), size: 24, seed: 13 }) /* 24×24: 학습 시간 약 0.56배 */;
      h.clearTable();
      Object.assign(t, { ot: { data: ds }, px: undefined, sq: undefined, det: undefined });
      h.preview(s.id, `${ds.rows.length}장`);
      h.panel((p) => ({ ...p, seg: { items: ds.rows.slice(0, 6).map((r) => ({ image: Array.from(r.x), truth: Array.from(r.mask) })), w: ds.width, h: ds.height, classNames: ds.classNames, title: '분할 데이터 (위 = 그림, 아래 = 픽셀마다 정답)' }, focus: 'chart' }));
      return true;
    }
    case 'model_unet': {
      need(h, s, segOf(t), "U-Net 앞에 '분할 데이터'가 있어야 해요.");
      setM(h, await vc(h, s).createModel('unet', { levels: Number(a.LEVELS), filters: Number(a.FILTERS), skip: a.SKIP !== 'off', seed: h.seed } as never));
      return true;
    }
    case 'vis_segment': {
      if (md.hf === 'sam') { if (!(t.trackMetrics.meanIoU >= 0)) h.warn(s, "'프롬프트로 분할' 블록 다음에 놓아요."); h.panel((p) => ({ ...p, focus: 'chart' })); return true; }
      const m = model(h, s, '먼저 U-Net을 학습해야 해요.') as V05Model & { segment?(x: ArrayLike<number>): Promise<number[][] | number[]> };
      const sg = need(h, s, segOf(t), '분할 데이터가 없어요.');
      if (typeof m.segment !== 'function') h.fail(s, '분할 지도는 U-Net에서 볼 수 있어요.');
      const ds = sg.test ?? sg.data;
      const items: { image: number[]; truth: number[]; pred: number[] }[] = [];
      for (const r of ds.rows.slice(0, 6)) items.push({ image: Array.from(r.x), truth: Array.from(r.mask), pred: ((await m.segment!(r.x)) as unknown[]).flat() as number[] });
      h.panel((p) => ({ ...p, seg: { items, w: ds.width, h: ds.height, classNames: ds.classNames, title: '분할 지도 (그림 · 정답 · 모델)' }, focus: 'chart' }));
      return true;
    }
    case 'eval_seg': {
      const m = model(h, s, '먼저 U-Net을 학습해야 해요.');
      const sg = need(h, s, segOf(t), '분할 데이터가 없어요.');
      const r = await m.evaluate((sg.test ?? sg.data) as never) as unknown as { accuracy?: number; pixelAccuracy?: number; classIoU?: number[]; meanIoU?: number };
      if (r.meanIoU !== undefined) t.trackMetrics.meanIoU = r.meanIoU;
      const pa = r.pixelAccuracy ?? r.accuracy;
      if (pa !== undefined) t.trackMetrics.pixelAccuracy = pa;
      h.preview(s.id, r.meanIoU !== undefined ? `평균 IoU ${r.meanIoU.toFixed(2)}` : '');
      h.panel((p) => ({ ...p, segScore: { pixelAccuracy: pa, classIoU: r.classIoU, meanIoU: r.meanIoU, classNames: sg.data.classNames }, focus: 'chart' }));
      return true;
    }
    case 'data_caption_pairs': {
      const e = vc(h, s);
      let ds: CaptionDataset | ShapeCaptionDataset;
      if (a.KIND === 'shapes') ds = await e.generateShapeCaptions({ n: 600, seed: 17 });
      else ds = await e.captionPairs(await h.engine.loadPixels!('digits') as never, { seed: 17 });
      h.clearTable();
      Object.assign(t, { ot: { data: ds }, px: undefined, sq: undefined, det: undefined });
      h.preview(s.id, `${ds.rows.length}쌍`);
      h.panel((p) => ({ ...p, captions: { items: ds.rows.slice(0, 8).map((r) => ({ image: Array.from(r.x), text: r.caption })), w: ds.width, h: ds.height, title: '그림-설명 짝' }, focus: 'chart' }));
      return true;
    }
    case 'model_clip': {
      need(h, s, capOf(t), "CLIP 앞에 '그림-설명 짝' 데이터가 있어야 해요.");
      setM(h, await vc(h, s).createModel('clip', { dim: Number(a.DIM), seed: h.seed } as never));
      return true;
    }
    case 'eval_retrieve': {
      const m = model(h, s, '먼저 CLIP을 학습해야 해요.') as V05Model & { retrieve?(text: string, d: unknown, k: number): Promise<{ index: number; score: number; label?: number; y?: number }[]> };
      const c = need(h, s, capOf(t), '그림-설명 데이터가 없어요.');
      if (typeof m.retrieve !== 'function') h.fail(s, '문장으로 그림 찾기는 CLIP 모델에서 써요.');
      const ds = c.test ?? c.data;
      const text = String(a.TEXT);
      const hits = await m.retrieve!(text, ds, 8);
      try { const r = await m.evaluate(ds as never) as unknown as { retrievalAccuracy?: number }; if (r.retrievalAccuracy !== undefined) t.trackMetrics.retrievalAccuracy = r.retrievalAccuracy; } catch { /* */ }
      h.preview(s.id, `${hits.length}장 찾음`);
      h.panel((p) => ({ ...p, retrieved: { text, items: hits.map((x) => { const row = ds.rows[x.index]; return { image: Array.from(row.x), score: x.score, label: row.caption ?? ds.classNames[row.y] }; }), w: ds.width, h: ds.height }, focus: 'chart' }));
      return true;
    }
    case 'eval_zero_shot': {
      const m = model(h, s, '먼저 CLIP을 학습해야 해요.');
      const c = need(h, s, capOf(t), '그림-설명 데이터가 없어요.');
      const ds = c.test ?? c.data;
      const r = await m.evaluate(ds as never) as unknown as { zeroShotAccuracy?: number; retrievalAccuracy?: number };
      if (r.zeroShotAccuracy !== undefined) t.trackMetrics.zeroShotAccuracy = r.zeroShotAccuracy;
      if (r.retrievalAccuracy !== undefined) t.trackMetrics.retrievalAccuracy = r.retrievalAccuracy;
      h.preview(s.id, r.zeroShotAccuracy !== undefined ? `제로샷 ${pct(r.zeroShotAccuracy)}` : '');
      h.panel((p) => ({ ...p, accuracy: { value: r.zeroShotAccuracy ?? 0, on: '테스트 (이름표 없이 문장과 비교)', count: ds.rows.length }, focus: 'chart' }));
      return true;
    }
    case 'model_flow': {
      need(h, s, h.table().train, '흐름 매칭 모델 앞에 점 데이터가 있어야 해요.');
      setM(h, await vc(h, s).createModel('flow', { hidden: Number(a.UNITS), seed: h.seed } as never));
      return true;
    }
    case 'flow_sample': {
      const m = model(h, s, '먼저 흐름 매칭 모델을 학습해야 해요.') as V05Model & { sample?(n: number, o: { steps?: number; keep?: number; seed?: number }): Promise<{ images: number[][]; paths?: number[][][]; ms: number }> };
      const tab = need(h, s, h.table().train, '점 데이터가 없어요.');
      if (typeof m.sample !== 'function') h.fail(s, '이 블록은 흐름 매칭 모델에서 써요.');
      const steps = Number(a.STEPS);
      const r = await m.sample!(Number(a.N), { steps, keep: 200, seed: h.seed });
      const frames: number[][][] = [];
      if (r.paths?.length) for (let k = 0; k < r.paths[0].length; k++) frames.push(r.paths.map((pth) => pth[k]));
      t.trackMetrics.sampleSteps = steps;
      try {
        const ev = await (m.evaluate as (d: unknown, o: unknown) => Promise<{ sampleError?: number; coverageError?: number }>)(tab, { steps });
        if (ev.coverageError !== undefined) t.trackMetrics.coverageError = ev.coverageError;
        if (ev.sampleError !== undefined) t.trackMetrics.sampleError = ev.sampleError;
      } catch { /* */ }
      h.preview(s.id, `${steps}걸음 · ${Math.round(r.ms)}ms`);
      h.panel((p) => ({ ...p, diffusion: { data: points(tab), T: steps, generated: r.images, trajectory: frames.length ? frames : undefined, flow: true }, samples: { data: points(tab), generated: r.images, label: `흐름 매칭 (${steps}걸음)` }, focus: 'chart' }));
      return true;
    }
    case 'vis_paths': {
      if (!t.trackMetrics.sampleSteps) h.warn(s, "'걸음으로 점 만들기' 다음에 놓으면 점이 지나간 길을 볼 수 있어요.");
      h.panel((p) => ({ ...p, focus: 'chart' }));
      return true;
    }
    case 'data_video': {
      const e = vc(h, s);
      const ds = await e.generateVideoShapes({ n: Number(a.N), frames: Number(a.FRAMES), seed: 21 });
      h.clearTable();
      Object.assign(t, { ot: { data: ds }, px: undefined, sq: undefined, det: undefined });
      h.preview(s.id, `${ds.rows.length}개 · ${ds.width}×${ds.height}×${ds.frames}`);
      h.panel((p) => ({ ...p, video: { videos: ds.rows.slice(0, 3).map((r) => Array.from(r.x)), w: ds.width, h: ds.height, frames: ds.frames, title: '움직이는 도형 영상' }, focus: 'chart' }));
      return true;
    }
    case 'vis_spacetime': {
      const v = need(h, s, vidOf(t), "먼저 '움직이는 도형 영상' 데이터가 있어야 해요.");
      const d = v.data;
      md.patch = Number(a.PATCH); md.tpatch = Number(a.TPATCH);
      const r = await vc(h, s).spacetimePatches({ width: d.width, height: d.height, frames: d.frames, patch: md.patch, tpatch: md.tpatch });
      t.trackMetrics.patchCount = r.patchCount;
      h.preview(s.id, `패치 ${r.patchCount}개`);
      h.panel((p) => ({ ...p, spacetime: { video: Array.from(d.rows[0].x), w: d.width, h: d.height, frames: d.frames, patch: md.patch!, tpatch: md.tpatch!, count: r.patchCount, grid: r.grid }, focus: 'chart' }));
      return true;
    }
    case 'model_video_denoiser': {
      need(h, s, vidOf(t), "영상 노이즈 예측 모델 앞에 '움직이는 도형 영상' 데이터가 있어야 해요.");
      setM(h, await vc(h, s).createModel('video_diffusion', { hidden: Number(a.UNITS), joint: a.JOINT !== 'off', timesteps: md.diffSteps ?? 50, ...(md.patch ? { patch: md.patch } : {}), ...(md.tpatch ? { tpatch: md.tpatch } : {}), seed: h.seed } as never));
      return true;
    }
    case 'vis_video': {
      h.panel((p) => ({ ...p, focus: 'chart' }));
      return true;
    }
    case 'rag_index': {
      const e = vc(h, s);
      if (a.EMB && a.EMB !== 'tfidf_char2') h.warn(s, '문장 인코더는 아직 준비 중이라 글자 조각(TF-IDF)으로 만들었어요.');
      const g = await (await fetch(`${BASE}content/high/glossary.json`)).json();
      const docs = await e.glossaryDocs(g);
      md.rag = await e.ragIndex(docs);
      h.preview(s.id, `문단 ${docs.length}개`);
      h.panel((p) => ({ ...p, rag: { docs: docs.length, question: '', hits: [] }, focus: 'chart' }));
      return true;
    }
    case 'rag_search': {
      const idx = need(h, s, md.rag, "먼저 '문단 사전 만들기'로 색인을 만들어야 해요.");
      const e = vc(h, s);
      const q = String(a.QUESTION ?? '').trim();
      if (!q) h.fail(s, '질문을 적어 주세요.');
      const k = Number(a.K);
      const hits = await e.ragSearch(idx, q, k);
      const ans = await e.ragAnswer(idx, q, k);
      t.trackMetrics.topK = k;
      h.preview(s.id, hits[0]?.title ? `1위 ${hits[0].title}` : '');
      h.panel((p) => ({ ...p, rag: { docs: (p as ModernResult).rag?.docs ?? 0, question: q, hits, prompt: ans.prompt }, focus: 'chart' }));
      return true;
    }
    case 'rag_eval': {
      const idx = need(h, s, md.rag, "먼저 '문단 사전 만들기'로 색인을 만들어야 해요.");
      const qs = await (await fetch(`${BASE}content/high/rag_questions.json`)).json() as { q: string; answer: string }[];
      const k = Number(a.K);
      const r = await vc(h, s).ragEval(idx, qs, [...new Set([1, 3, 5, k])].sort((x, y) => x - y));
      const hk = (r.hitAtK as Record<string, number>)[k];
      t.trackMetrics.hitAtK = hk;
      t.trackMetrics.topK = k;
      h.preview(s.id, `상위 ${k}개 안에 ${pct(hk)}`);
      h.panel((p) => ({ ...p, ragEval: { hitAtK: r.hitAtK as Record<string, number>, k, missed: r.missed, total: qs.length }, focus: 'chart' }));
      return true;
    }
    case 'model_ssm': {
      need(h, s, t.sq, "상태공간 모델 앞에 '기억 과제' 같은 순서 데이터가 있어야 해요.");
      setM(h, await vc(h, s).createModel('ssm', { state: Number(a.STATE), selective: a.SELECTIVE !== 'off', seed: h.seed } as never));
      return true;
    }
    case 'eval_cost': {
      const m = model(h, s);
      const sq = need(h, s, t.sq, '순서 데이터가 없어요.');
      const ds = sq.test ?? sq.data;
      const r = await m.evaluate(ds) as unknown as { msPerSeq?: number; accuracy?: number };
      const t0 = performance.now();
      if (r.msPerSeq === undefined) { await m.evaluate(ds); r.msPerSeq = (performance.now() - t0) / Math.max(1, ds.sequences.length); }
      t.trackMetrics.msPerSeq = r.msPerSeq;
      const name = m.type.toUpperCase();
      h.preview(s.id, `문장당 ${r.msPerSeq.toFixed(2)}ms`);
      h.panel((p) => ({ ...p, cost: [...((p as ModernResult).cost ?? []).filter((x) => x.model !== name), { model: name, length: Math.max(...ds.sequences.map((q) => q.length)), msPerSeq: r.msPerSeq!, accuracy: r.accuracy }], focus: 'chart' }));
      return true;
    }
    case 'model_detr': {
      const px = need(h, s, t.px, "DETR 앞에 '도형 장면' 데이터가 있어야 해요.");
      if (!px.data.rows[0]?.boxes) h.fail(s, '정답 상자가 있는 도형 장면 데이터로 학습해요.');
      const q = Number(a.QUERIES);
      let checkpoint: unknown;
      if (a.START !== 'scratch') {
        if (![3, 5, 8].includes(q)) h.fail(s, "미리 학습한 상태는 쿼리 3·5·8개만 있어요. 다른 개수는 시작을 '처음부터'로 바꿔 주세요.");
        h.preview(s.id, '미리 학습한 상태 불러오는 중…');
        const r = await fetch(`${BASE}models/detr_q${q}.json`).catch(() => undefined);
        if (!r?.ok) h.fail(s, '미리 학습한 DETR 파일을 받지 못했어요. 인터넷 연결을 확인하거나 시작을 ‘처음부터’로 바꿔 주세요.');
        checkpoint = await r!.json();
        h.preview(s.id, `✔ 30에폭 학습한 상태에서 시작`);
      }
      setM(h, await vc(h, s).createModel('detr', { queries: q, seed: h.seed, ...(checkpoint ? { checkpoint } : {}) } as never));
      return true;
    }
    case 'vis_queries': {
      const m = model(h, s, '먼저 DETR을 학습해야 해요.') as V05Model & { queryPredictions?(rows: { x: ArrayLike<number> }[]): Promise<QueryPred[][]> };
      const px = need(h, s, t.px, '도형 장면 데이터가 없어요.');
      if (typeof m.queryPredictions !== 'function') h.fail(s, '쿼리별 상자는 DETR 모델에서 볼 수 있어요.');
      const src = px.test ?? px.data;
      const rows = src.rows.slice(0, 4);
      const preds = await m.queryPredictions!(rows);
      h.panel((p) => ({ ...p, queries: { items: rows.map((r, i) => ({ image: Array.from(r.x), preds: preds[i] })), w: src.width, h: src.height, classNames: src.classNames }, focus: 'chart' }));
      return true;
    }
    case 'model_captioner': {
      need(h, s, capOf(t), "그림 설명 모델 앞에 '그림-설명 짝 (도형 장면)' 데이터가 있어야 해요.");
      setM(h, await vc(h, s).createModel('captioner', { tokens: Number(a.TOKENS), bridge: a.BRIDGE !== 'off', seed: h.seed } as never));
      return true;
    }
    case 'gen_caption': {
      if (md.hf === 'vlm' && hfCache.vlm) {
        const px = t.px ?? capOf(t);
        const ds = need(h, s, px, '설명할 그림 데이터가 있어야 해요.');
        const src = (ds as { test?: PixelDataset; data: PixelDataset }).test ?? (ds as { data: PixelDataset }).data;
        const rows = src.rows.slice(0, 4);
        const items: { image: number[]; text: string; truth?: string }[] = [];
        for (const r of rows) {
          const out = await hfCache.vlm.describe({ x: r.x, width: src.width, height: src.height, channels: src.channels } as never, '<CAPTION>');
          items.push({ image: Array.from(r.x), text: out.text, truth: (r as { caption?: string }).caption });
          h.panel((p) => ({ ...p, captions: { items: items.slice(), w: src.width, h: src.height, title: 'Florence-2가 쓴 설명 (영어, 회색 = 우리 데이터의 한국어 설명)', plain: true }, focus: 'chart' }));
        }
        return true;
      }
      const m = model(h, s, '먼저 그림 설명 모델을 학습해야 해요.') as V05Model & { caption?(rows: { x: ArrayLike<number> }[]): Promise<string[]> };
      const c = need(h, s, capOf(t), '그림-설명 데이터가 없어요.');
      if (typeof m.caption !== 'function') h.fail(s, '설명 쓰기는 그림 설명 모델에서 써요.');
      const ds = c.test ?? c.data;
      const rows = ds.rows.slice(0, 8);
      const caps = await m.caption!(rows);
      h.panel((p) => ({ ...p, captions: { items: rows.map((r, i) => ({ image: Array.from(r.x), text: caps[i], truth: r.caption })), w: ds.width, h: ds.height, title: '모델이 쓴 설명 (회색 = 정답)' }, focus: 'chart' }));
      return true;
    }
    case 'eval_caption': {
      const m = model(h, s, '먼저 그림 설명 모델을 학습해야 해요.');
      const c = need(h, s, capOf(t), '그림-설명 데이터가 없어요.');
      const ds = c.test ?? c.data;
      const r = await m.evaluate(ds as never) as unknown as { captionAccuracy?: number; kindAccuracy?: number; examples?: { truth: string; caption: string }[] };
      if (r.captionAccuracy !== undefined) t.trackMetrics.captionAccuracy = r.captionAccuracy;
      if (r.kindAccuracy !== undefined) t.trackMetrics.kindAccuracy = r.kindAccuracy;
      h.preview(s.id, r.captionAccuracy !== undefined ? `통째로 맞힘 ${pct(r.captionAccuracy)}` : '');
      h.panel((p) => ({ ...p, accuracy: { value: r.captionAccuracy ?? 0, on: `테스트 설명 문장 (종류만 보면 ${r.kindAccuracy !== undefined ? pct(r.kindAccuracy) : '-'})`, count: ds.rows.length }, captionExamples: r.examples, focus: 'chart' }));
      return true;
    }
    case 'data_mic': {
      const e = vc(h, s);
      const cls = String(a.CLASS ?? '').trim() || '소리';
      const au = (md.audio ??= { classNames: [], clips: [] });
      if (!au.classNames.includes(cls)) au.classNames.push(cls);
      const label = au.classNames.indexOf(cls);
      let clips = (micStore.get(cls) ?? []).map((c) => ({ ...c, label }));
      if (clips.length < 4) {
        clips = (await e.synthSpeech({ words: [cls], n: 24, seed: h.seed + label * 7 })).map((c) => ({ ...c, label }));
        h.warn(s, `‘${cls}’ 녹음이 없어 합성한 소리 ${clips.length}개를 대신 썼어요.`);
      }
      au.clips = [...au.clips.filter((c) => c.label !== label), ...clips];
      const ds = await e.audioToPixels(au.clips, { classNames: au.classNames, name: '마이크 소리 (멜 그림)' });
      h.clearTable();
      Object.assign(t, { px: { data: ds }, sq: undefined, ot: undefined, det: undefined });
      h.preview(s.id, `${clips.length}개`);
      h.panel((p) => ({ ...p, pixels: { ds, label: ds.name }, micClasses: [...au.classNames], focus: 'data' }));
      return true;
    }
    case 'vis_mel': {
      const au = need(h, s, md.audio, "먼저 '마이크 소리 모으기'가 있어야 해요.");
      const e = vc(h, s);
      const items: { name: string; mel: number[][] }[] = [];
      for (let i = 0; i < au.classNames.length; i++) {
        const c = au.clips.find((x) => x.label === i);
        if (c) items.push({ name: au.classNames[i], mel: (await e.melSpectrogram(c)).mel });
      }
      h.panel((p) => ({ ...p, mel: items, focus: 'chart' }));
      return true;
    }
    case 'vis_live': {
      if (!md.audio) return false;
      h.warn(s, '마이크로 실시간 듣기는 준비 중이에요. 지금은 모은 소리로 학습하고 평가만 해요.');
      return true;
    }
    // ================= v0.8 공개 사전학습 모델 (교사 시연) =================
    case 'gen_llm': {
      const llm = need(h, s, md.hf === 'llm' ? hfCache.llm : undefined, "먼저 '미리 학습된 모델' 블록에서 SmolLM2를 골라야 해요.");
      const prompt = String(a.PROMPT ?? '');
      let text = '';
      const r = await llm.generate(prompt, {
        maxNew: Number(a.N), temperature: Number(a.TEMP), topK: Number(a.TOPK),
        onToken: (tok) => { text += tok; h.panel((p) => ({ ...p, llmText: { prompt, text, running: true }, focus: 'chart' })); },
      });
      t.trackMetrics.tokensPerSec = r.tokensPerSec;
      t.trackMetrics.firstTokenMs = r.firstTokenMs;
      h.preview(s.id, `${r.tokens}토큰 · 초당 ${r.tokensPerSec.toFixed(1)}개`);
      h.panel((p) => ({ ...p, llmText: { prompt, text: r.text, running: false, tokensPerSec: r.tokensPerSec, firstTokenMs: r.firstTokenMs }, focus: 'chart' }));
      return true;
    }
    case 'vis_next_token': {
      const llm = need(h, s, md.hf === 'llm' ? hfCache.llm : undefined, "먼저 '미리 학습된 모델' 블록에서 SmolLM2를 골라야 해요.");
      const prompt = String(a.PROMPT ?? '');
      const top = await llm.nextToken(prompt, 10);
      h.panel((p) => ({ ...p, nextTokens: { prompt, items: top }, focus: 'chart' }));
      return true;
    }
    case 'seg_prompt': {
      const sam = need(h, s, md.hf === 'sam' ? hfCache.sam : undefined, "먼저 '미리 학습된 모델' 블록에서 경량 분할 모델을 골라야 해요.");
      const px = need(h, s, t.px, "분할할 그림 데이터('도형 장면')가 있어야 해요.");
      const src = px.test ?? px.data;
      const rows = src.rows.filter((r) => r.boxes?.length).slice(0, 4);
      if (!rows.length) h.fail(s, "정답 상자가 있는 '도형 장면' 데이터를 써요.");
      const W = src.width, H = src.height;
      const items: { image: number[]; truth: number[]; pred: number[] }[] = [];
      const ious: number[] = [];
      let enc = 0, dec = 0, n = 0;
      for (const r of rows) {
        const img = { x: r.x, width: W, height: H, channels: src.channels };
        const truth = new Array(W * H).fill(0), pred = new Array(W * H).fill(0);
        r.boxes!.forEach((b0, k) => {
          // 도형끼리 겹치지 않으므로 상자 안의 밝은 픽셀 = 그 물체의 정답 마스크
          for (let yy = Math.max(0, Math.floor(b0.y * H)); yy < Math.min(H, Math.ceil((b0.y + b0.h) * H)); yy++) for (let xx = Math.max(0, Math.floor(b0.x * W)); xx < Math.min(W, Math.ceil((b0.x + b0.w) * W)); xx++) if (Number(r.x[yy * W + xx]) > 0.5) truth[yy * W + xx] = k + 1;
        });
        for (let k = 0; k < r.boxes!.length; k++) {
          const b0 = r.boxes![k];
          const pad = 0.02;
          const b = { x: Math.max(0, b0.x - pad), y: Math.max(0, b0.y - pad), w: Math.min(1, b0.w + 2 * pad), h: Math.min(1, b0.h + 2 * pad) };
          const out = a.KIND === 'point' ? await sam.segmentPoint(img, { x: b0.x + b0.w / 2, y: b0.y + b0.h / 2 }) : await sam.segmentBox(img, b);
          enc += out.encodeMs; dec += out.decodeMs; n++;
          let inter = 0, uni = 0;
          for (let yy = 0; yy < H; yy++) for (let xx = 0; xx < W; xx++) {
            const pv = out.mask[yy]?.[xx] ? 1 : 0, tv = truth[yy * W + xx] === k + 1 ? 1 : 0;
            if (pv) pred[yy * W + xx] = k + 1;
            inter += pv & tv; uni += pv | tv;
          }
          ious.push(uni ? inter / uni : 0);
        }
        items.push({ image: Array.from(r.x), truth, pred });
        h.panel((p) => ({ ...p, seg: { items: items.slice(), w: W, h: H, classNames: ['배경', '물체 1', '물체 2', '물체 3'], title: `${a.KIND === 'point' ? '점' : '상자'} 프롬프트 분할 (그림 · 정답 · SAM 마스크)` }, focus: 'chart' }));
      }
      const mean = ious.reduce((x, y) => x + y, 0) / Math.max(1, ious.length);
      t.trackMetrics.meanIoU = mean;
      t.trackMetrics.encodeMs = enc / Math.max(1, rows.length);
      t.trackMetrics.decodeMs = dec / Math.max(1, n);
      h.preview(s.id, `평균 IoU ${mean.toFixed(2)} · 물체 ${n}개`);
      h.panel((p) => ({ ...p, segScore: { meanIoU: mean, classNames: [] }, focus: 'chart' }));
      return true;
    }
    case 'asr_transcribe': {
      const asr = need(h, s, md.hf === 'asr' ? hfCache.asr : undefined, "먼저 '미리 학습된 모델' 블록에서 whisper-tiny를 골라야 해요.");
      const au = md.audio;
      const clips = au ? au.classNames.map((name, i) => ({ name, clip: [...(micStore.get(name) ?? [])].pop() ?? au.clips.find((c) => c.label === i) })).filter((x) => x.clip) : [];
      if (!clips.length) h.fail(s, "먼저 '마이크 소리 모으기'로 소리를 모아야 해요.");
      const out: { word: string; text: string; ms: number; real: boolean }[] = [];
      for (const c of clips) {
        const r = await asr.transcribe(c.clip!.samples, c.clip!.sampleRate, { language: 'korean' });
        out.push({ word: c.name, text: r.text, ms: r.ms, real: (micStore.get(c.name)?.length ?? 0) > 0 });
      }
      h.preview(s.id, `${out.length}개 받아씀`);
      h.panel((p) => ({ ...p, transcripts: out, focus: 'chart' }));
      return true;
    }
    case 'vis_scaling': {
      h.panel((p) => ({ ...p, focus: 'chart' }));
      return true;
    }
  }
  return false;
}

function showParams(h: TrackHooks, id: string, t: TrackCtx, pc: ParamCountsT) {
  t.trackMetrics.trainableRatio = pc.trainableRatio;
  t.trackMetrics.activeRatio = pc.activeRatio;
  h.preview(id, `학습 ${pc.trainable.toLocaleString()} / 전체 ${pc.total.toLocaleString()} (${pct(pc.trainableRatio)})`);
  h.panel((p) => ({ ...p, params: { ...pc, title: pc.loraRank ? `LoRA 랭크 ${pc.loraRank}` : pc.activeRatio < 1 ? '전문가 혼합' : '모델' }, focus: 'chart' }));
}

/** 학습이 끝난 뒤: 학습 전에 놓인 '파라미터 수 보기'를 채운다 */
export async function afterTrainModern(t: TrackCtx & { md?: ModernCtx }, h: TrackHooks) {
  const id = t.md?.paramsPending;
  if (!id) return;
  const m = h.getModel() as (ModelHandle & { paramCounts?(): Promise<ParamCountsT> | ParamCountsT }) | undefined;
  try { const pc = await m?.paramCounts?.(); if (pc) { showParams(h, id, t, pc); t.md!.paramsPending = undefined; } } catch { /* */ }
}

function addWord(h: TrackHooks, r: NonNullable<ModernResult['wordResults']>[number], highlight: string[]) {
  h.panel((p) => ({
    ...p,
    wordResults: [...((p.wordResults as ModernResult['wordResults']) ?? []), r].slice(-6),
    embedding: p.embedding ? { ...(p.embedding as NonNullable<ModernResult['embedding']>), highlight } : p.embedding,
    focus: 'chart',
  }));
}

/** 실행이 끝난 뒤 v0.5 지표 (도전 카드) */
export async function modernMetrics(t: TrackCtx, m: ModelHandle | undefined, table?: TabularDataset): Promise<Record<string, number>> {
  const out: Record<string, number> = {};
  if (!m) return out;
  const type = m.type as string;
  try {
    if (type === 'seq2seq') {
      const pr = pairsOf(t);
      const ds = pr?.test ?? pr?.data;
      if (ds) {
        const r = await m.evaluate(ds as never) as { accuracy?: number; charAccuracy?: number };
        if (r.accuracy !== undefined) out.testAccuracy = r.accuracy;
        if (r.charAccuracy !== undefined) out.charAccuracy = r.charAccuracy;
      }
    }
    if ((type === 'gan' || type === 'diffusion') && table) {
      const r = await m.evaluate(table) as { sampleError?: number; modesCovered?: number };
      if (r.sampleError !== undefined) out.sampleError = r.sampleError;
      if (r.modesCovered !== undefined) out.modesCovered = r.modesCovered;
    }
    if (type === 'transformer' || type === 'cnn' || type === 'vit') {
      const ins = await m.inspect();
      if (ins.totalParams !== undefined) out.params = ins.totalParams;
      const pc = await (m as ModelHandle & { paramCounts?(): Promise<ParamCountsT> | ParamCountsT }).paramCounts?.();
      if (pc && Number.isFinite(pc.activeRatio)) { out.trainableRatio = pc.trainableRatio; out.activeRatio = pc.activeRatio; if (out.params === undefined) out.params = pc.total; }
    }
    if (type === 'vae' && t.px) {
      const r = await m.evaluate((t.px.test ?? t.px.data) as never) as { reconError?: number };
      if (r.reconError !== undefined) out.reconError = r.reconError;
    }
  } catch { /* 학습 전 */ }
  return out;
}

export { pct as modernPct };
