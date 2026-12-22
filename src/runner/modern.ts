/**
 * 엔진 v0.5 블록: 역사 트랙 나머지와 현대 모델 트랙 묶음 A
 * (T2 AlexNet, T11 Word2Vec, T12 어텐션, T13 트랜스포머, T17 GAN, T18 디퓨전, T22 BPE, T23 규모의 법칙).
 * runner.ts 가 execTrack 보다 먼저 부른다. 처리했으면 true.
 */
import type { Dataset, ModelHandle, PixelDataset, SequenceDataset, StepInfo, TabularDataset } from '../engine/types';
import { rawEngine } from '../engine';
import type { PlanStep } from './plan';
import type { TrackCtx, TrackHooks } from './track';

// ---------- 엔진 v0.5 모양 (engine/src/types.ts 의 필요한 부분만) ----------
export interface WordCorpus { kind: 'words'; name: string; vocab: string[]; counts: number[]; sentences: number[][] }
export interface Seq2SeqDataset { kind: 'seq2seq'; name: string; srcVocab: string[]; tgtVocab: string[]; pairs: { src: number[]; tgt: number[] }[]; srcText: string[]; tgtText: string[] }
interface BPEResult { data: SequenceDataset; merges: { a: string; b: string; token: string; count: number }[]; vocabSize: number; avgTokens: number; avgChars: number }
interface SizeResult { size: { depth: number; dim: number; heads: number; context: number }; params: number; loss: number; valLoss?: number; ms: number }
interface V05Engine {
  generatePixels(kind: 'color_shapes', o: { n?: number; seed?: number }): Promise<PixelDataset>;
  textToWords(text: string[], o?: { minCount?: number; name?: string }): Promise<WordCorpus>;
  generateDateTask(o: { n: number; seed?: number }): Promise<Seq2SeqDataset>;
  splitPairs(d: Seq2SeqDataset, ratio?: number, seed?: number): Promise<{ train: Seq2SeqDataset; test: Seq2SeqDataset }>;
  splitAny<T>(d: T, ratio: number, seed?: number): Promise<{ train: T; test: T }>;
  setBackend(name: 'webgl' | 'cpu'): Promise<string>;
  getBackend(): Promise<string>;
  bpe(text: string[], o?: { merges?: number; name?: string }): Promise<BPEResult>;
  trainSizes(data: SequenceDataset, sizes: { depth?: number; dim?: number; heads?: number; context?: number }[], o?: { epochs?: number; validation?: SequenceDataset; seed?: number; onProgress?: (r: SizeResult) => void }): Promise<SizeResult[]>;
  createModel(type: string, config: Record<string, unknown>): Promise<ModelHandle>;
}
type V05Model = ModelHandle & {
  similar?(w: string, k?: number): Promise<{ word: string; score: number }[]>;
  analogy?(a: string, b: string, c: string, k?: number): Promise<{ word: string; score: number }[]>;
  translate?(text: string): Promise<{ output: string; attention?: number[][] }>;
  sample?(n: number, o?: { seed?: number; steps?: number }): Promise<{ images: number[][]; trajectory?: number[][][]; ms: number }>;
};

/** 결과 패널에 더하는 칸 */
export interface ModernResult {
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
  diffusion?: { data: number[][]; T: number; generated?: number[][]; trajectory?: number[][][] };
  timing?: { rows: { epoch: number; ms: number; backend?: string }[]; backend?: string };
}

export interface ModernCtx {
  bpe?: BPEResult;
  diffSteps?: number;
  backend?: string;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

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
      if (a.NAME !== 'color_shapes') return false;
      const e = v05(h, s);
      h.preview(s.id, '만드는 중…');
      const ds = await e.generatePixels('color_shapes', { n: 2000, seed: 7 });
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
      const r = d.kind === 'seq2seq' ? await e.splitPairs(d, ratio, h.seed) : await e.splitAny(d, ratio, h.seed);
      t.ot = { data: t.ot.data, train: r.train as unknown as Dataset, ...(a.AS === 'val' ? { val: r.test as unknown as Dataset } : { test: r.test as unknown as Dataset }) };
      const n = (x: unknown) => ((x as Seq2SeqDataset).pairs ?? (x as WordCorpus).sentences).length;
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
      const tab = need(h, s, h.table().train, '노이즈를 더할 점 데이터를 먼저 만들어야 해요.');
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
      need(h, s, h.table().train, '노이즈 예측 모델 앞에 점 데이터가 있어야 해요.');
      const e = v05(h, s);
      h.setModel(await e.createModel('diffusion', { hidden: Number(a.UNITS), timesteps: md.diffSteps ?? 100, seed: h.seed }));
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
      const first = t.textLines?.[0] ?? '나는 아침에 공을 찼다.';
      const ins = await m.inspect({ statesFor: first.slice(0, 20) } as never) as unknown as { attention?: number[][][][]; tokens?: string[] };
      const att = need(h, s, ins.attention, '어텐션을 꺼낼 수 없어요.');
      h.panel((p) => ({ ...p, heads: { tokens: ins.tokens ?? [...first.slice(0, 20)], attention: att }, focus: 'chart' }));
      return true;
    }
    case 'vis_samples': {
      const m = model(h, s, '먼저 생성 모델을 학습해야 해요.');
      const tab = need(h, s, h.table().train, '점 데이터가 없어요.');
      if (typeof m.sample !== 'function') h.fail(s, '생성 결과는 GAN·디퓨전 같은 생성 모델에서 볼 수 있어요.');
      const r = await m.sample!(500, { seed: h.seed });
      h.panel((p) => ({ ...p, samples: { data: points(tab), generated: r.images, label: m.type.toUpperCase() }, focus: 'chart' }));
      return true;
    }
    case 'diff_sample': {
      const m = model(h, s, '먼저 노이즈 예측 모델을 학습해야 해요.');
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
    case 'vis_scaling': {
      h.panel((p) => ({ ...p, focus: 'chart' }));
      return true;
    }
  }
  return false;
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
    if (type === 'transformer' || type === 'cnn') {
      const ins = await m.inspect();
      if (ins.totalParams !== undefined) out.params = ins.totalParams;
    }
  } catch { /* 학습 전 */ }
  return out;
}

export { pct as modernPct };
