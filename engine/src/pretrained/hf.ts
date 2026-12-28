/**
 * v0.8 사전학습 모델 시연 (T31 SmolLM2, T34 SlimSAM, T35 Florence-2, T36 whisper-tiny).
 * Transformers.js v4 (@huggingface/transformers, Apache-2.0) 로 브라우저에서 바로 돌린다. 처음 부를 때 모델 파일을 내려받고 브라우저가 저장해 둔다.
 * 라이선스: SmolLM2 Apache-2.0, SlimSAM Apache-2.0, whisper-tiny Apache-2.0, Florence-2 MIT.
 * 학생이 학습하는 원리판이 아니라 "실제 큰 모델은 이렇게 한다" 를 보여 주는 시연이다.
 */
import { EngineError } from '../core/errors';
import type { Box, ImageInput } from '../types';
import type { PixelImage } from '../detect/scan';

/** 모델별 저장소, 정밀도, 내려받기 크기 (2026-12 Hugging Face 에서 잰 값, MB) */
export const HF_MODELS = {
  smollm2: { repo: 'HuggingFaceTB/SmolLM2-135M-Instruct', license: 'Apache-2.0', dtype: 'q4f16', downloadMB: 118, teacherOnly: true },
  slimsam: { repo: 'Xenova/slimsam-77-uniform', license: 'Apache-2.0', dtype: 'q8', downloadMB: 14, teacherOnly: false },
  whisper: { repo: 'Xenova/whisper-tiny', license: 'Apache-2.0', dtype: 'q8', downloadMB: 41, teacherOnly: true },
  florence2: { repo: 'onnx-community/Florence-2-base-ft', license: 'MIT', dtype: 'q4', downloadMB: 215, teacherOnly: true },
} as const;
export type HfModelName = keyof typeof HF_MODELS;

export interface HfOptions {
  /** 'webgpu' (있으면 빠름) | 'wasm' (어디서나). 기본: 브라우저면 webgpu 가 있을 때 webgpu, 아니면 wasm. Node 는 cpu */
  device?: 'webgpu' | 'wasm' | 'cpu';
  /** 정밀도 바꾸기 (기본은 HF_MODELS 의 dtype) */
  dtype?: string;
  /** 내려받기 진행 (0~1, 파일 이름) */
  onProgress?: (p: { file: string; progress: number; loadedMB: number; totalMB: number }) => void;
}

type TJS = typeof import('@huggingface/transformers');
let lib: Promise<TJS> | undefined;
async function tjs(): Promise<TJS> {
  lib ??= import('@huggingface/transformers').catch((e) => {
    lib = undefined;
    throw new EngineError('BAD_CONFIG', `사전학습 모델 도구(Transformers.js)를 불러오지 못했어요: ${String(e?.message ?? e)}`);
  });
  return lib;
}

/** 모델 파일 위치 바꾸기 (학교에서 내려받아 둔 사본 등). remoteHost 예: 'https://huggingface.co/' */
export async function configureHf(o: { remoteHost?: string; localModelPath?: string; allowRemote?: boolean; wasmPaths?: string }) {
  const { env } = await tjs();
  // ort wasm 위치: 정하지 않으면 Transformers.js 가 cdn.jsdelivr.net 에서 받는다 (학교망에서 막히기 쉬움)
  if (o.wasmPaths) {
    const wasm = env.backends.onnx.wasm as { wasmPaths?: string } | undefined;
    if (wasm) wasm.wasmPaths = o.wasmPaths;
  }
  if (o.remoteHost) env.remoteHost = o.remoteHost;
  if (o.localModelPath) env.localModelPath = o.localModelPath;
  if (o.allowRemote !== undefined) env.allowRemoteModels = o.allowRemote;
}

function isNode() {
  return typeof process !== 'undefined' && !!process.versions?.node && typeof window === 'undefined';
}

async function pickDevice(d?: HfOptions['device']) {
  if (d) return d;
  if (isNode()) return 'cpu';
  const gpu = (globalThis.navigator as unknown as { gpu?: { requestAdapter(): Promise<unknown> } })?.gpu;
  if (gpu && (await gpu.requestAdapter().catch(() => null))) return 'webgpu';
  return 'wasm';
}

function progressCb(o: HfOptions) {
  if (!o.onProgress) return undefined;
  return (p: { status: string; file?: string; progress?: number; loaded?: number; total?: number }) => {
    if (p.status === 'progress' && p.file) o.onProgress!({ file: p.file, progress: (p.progress ?? 0) / 100, loadedMB: (p.loaded ?? 0) / 1e6, totalMB: (p.total ?? 0) / 1e6 });
  };
}

async function common(name: HfModelName, o: HfOptions) {
  const device = await pickDevice(o.device);
  // webgpu 가 아니면 fp16 계열이 느리거나 안 돼서 정수 양자화로
  let dtype = o.dtype ?? HF_MODELS[name].dtype;
  if (!o.dtype && device !== 'webgpu' && dtype === 'q4f16') dtype = 'q4';
  return { device, dtype, progress_callback: progressCb(o) };
}

/** 엔진 그림 → RawImage (RGB) */
async function toRaw(image: ImageInput | PixelImage) {
  const { RawImage } = await tjs();
  if ('data' in image) {
    const rgb = new Uint8ClampedArray(image.width * image.height * 3);
    for (let i = 0; i < image.width * image.height; i++) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = image.data[i * 4 + c];
    return new RawImage(rgb, image.width, image.height, 3);
  }
  const C = image.channels ?? 1;
  const side = Math.round(Math.sqrt(image.x.length / C));
  const w = image.width ?? side;
  const h = image.height ?? side;
  const rgb = new Uint8ClampedArray(w * h * 3);
  for (let i = 0; i < w * h; i++) for (let c = 0; c < 3; c++) rgb[i * 3 + c] = Math.round(255 * Math.min(1, Math.max(0, C === 1 ? image.x[i] : image.x[i * 3 + c])));
  return new RawImage(rgb, w, h, 3);
}

const ms = (t0: number) => Math.round(performance.now() - t0);

// =============== T31 SmolLM2: 다음 토큰 확률과 생성 ===============

export interface LlmHandle {
  name: 'smollm2';
  loadMs: number;
  device: string;
  dtype: string;
  /** 다음 토큰 상위 k 개 (vis_next_token) */
  nextToken(prompt: string, k?: number): Promise<{ token: string; prob: number }[]>;
  /** 생성 (gen_llm: PROMPT, N, TEMP, TOPK). 기본은 이어 쓰기 (chat: true 면 질문-답 대화 형식). text 는 프롬프트 뒤에 바로 붙일 수 있게 앞 띄어쓰기를 살린다. firstTokenMs = 첫 토큰까지 */
  generate(prompt: string, o?: { maxNew?: number; temperature?: number; topK?: number; chat?: boolean; onToken?: (t: string) => void }): Promise<{ text: string; tokens: number; firstTokenMs: number; ms: number; tokensPerSec: number }>;
  dispose(): Promise<void>;
}

export async function loadLLM(o: HfOptions = {}): Promise<LlmHandle> {
  const t = await tjs();
  const c = await common('smollm2', o);
  const repo = HF_MODELS.smollm2.repo;
  const t0 = performance.now();
  const tokenizer = await t.AutoTokenizer.from_pretrained(repo, { progress_callback: c.progress_callback });
  const model = await t.AutoModelForCausalLM.from_pretrained(repo, c as never);
  const loadMs = ms(t0);
  const wrap = (prompt: string, chat: boolean) =>
    chat ? (tokenizer.apply_chat_template([{ role: 'user', content: prompt }], { tokenize: false, add_generation_prompt: true }) as string) : prompt;
  return {
    name: 'smollm2',
    loadMs,
    device: c.device,
    dtype: c.dtype,
    async nextToken(prompt, k = 10) {
      const inputs = tokenizer(prompt);
      const out = (await model(inputs)) as { logits: { dims: number[]; data: Float32Array } };
      const [, T, V] = out.logits.dims;
      const row = out.logits.data.subarray((T - 1) * V, T * V);
      let mx = -Infinity;
      for (const v of row) mx = Math.max(mx, v);
      let z = 0;
      for (const v of row) z += Math.exp(v - mx);
      const top: [number, number][] = [];
      row.forEach((v, i) => {
        if (top.length < k || v > top[top.length - 1][1]) {
          top.push([i, v]);
          top.sort((a, b) => b[1] - a[1]);
          if (top.length > k) top.pop();
        }
      });
      return top.map(([i, v]) => ({ token: tokenizer.decode([i]), prob: Math.exp(v - mx) / z }));
    },
    async generate(prompt, g = {}) {
      const text = wrap(prompt, g.chat ?? false);
      const inputs = tokenizer(text);
      const t1 = performance.now();
      let first = -1;
      let n = 0;
      const streamer = new t.TextStreamer(tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (s: string) => g.onToken?.(s),
        token_callback_function: () => {
          if (first < 0) first = ms(t1);
          n++;
        },
      } as never);
      const temp = g.temperature ?? 0.7;
      const outIds = (await model.generate({
        ...inputs,
        max_new_tokens: g.maxNew ?? 40,
        do_sample: temp > 0,
        temperature: temp > 0 ? temp : undefined,
        top_k: g.topK ?? 50,
        streamer,
      } as never)) as { tolist(): bigint[][] } & { dims: number[] };
      const all = outIds.tolist()[0].map(Number);
      const promptLen = (inputs.input_ids as { dims: number[] }).dims[1];
      const newIds = all.slice(promptLen);
      const total = ms(t1);
      // 새 토큰만 따로 풀면 앞 띄어쓰기가 사라져서, 전체를 풀고 프롬프트 부분을 뺀다
      const full = tokenizer.decode(all, { skip_special_tokens: true });
      const head = tokenizer.decode(all.slice(0, promptLen), { skip_special_tokens: true });
      const cont = full.startsWith(head) ? full.slice(head.length) : tokenizer.decode(newIds, { skip_special_tokens: true });
      return { text: cont, tokens: newIds.length || n, firstTokenMs: first, ms: total, tokensPerSec: (newIds.length || n) / Math.max(0.001, total / 1000) };
    },
    async dispose() {
      await model.dispose();
    },
  };
}

// =============== T34 SlimSAM: 상자를 주면 그 안의 물체 모양 ===============

export interface SamHandle {
  name: 'slimsam';
  loadMs: number;
  device: string;
  dtype: string;
  /**
   * 상자 프롬프트 분할: 상자(0~1 정규화, 왼쪽 위 x,y + w,h) 안의 물체 마스크 [행][열] (0/1, 원래 그림 크기).
   * 같은 그림을 다시 쓰면 그림 인코딩을 다시 하지 않는다 (encodeMs = 0).
   */
  segmentBox(image: ImageInput | PixelImage, box: Box | { x: number; y: number; w: number; h: number }): Promise<{ mask: number[][]; score: number; encodeMs: number; decodeMs: number }>;
  /** 점 프롬프트 (0~1) */
  segmentPoint(image: ImageInput | PixelImage, point: { x: number; y: number }): Promise<{ mask: number[][]; score: number; encodeMs: number; decodeMs: number }>;
  dispose(): Promise<void>;
}

export async function loadSAM(o: HfOptions = {}): Promise<SamHandle> {
  const t = await tjs();
  const c = await common('slimsam', o);
  const repo = HF_MODELS.slimsam.repo;
  const t0 = performance.now();
  const model = await t.SamModel.from_pretrained(repo, c as never);
  const processor = await t.AutoProcessor.from_pretrained(repo, { progress_callback: c.progress_callback });
  const loadMs = ms(t0);
  let cache: { key: unknown; inputs: Record<string, unknown>; emb: Record<string, unknown>; w: number; h: number } | undefined;

  async function prompt(image: ImageInput | PixelImage, p: { input_points?: number[][][]; input_labels?: number[][] }, within?: [number, number, number, number]) {
    let encodeMs = 0;
    if (!cache || cache.key !== image) {
      const raw = await toRaw(image);
      const t1 = performance.now();
      const inputs = (await (processor as unknown as (i: unknown) => Promise<Record<string, unknown>>)(raw)) as Record<string, unknown>;
      const emb = (await (model as unknown as { get_image_embeddings(i: unknown): Promise<Record<string, unknown>> }).get_image_embeddings(inputs)) as Record<string, unknown>;
      encodeMs = ms(t1);
      cache = { key: image, inputs, emb, w: raw.width, h: raw.height };
    }
    const t2 = performance.now();
    const pin = (await (processor as unknown as (i: unknown, o: unknown) => Promise<Record<string, unknown>>)(await toRaw(image), p)) as Record<string, unknown>;
    const out = (await (model as unknown as (i: unknown) => Promise<{ pred_masks: unknown; iou_scores: { data: Float32Array } }>)({ ...cache.emb, input_boxes: pin.input_boxes, input_points: pin.input_points, input_labels: pin.input_labels })) as {
      pred_masks: unknown;
      iou_scores: { data: Float32Array };
    };
    const masks = (await (processor as unknown as { post_process_masks(...a: unknown[]): Promise<{ dims: number[]; data: Uint8Array }[]> }).post_process_masks(out.pred_masks, cache.inputs.original_sizes, cache.inputs.reshaped_input_sizes))[0];
    // 후보 마스크 3장. within(상자) 가 있으면 상자 안에 90% 이상 들어간 후보 중 점수가 가장 높은 것, 없으면 점수가 가장 높은 것
    const sc = Array.from(out.iou_scores.data);
    const [, , H, W] = masks.dims;
    const inside = (k: number) => {
      if (!within) return 1;
      let a = 0;
      let n = 0;
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x++)
          if (masks.data[k * H * W + y * W + x]) {
            n++;
            if (x >= within[0] && x <= within[2] && y >= within[1] && y <= within[3]) a++;
          }
      return n ? a / n : 0;
    };
    const ok = sc.map((_, k) => inside(k) >= 0.9);
    let best = -1;
    sc.forEach((v, k) => {
      if ((ok[k] || !ok.some(Boolean)) && (best < 0 || v > sc[best])) best = k;
    });
    const off = best * H * W;
    const mask = Array.from({ length: H }, (_, y) => Array.from({ length: W }, (_, x) => (masks.data[off + y * W + x] ? 1 : 0)));
    return { mask, score: sc[best], encodeMs, decodeMs: ms(t2) };
  }

  return {
    name: 'slimsam',
    loadMs,
    device: c.device,
    dtype: c.dtype,
    async segmentBox(image, b) {
      const raw = await toRaw(image);
      // 이 SlimSAM 내보내기는 상자 입력이 없고 점만 받는다. 상자 = 가운데 "물체" 점 1개 + 네 모서리 "물체 아님" 점 4개로 바꾸고,
      // 결과 마스크는 상자 밖(조금 여유)을 지운다
      const W = raw.width;
      const H = raw.height;
      const [x1, y1, x2, y2] = [b.x * W, b.y * H, (b.x + b.w) * W, (b.y + b.h) * H];
      const r = await prompt(image, {
        input_points: [[[(x1 + x2) / 2, (y1 + y2) / 2], [x1, y1], [x2, y1], [x1, y2], [x2, y2]]],
        input_labels: [[1, 0, 0, 0, 0]],
      }, [x1 - 0.03 * W, y1 - 0.03 * H, x2 + 0.03 * W, y2 + 0.03 * H]);
      const m = 0.03 * Math.max(W, H);
      r.mask = r.mask.map((row, y) => row.map((v, x) => (v && x >= x1 - m && x <= x2 + m && y >= y1 - m && y <= y2 + m ? 1 : 0)));
      return r;
    },
    async segmentPoint(image, pt) {
      const raw = await toRaw(image);
      return prompt(image, { input_points: [[[pt.x * raw.width, pt.y * raw.height]]], input_labels: [[1]] });
    },
    async dispose() {
      await model.dispose();
      cache = undefined;
    },
  };
}

/** 두 마스크의 IoU (0/1) */
export function maskIoU(a: ArrayLike<number>[] | number[][], b: ArrayLike<number>[] | number[][]) {
  let i = 0;
  let u = 0;
  for (let y = 0; y < a.length; y++)
    for (let x = 0; x < a[y].length; x++) {
      const p = a[y][x] ? 1 : 0;
      const q = b[y]?.[x] ? 1 : 0;
      i += p & q;
      u += p | q;
    }
  return u ? i / u : 1;
}

// =============== T36 whisper-tiny: 받아쓰기 ===============

export interface AsrHandle {
  name: 'whisper';
  loadMs: number;
  device: string;
  dtype: string;
  /** 16kHz 이하 아무 샘플레이트 → 받아쓰기 (language 기본 'korean') */
  transcribe(samples: Float32Array | number[], sampleRate: number, o?: { language?: string; maxNew?: number }): Promise<{ text: string; ms: number; audioSec: number }>;
  dispose(): Promise<void>;
}

function resample(x: Float32Array | number[], from: number, to = 16000) {
  if (from === to) return Float32Array.from(x);
  const n = Math.round((x.length * to) / from);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = (i * from) / to;
    const j = Math.floor(p);
    const f = p - j;
    out[i] = (x[j] ?? 0) * (1 - f) + (x[j + 1] ?? x[j] ?? 0) * f;
  }
  return out;
}

export async function loadASR(o: HfOptions = {}): Promise<AsrHandle> {
  const t = await tjs();
  const c = await common('whisper', o);
  const t0 = performance.now();
  const asr = await t.pipeline('automatic-speech-recognition', HF_MODELS.whisper.repo, c as never);
  const loadMs = ms(t0);
  return {
    name: 'whisper',
    loadMs,
    device: c.device,
    dtype: c.dtype,
    async transcribe(samples, sr, g = {}) {
      const audio = resample(samples, sr);
      const t1 = performance.now();
      const r = (await (asr as unknown as (a: Float32Array, o: unknown) => Promise<{ text: string }>)(audio, { language: g.language ?? 'korean', task: 'transcribe', max_new_tokens: g.maxNew ?? 64, no_repeat_ngram_size: 3 })) as { text: string };
      return { text: r.text.trim(), ms: ms(t1), audioSec: audio.length / 16000 };
    },
    async dispose() {
      await asr.dispose();
    },
  };
}

// =============== T35 Florence-2: 사진 설명 ===============

export interface VlmHandle {
  name: 'florence2';
  loadMs: number;
  device: string;
  dtype: string;
  /** task: '<CAPTION>' | '<DETAILED_CAPTION>' | '<OD>' (물체 찾기). 영어로 답한다 */
  describe(image: ImageInput | PixelImage, task?: '<CAPTION>' | '<DETAILED_CAPTION>' | '<OD>'): Promise<{ text: string; result: unknown; ms: number }>;
  dispose(): Promise<void>;
}

export async function loadVLM(o: HfOptions = {}): Promise<VlmHandle> {
  const t = await tjs();
  const c = await common('florence2', o);
  const repo = HF_MODELS.florence2.repo;
  const t0 = performance.now();
  const model = await t.Florence2ForConditionalGeneration.from_pretrained(repo, c as never);
  const processor = (await t.AutoProcessor.from_pretrained(repo, { progress_callback: c.progress_callback })) as unknown as {
    construct_prompts(task: string): string[];
    tokenizer: { batch_decode(ids: unknown, o: unknown): string[] };
    post_process_generation(text: string, task: string, size: [number, number]): Record<string, unknown>;
    (image: unknown, prompts: string[]): Promise<Record<string, unknown>>;
  };
  const loadMs = ms(t0);
  return {
    name: 'florence2',
    loadMs,
    device: c.device,
    dtype: c.dtype,
    async describe(image, task = '<CAPTION>') {
      const raw = await toRaw(image);
      const t1 = performance.now();
      const prompts = processor.construct_prompts(task);
      const inputs = await processor(raw, prompts);
      const ids = await (model as unknown as { generate(o: unknown): Promise<unknown> }).generate({ ...inputs, max_new_tokens: 100 });
      const text = processor.tokenizer.batch_decode(ids, { skip_special_tokens: false })[0];
      const result = processor.post_process_generation(text, task, [raw.width, raw.height]);
      const r = result[task];
      return { text: typeof r === 'string' ? r.trim() : JSON.stringify(r), result: r, ms: ms(t1) };
    },
    async dispose() {
      await model.dispose();
    },
  };
}
