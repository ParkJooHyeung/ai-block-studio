import { EngineError, type EngineErrorCode } from '../core/errors';
import type { Dataset, FitOptions, MLEngine, ModelConfig, ModelHandle, ModelType, StepInfo } from '../types';
import type { Req, Res } from './protocol';
import { iou, nms } from '../detect/boxes';
import { scanWindows } from '../detect/scan';
import { classifyRegions } from '../detect/rcnn';
import { permutationImportance } from '../eval/trust';

interface WorkerLike {
  postMessage(m: unknown): void;
  addEventListener(t: 'message', l: (e: MessageEvent) => void): void;
  terminate?(): void;
}

/**
 * Web Worker 에서 도는 엔진을 메인 스레드에서 MLEngine 그대로 쓰게 하는 클라이언트 (N1).
 *   const worker = new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module' });
 *   registerEngine(createWorkerEngine(worker));
 * 같은 데이터셋 객체는 Worker 로 한 번만 보낸다 (사진 특징 캐시가 유지되고 복사 비용이 없다).
 * 데이터셋을 직접 고친 경우(사진 추가 등) 행/사진 수가 바뀌면 자동으로 다시 보낸다.
 */
export function createWorkerEngine(worker: WorkerLike): MLEngine & { terminate(): void } {
  let nextId = 1;
  let nextData = 1;
  const pending = new Map<number, { resolve: (v: any) => void; reject: (e: any) => void; onStep?: (s: StepInfo) => void }>();
  const sent = new WeakMap<object, { id: number; sig: string }>();

  worker.addEventListener('message', (e: MessageEvent) => {
    const r = e.data as Res;
    const p = pending.get(r.id);
    if (!p) return;
    if ('event' in r) {
      p.onStep?.(r.value as StepInfo);
      return;
    }
    pending.delete(r.id);
    if (r.ok) p.resolve(r.value);
    else p.reject(new EngineError((r.error.code ?? 'BAD_INPUT') as EngineErrorCode, r.error.message, r.error.detail));
  });

  const call = <T>(req: Omit<Req, 'id'>, onStep?: (s: StepInfo) => void, id = nextId++): Promise<T> =>
    new Promise<T>((resolve, reject) => {
      pending.set(id, { resolve, reject, onStep });
      worker.postMessage({ ...req, id });
    });

  const sig = (d: any) =>
    d.kind === 'image'
      ? 'i' + d.classes.map((c: any) => c.name + ':' + c.samples.length).join('|')
      : d.kind === 'sequence'
        ? 's' + d.sequences.length + ':' + d.vocab.length
        : d.kind === 'pixels' || d.kind === 'segmentation'
          ? 'p' + d.rows.length
          : d.kind === 'words'
            ? 'w' + d.sentences.length + ':' + d.vocab.length
            : d.kind === 'seq2seq'
              ? 'q' + d.pairs.length
              : d.kind === 'ratings'
                ? 'r' + d.ratings.length
                : d.kind === 'labels'
                  ? 'l' + d.rows.length
                  : d.kind === 'timeseries'
                    ? 'ts' + d.rows.length + ':' + (d.history?.length ?? 0)
                    : 't' + d.rows.length + ':' + (d.features?.length ?? 0);

  /** 데이터셋이면 참조로 바꾼다 (처음이면 먼저 보낸다) */
  async function ref(v: unknown): Promise<unknown> {
    if (
      !v ||
      typeof v !== 'object' ||
      !('kind' in v) ||
      !['table', 'image', 'pixels', 'sequence', 'segmentation', 'words', 'seq2seq', 'captions', 'video', 'timeseries', 'ratings', 'labels'].includes((v as any).kind)
    )
      return v;
    const s = sig(v);
    let e = sent.get(v as object);
    if (!e || e.sig !== s) {
      e = { id: nextData++, sig: s };
      await call({ op: 'putData', dataId: e.id, data: v } as Omit<Req, 'id'>);
      sent.set(v as object, e);
    }
    return { __dataRef: e.id };
  }

  const engineCall = async (method: string, ...args: unknown[]) => call<any>({ op: 'engine', method, args: await Promise.all(args.map(ref)) } as Omit<Req, 'id'>);

  function proxy(handle: number, type: ModelType, config: ModelConfig): ModelHandle {
    let cfg = { ...config };
    const mcall = async (method: string, args: unknown[], onStep?: (s: StepInfo) => void, id?: number) =>
      call<any>({ op: 'model', handle, method, args: await Promise.all(args.map(ref)) } as Omit<Req, 'id'>, onStep, id);
    return {
      type,
      get config() {
        return cfg;
      },
      configure(patch) {
        cfg = { ...cfg, ...patch };
        // 계약상 동기 함수라 결과를 기다리지 않는다. 잘못된 값이면 다음 호출에서 오류가 난다
        mcall('configure', [patch]).then(
          (c) => (cfg = c),
          () => {},
        );
      },
      async fit(data: Dataset, opts: FitOptions = {}) {
        const id = nextId++;
        const onAbort = () => worker.postMessage({ op: 'abort', target: id, id: nextId++ });
        opts.signal?.addEventListener('abort', onAbort, { once: true });
        try {
          const validation = opts.validation ? await ref(opts.validation) : undefined;
          return await mcall('fit', [data, { epochs: opts.epochs, validation }], opts.onStep, id);
        } finally {
          opts.signal?.removeEventListener('abort', onAbort);
        }
      },
      async step(data, opts = {}) {
        return mcall('step', [data, opts.validation ? { validation: await ref(opts.validation) } : {}]);
      },
      predict: (x) => mcall('predict', [x]),
      evaluate: (d, o) => mcall('evaluate', o === undefined ? [d] : [d, o]),
      inspect: async (req = {}) => mcall('inspect', [req.lossSurface ? { ...req, lossSurface: { ...req.lossSurface, data: await ref(req.lossSurface.data) } } : req]),
      reset: () => void mcall('reset', []),
      ...(type === 'cnn' ? { predictMany: (xs: unknown[]) => mcall('predictMany', [xs]) } : {}),
      ...(type === 'unet' ? { segment: (x: unknown) => mcall('segment', [x]) } : {}),
      ...(type === 'word2vec' ? { similar: (w: string, k?: number) => mcall('similar', [w, k]), analogy: (a: string, b: string, c: string, k?: number) => mcall('analogy', [a, b, c, k]) } : {}),
      ...(type === 'seq2seq' ? { translate: (t: string) => mcall('translate', [t]) } : {}),
      ...(type === 'gan' || type === 'vae' || type === 'diffusion' || type === 'flow' || type === 'video_diffusion' ? { sample: (n: number, o?: unknown) => mcall('sample', [n, o]) } : {}),
      ...(type === 'vae' ? { reconstruct: (x: unknown) => mcall('reconstruct', [x]), latent: (d: unknown) => mcall('latent', [d]) } : {}),
      ...(type === 'contrastive' ? { embeddings: (d: unknown) => mcall('embeddings', [d]) } : {}),
      ...(type === 'clip'
        ? {
            retrieve: async (t: string, d: unknown, k?: number) => mcall('retrieve', [t, await ref(d as never), k]),
            textEmbeddings: (t: string[]) => mcall('textEmbeddings', [t]),
            imageEmbeddings: (d: unknown) => mcall('imageEmbeddings', [d]),
          }
        : {}),
      ...(type === 'detr' ? { detect: (img: unknown, o?: unknown) => mcall('detect', [img, o]), queryPredictions: (r: unknown) => mcall('queryPredictions', [r]) } : {}),
      ...(type === 'forecast_rnn' ? { forecast: (d: unknown) => mcall('forecast', [d]) } : {}),
      ...(type === 'captioner' ? { caption: (imgs: unknown) => mcall('caption', [imgs]) } : {}),
      ...(type === 'yolo' ? { detect: (img: unknown, o?: unknown) => mcall('detect', [img, o]) } : {}),
      ...(type === 'transformer'
        ? {
            getVocab: () => mcall('getVocab', []),
            fillMask: (t: string, k?: number) => mcall('fillMask', [t, k]),
            freeze: () => void mcall('freeze', []),
            unfreeze: () => void mcall('unfreeze', []),
            addLoRA: (r?: number) => void mcall('addLoRA', [r]),
            paramCounts: () => mcall('paramCounts', []),
            generateMany: (p: string, c: number, o?: unknown) => mcall('generateMany', [p, c, o]),
            styleRate: (o?: unknown) => mcall('styleRate', [o]),
            collectPreferences: (o?: unknown) => mcall('collectPreferences', [o]),
            dpo: (pairs: unknown, o?: unknown) => mcall('dpo', [pairs, o]),
            trainRL: async (d: unknown, o?: { onStep?: (s: never) => void } & Record<string, unknown>) => {
              const { onStep, ...rest } = o ?? {};
              return mcall('trainRL', [await ref(d as never), rest], onStep as never);
            },
          }
        : {}),
      ...(type === 'cnn' || type === 'mlp'
        ? {
            attack: (x: unknown, o?: unknown) => mcall('attack', [x, o]),
            attackCurve: (d: unknown, o?: unknown) => mcall('attackCurve', [d, o]),
            attackData: (d: unknown, o?: unknown) => mcall('attackData', [d, o]),
            saliency: (x: unknown, o?: unknown) => mcall('saliency', [x, o]),
          }
        : {}),
      ...(type === 'cnn' ? { quantize: (b: number) => mcall('quantize', [b]), sizeInfo: () => mcall('sizeInfo', []) } : {}),
      ...(type === 'contrastive' ? { linearProbe: async (tr: unknown, te: unknown, o?: unknown) => mcall('linearProbe', [await ref(tr as never), await ref(te as never), o]) } : {}),
      ...(type === 'diffusion' ? { condAccuracy: (l: number, o?: unknown) => mcall('condAccuracy', [l, o]) } : {}),
      ...(type === 'rnn' || type === 'lstm' || type === 'transformer' ? { generate: (p: string, n: number, o?: unknown) => mcall('generate', [p, n, o]) } : {}),
      dispose: () => void mcall('dispose', []),
    };
  }

  return {
    name: 'ml-engine 0.8 (worker)',
    loadSample: (n) => engineCall('loadSample', n),
    generate: (k, o) => engineCall('generate', k, o),
    parseCSV: (t, o) => engineCall('parseCSV', t, o),
    selectFeatures: (d, f, l) => engineCall('selectFeatures', d, f, l),
    split: (d, r, s) => engineCall('split', d, r, s),
    subsample: (d, r, s) => engineCall('subsample', d, r, s),
    normalize: (d, s) => engineCall('normalize', d, s),
    take: (d, n, s) => engineCall('take', d, n, s),
    minmax: (d, s) => engineCall('minmax', d, s),
    addProductFeature: (d, a, b) => engineCall('addProductFeature', d, a, b),
    featureStats: (d) => engineCall('featureStats', d),
    generatePixels: (k, o) => engineCall('generatePixels', k, o),
    generateDetection: (o) => engineCall('generateDetection', o),
    loadPixels: (n) => engineCall('loadPixels', n),
    textToSequences: (t, o) => engineCall('textToSequences', t, o),
    generateSequenceTask: (k, o) => engineCall('generateSequenceTask', k, o),
    concatSequences: (ds, n) => engineCall('concatSequences', ds, n),
    splitAny: (d, r, s) => engineCall('splitAny', d, r, s),
    shiftPixels: (d, p, s) => engineCall('shiftPixels', d, p, s),
    iou,
    nms,
    scanWindows: (m, img, o) => scanWindows(m, img, o),
    detect: (img, o) => engineCall('detect', img, o),
    async createModel(type, config) {
      const r = await engineCall('createModel', type, config);
      return proxy(r.handle, r.type, r.config);
    },
    async pretrained(name) {
      const r = await engineCall('pretrained', name);
      return proxy(r.handle, r.type, r.config);
    },
    generateSegmentation: (o) => engineCall('generateSegmentation', o),
    textToWords: (t, o) => engineCall('textToWords', t, o),
    generateDateTask: (o) => engineCall('generateDateTask', o),
    generateArithTask: (o) => engineCall('generateArithTask', o),
    arithMode: (d, m) => engineCall('arithMode', d, m),
    labelSentences: (t, k, o) => engineCall('labelSentences', t, k, o),
    configurePretrained: (o) => engineCall('configurePretrained', o),
    takeSome: (d, n, o) => engineCall('takeSome', d, n, o),
    captionPairs: (d, o) => engineCall('captionPairs', d, o),
    generateShapeCaptions: (o) => engineCall('generateShapeCaptions', o),
    generateVideoShapes: (o) => engineCall('generateVideoShapes', o),
    spacetimePatches: (o) => engineCall('spacetimePatches', o),
    motionScore: (v, o) => engineCall('motionScore', v, o),
    melSpectrogram: (c, o) => engineCall('melSpectrogram', c, o),
    audioToPixels: (c, o) => engineCall('audioToPixels', c, o),
    synthSpeech: (o) => engineCall('synthSpeech', o),
    ragIndex: (d, o) => engineCall('ragIndex', d, o),
    glossaryDocs: (g) => engineCall('glossaryDocs', g),
    ragSearch: (i, q, k) => engineCall('ragSearch', i, q, k),
    ragEval: (i, q, k) => engineCall('ragEval', i, q, k),
    ragAnswer: (i, q, k) => engineCall('ragAnswer', i, q, k),
    splitPairs: (d, r, s) => engineCall('splitPairs', d, r, s),
    setBackend: (n) => engineCall('setBackend', n),
    getBackend: () => engineCall('getBackend'),
    proposeRegions: (img, o) => engineCall('proposeRegions', img, o),
    // 분류기는 이 쪽(메인)의 손잡이로 부른다: 후보마다 자르기는 여기서, 분류는 predictMany 한 번
    classifyRegions: (m, img, boxes, o) => classifyRegions(m, img, boxes, o),
    bpe: (t, o) => engineCall('bpe', t, o),
    rlBandit: (o) => engineCall('rlBandit', o),
    rlGridTrain: (o) => engineCall('rlGridTrain', o),
    rlGridEval: (o) => engineCall('rlGridEval', o),
    rlCartpoleTrain: (o) => engineCall('rlCartpoleTrain', o),
    rlCartpoleEval: (o) => engineCall('rlCartpoleEval', o),
    rlTicTacToeTrain: (o) => engineCall('rlTicTacToeTrain', o),
    rlTicTacToeEval: (o) => engineCall('rlTicTacToeEval', o),
    rlTicTacToeMove: (o) => engineCall('rlTicTacToeMove', o),
    timeseriesFromJSON: (...a: unknown[]) => engineCall('timeseriesFromJSON', ...a),
    tsSplit: (...a: unknown[]) => engineCall('tsSplit', ...a),
    tsWindow: (...a: unknown[]) => engineCall('tsWindow', ...a),
    tsBaseline: (...a: unknown[]) => engineCall('tsBaseline', ...a),
    tsAutoregress: (...a: unknown[]) => engineCall('tsAutoregress', ...a),
    tsInterval: (...a: unknown[]) => engineCall('tsInterval', ...a),
    anomalyZScore: (...a: unknown[]) => engineCall('anomalyZScore', ...a),
    anomalyAutoencoder: (...a: unknown[]) => engineCall('anomalyAutoencoder', ...a),
    anomalyEval: (...a: unknown[]) => engineCall('anomalyEval', ...a),
    anomalyCombine: (...a: unknown[]) => engineCall('anomalyCombine', ...a),
    ratingsFromJSON: (...a: unknown[]) => engineCall('ratingsFromJSON', ...a),
    ratingsSplit: (...a: unknown[]) => engineCall('ratingsSplit', ...a),
    ratingsNewItems: (...a: unknown[]) => engineCall('ratingsNewItems', ...a),
    recPopular: (...a: unknown[]) => engineCall('recPopular', ...a),
    recUserCF: (...a: unknown[]) => engineCall('recUserCF', ...a),
    recNeighbors: (...a: unknown[]) => engineCall('recNeighbors', ...a),
    recContent: (...a: unknown[]) => engineCall('recContent', ...a),
    recProfile: (...a: unknown[]) => engineCall('recProfile', ...a),
    recMF: (...a: unknown[]) => engineCall('recMF', ...a),
    recRecommend: (...a: unknown[]) => engineCall('recRecommend', ...a),
    recEval: (...a: unknown[]) => engineCall('recEval', ...a),
    userSimilarity: (...a: unknown[]) => engineCall('userSimilarity', ...a),
    labelsFromJSON: (...a: unknown[]) => engineCall('labelsFromJSON', ...a),
    labelAgreement: (...a: unknown[]) => engineCall('labelAgreement', ...a),
    labelVote: (...a: unknown[]) => engineCall('labelVote', ...a),
    useLabels: (...a: unknown[]) => engineCall('useLabels', ...a),
    labelNoise: (...a: unknown[]) => engineCall('labelNoise', ...a),
    dirtyTableFromJSON: (...a: unknown[]) => engineCall('dirtyTableFromJSON', ...a),
    dataIssues: (...a: unknown[]) => engineCall('dataIssues', ...a),
    cleanDuplicates: (...a: unknown[]) => engineCall('cleanDuplicates', ...a),
    cleanMissing: (...a: unknown[]) => engineCall('cleanMissing', ...a),
    cleanUnits: (...a: unknown[]) => engineCall('cleanUnits', ...a),
    cleanLabels: (...a: unknown[]) => engineCall('cleanLabels', ...a),
    cleaningEval: (...a: unknown[]) => engineCall('cleaningEval', ...a),
    activeLearning: (...a: unknown[]) => engineCall('activeLearning', ...a),
    // 모델 손잡이는 이 쪽(메인)에서: 섞은 데이터마다 evaluate 를 부른다
    permutationImportance: (m, d, o) => permutationImportance(m, d, o),
    trainPrivate: (tr, te, o) => engineCall('trainPrivate', tr, te, o),
    privacySweep: (tr, te, n, o) => engineCall('privacySweep', tr, te, n, o),
    federatedTrain: (tr, te, o) => engineCall('federatedTrain', tr, te, o),
    splitClients: (d, k) => engineCall('splitClients', d, k),
    rebalanceGroups: (d, o) => engineCall('rebalanceGroups', d, o),
    watermark: (d, o) => engineCall('watermark', d, o),
    removeWatermark: (d, o) => engineCall('removeWatermark', d, o),
    generateClassRecords: (o) => engineCall('generateClassRecords', o),
    generateGroupData: (o) => engineCall('generateGroupData', o),
    resampleGroups: (d, r, s) => engineCall('resampleGroups', d, r, s),
    async trainSizes(d, sizes, o = {}) {
      const { onProgress, ...rest } = o;
      const out = [];
      for (const sz of sizes) {
        const [r] = await engineCall('trainSizes', d, [sz], rest);
        onProgress?.(r);
        out.push(r);
      }
      return out;
    },
    terminate: () => worker.terminate?.(),
  };
}
