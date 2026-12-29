import { CARD_KINDS, generateCards, type CardKind } from './data/elementary';
import { EngineError } from './core/errors';
import { loadCSV } from './data/csv';
import { generators } from './data/generators';
import { featureStats, makeFeature, minmax, normalize, selectFeatures, split, subsample, take } from './data/preprocess';
import { SAMPLE_IDS, datasetFromJSON, fetchSampleLoader, type SampleLoader } from './data/samples';
import { configureMobileNet, type MobileNetOptions } from './models/features';
import { KMeansModel } from './models/kmeans';
import { KNNModel } from './models/knn';
import { LogisticModel } from './models/logistic';
import { PerceptronModel } from './models/perceptron';
import { TreeModel } from './models/tree';
import { LinearModel } from './models/linear';
import { MLPModel } from './models/mlp';
import { TransferModel } from './models/transfer';
import { CNNModel, YoloModel } from './models/cnn';
import { RecurrentModel } from './models/recurrent';
import { configurePretrained, pretrainedModel } from './models/pretrained';
import { arithMode, generateArithTask, labelSentences, takeSome } from './data/arith';
import { generateDetection, generatePatches, generateShapes, pixelsFromJSON, shiftPixels, splitAny } from './data/pixels';
import { concatSequences, generateSequenceTask, textToSequences } from './data/sequence';
import { iou, nms } from './detect/boxes';
import { scanWindows } from './detect/scan';
import { configureYolox, detectYolox, type YoloxOptions } from './detect/yolox';
import type { MLEngine, ModelConfig, ModelHandle, ModelType, SizeResult } from './types';
import { generateColorShapes, generateDateTask, generateSegmentation, splitPairs, textToWords } from './data/v05';
import { bpe } from './data/bpe';
import { classifyRegions, proposeRegions } from './detect/rcnn';
import { Word2VecModel } from './models/word2vec';
import { ViTModel } from './models/transformer';
import { TransformerModel } from './models/gpt';
import { SSMModel } from './models/ssm';
import { captionPairs, CLIPModel } from './models/clip';
import { audioToPixels, melSpectrogram, synthSpeech } from './data/audio';
import { glossaryDocs, ragAnswer, ragEval, ragIndex, ragSearch } from './data/rag';
import { DETRModel } from './models/detr';
import { generateVideoShapes, motionScore, spacetimePatches, VideoDiffusionModel } from './models/video';
import { CaptionerModel, generateShapeCaptions } from './models/captioner';
import { Seq2SeqModel } from './models/seq2seq';
import { UNetModel } from './models/unet';
import { ContrastiveModel, DiffusionModel, FlowModel, GANModel, VAEModel } from './models/generative';
import { getTf } from './models/cnn';
import { permutationImportance } from './eval/trust';
import { federatedTrain, generateClassRecords, generateGroupData, privacySweep, splitClients, trainPrivate } from './models/private';
import { resampleGroups } from './data/preprocess';
import { rlBandit, rlGridTrain, rlGridEval, rlCartpoleTrain, rlCartpoleEval, rlTicTacToeTrain, rlTicTacToeEval, rlTicTacToeMove } from './rl/rl';
import { ForecastRNNModel } from './models/forecast';
import { ratingsFromJSON, ratingsSplit, ratingsNewItems, recPopular, recUserCF, recNeighbors, recContent, recProfile, recMF, recRecommend, recEval, userSimilarity } from './rec/rec';
import { labelsFromJSON, labelAgreement, labelVote, useLabels, labelNoise, dirtyTableFromJSON, dataIssues, cleanDuplicates, cleanMissing, cleanUnits, cleanLabels, cleaningEval, activeLearning } from './data/labeling';
import { timeseriesFromJSON, tsSplit, tsWindow, tsBaseline, tsAutoregress, tsInterval, anomalyZScore, anomalyAutoencoder, anomalyEval, anomalyCombine } from './ts/timeseries';
import { rebalanceGroups, removeWatermark, watermark } from './data/fairness';

export interface EngineOptions {
  /** 예제 데이터 불러오기 함수. id 는 'fruit', 'study_score', 'spiral_300' 처럼 콘텐츠 파일 이름 */
  sampleLoader?: SampleLoader;
  /** sampleLoader 가 없을 때 fetch 할 폴더 주소. 기본 '/content/high/datasets' */
  samplesBaseUrl?: string;
  /** MobileNet 모델 위치 (교실 오프라인용 자체 호스팅 권장) */
  mobilenet?: MobileNetOptions;
  /** YOLOX-nano 모델·ONNX Runtime wasm 위치 (T7) */
  yolox?: YoloxOptions;
}

export function createModel(type: ModelType, config: ModelConfig = {}): ModelHandle {
  switch (type) {
    case 'knn':
      return new KNNModel(config);
    case 'linear':
      return new LinearModel(config);
    case 'mlp':
      return new MLPModel(config);
    case 'transfer':
      return new TransferModel(config);
    case 'tree':
      return new TreeModel(config);
    case 'perceptron':
      return new PerceptronModel(config);
    case 'kmeans':
      return new KMeansModel(config);
    case 'logistic':
      return new LogisticModel(config);
    case 'cnn':
      return new CNNModel(config);
    case 'yolo':
      return new YoloModel(config);
    case 'rnn':
    case 'lstm':
      return new RecurrentModel(type, config);
    case 'word2vec':
      return new Word2VecModel(config);
    case 'transformer':
      return new TransformerModel(config);
    case 'vit':
      return new ViTModel(config);
    case 'seq2seq':
      return new Seq2SeqModel(config);
    case 'unet':
      return new UNetModel(config);
    case 'gan':
      return new GANModel(config);
    case 'vae':
      return new VAEModel(config);
    case 'contrastive':
      return new ContrastiveModel(config);
    case 'diffusion':
      return new DiffusionModel(config);
    case 'flow':
      return new FlowModel(config);
    case 'ssm':
      return new SSMModel(config);
    case 'clip':
      return new CLIPModel(config);
    case 'detr':
      return new DETRModel(config);
    case 'video_diffusion':
      return new VideoDiffusionModel(config);
    case 'captioner':
      return new CaptionerModel(config);
    case 'forecast_rnn':
      return new ForecastRNNModel(config);
    default:
      throw new EngineError('UNKNOWN_MODEL', `'${type}' 모델은 아직 없어요.`);
  }
}

/** 프론트엔드 계약(MLEngine)을 구현한 엔진. registerEngine(createEngine()) 로 끼우면 된다. */
export function createEngine(opts: EngineOptions = {}): MLEngine {
  const loader = opts.sampleLoader ?? fetchSampleLoader(opts.samplesBaseUrl ?? '/content/high/datasets');
  if (opts.mobilenet) configureMobileNet(opts.mobilenet);
  if (opts.yolox) configureYolox(opts.yolox);
  return {
    name: 'ml-engine 0.9',
    async loadSample(name) {
      // v0.9.7 초등 E4: 손으로 그린 도형은 파일 없이 엔진이 시드 고정으로 만든다
      if ((CARD_KINDS as string[]).includes(name)) return generateCards(name as CardKind).dataset;
      const id = SAMPLE_IDS[name] ?? name;
      return datasetFromJSON(await loader(id), id);
    },
    async generate(kind, o) {
      const g = generators[kind];
      if (!g) throw new EngineError('BAD_CONFIG', `'${kind}' 데이터 생성기는 없어요.`);
      if (kind.startsWith('gate_')) return g({ n: 4, noise: 0 });
      if (!(o?.n >= 2 && o.n <= 5000)) throw new EngineError('BAD_CONFIG', '점 개수는 2~5000 사이여야 해요.');
      return g({ n: Math.round(o.n), noise: Math.max(0, o.noise ?? 0), seed: o.seed });
    },
    async parseCSV(text, o = {}) {
      return loadCSV(text, o);
    },
    async selectFeatures(ds, features, label) {
      return selectFeatures(ds, features, label);
    },
    async split(ds, trainRatio, seed) {
      const { train, test } = split(ds, trainRatio, seed);
      return { train, test };
    },
    async subsample(ds, ratio, seed) {
      return subsample(ds, ratio, seed);
    },
    async normalize(ds, stats) {
      return normalize(ds, stats);
    },
    async take(ds, n, seed) {
      return take(ds, n, seed);
    },
    async minmax(ds, stats) {
      return minmax(ds, stats);
    },
    async addProductFeature(ds, a, b) {
      return makeFeature(ds, 'product', a, b);
    },
    async featureStats(ds) {
      return featureStats(ds);
    },
    // ----- v0.4 모델 역사 트랙 -----
    async generatePixels(kind, o) {
      if (kind === 'patches') return generatePatches({ ...o, n: o.n ?? 1200 });
      if (kind === 'color_shapes') return generateColorShapes(o);
      if (kind !== 'shapes') throw new EngineError('BAD_CONFIG', `'${kind}' 그림 생성기는 없어요.`);
      return generateShapes({ ...o, n: o.n ?? 600 });
    },
    async generateDetection(o) {
      return generateDetection(o);
    },
    async loadPixels(name) {
      return pixelsFromJSON(await loader(name), name);
    },
    async textToSequences(text, o) {
      return textToSequences(text, o);
    },
    async generateSequenceTask(kind, o) {
      return generateSequenceTask(kind, o);
    },
    async concatSequences(ds, name) {
      return concatSequences(ds, name);
    },
    async splitAny(ds, ratio, seed) {
      return splitAny(ds, ratio, seed);
    },
    async shiftPixels(ds, px, seed) {
      return shiftPixels(ds, px, seed);
    },
    iou,
    nms,
    scanWindows: (model, image, o) => scanWindows(model, image, o),
    async detect(image, o) {
      return detectYolox(image, o);
    },
    async createModel(type, config) {
      return createModel(type, config);
    },
    async pretrained(name) {
      return pretrainedModel(name);
    },
    // ----- v0.5 역사 트랙 나머지 + 현대 트랙 묶음 A -----
    async generateSegmentation(o) {
      return generateSegmentation(o);
    },
    async textToWords(text, o) {
      return textToWords(text, o);
    },
    async generateDateTask(o) {
      return generateDateTask(o);
    },
    async splitPairs(d, ratio, seed) {
      return splitPairs(d, ratio, seed);
    },
    async setBackend(name) {
      const tf = await getTf();
      if (name !== 'webgl' && name !== 'cpu') throw new EngineError('BAD_CONFIG', `계산 장치 '${name}'은(는) 없어요. (webgl, cpu)`);
      try {
        await tf.setBackend(name);
        await tf.ready();
      } catch {
        // WebGL 이 없는 기기: CPU 로 남는다
      }
      return tf.getBackend();
    },
    async getBackend() {
      return (await getTf()).getBackend();
    },
    async proposeRegions(image, o) {
      return proposeRegions(image, o);
    },
    async classifyRegions(model, image, boxes, o) {
      return classifyRegions(model, image, boxes, o);
    },
    async generateArithTask(o) {
      return generateArithTask(o);
    },
    async arithMode(d, mode) {
      return arithMode(d, mode);
    },
    async labelSentences(text, task, o) {
      return labelSentences(text, task, o);
    },
    async takeSome(d, n, o) {
      return takeSome(d as never, n, o) as never;
    },
    async captionPairs(images, o) {
      return captionPairs(images, o);
    },
    async generateShapeCaptions(o) {
      return generateShapeCaptions(o);
    },
    async generateVideoShapes(o) {
      return generateVideoShapes(o);
    },
    async spacetimePatches(o) {
      return spacetimePatches(o);
    },
    async motionScore(v, o) {
      return motionScore(v, o);
    },
    async melSpectrogram(c, o) {
      return melSpectrogram(c, o);
    },
    async audioToPixels(c, o) {
      return audioToPixels(c, o);
    },
    async synthSpeech(o) {
      return synthSpeech(o);
    },
    async ragIndex(docs, o) {
      return ragIndex(docs, o);
    },
    async glossaryDocs(g) {
      return glossaryDocs(g);
    },
    async ragSearch(i, q, k) {
      return ragSearch(i, q, k);
    },
    async ragEval(i, qs, ks) {
      return ragEval(i, qs, ks);
    },
    async ragAnswer(i, q, k) {
      return ragAnswer(i, q, k);
    },
    async configurePretrained(o) {
      configurePretrained(o);
    },
    // ----- v0.9 7·8단원 -----
    async ratingsFromJSON(...a) {
      return (ratingsFromJSON as (...x: unknown[]) => never)(...a);
    },
    async ratingsSplit(...a) {
      return (ratingsSplit as (...x: unknown[]) => never)(...a);
    },
    async ratingsNewItems(...a) {
      return (ratingsNewItems as (...x: unknown[]) => never)(...a);
    },
    async recPopular(...a) {
      return (recPopular as (...x: unknown[]) => never)(...a);
    },
    async recUserCF(...a) {
      return (recUserCF as (...x: unknown[]) => never)(...a);
    },
    async recNeighbors(...a) {
      return (recNeighbors as (...x: unknown[]) => never)(...a);
    },
    async recContent(...a) {
      return (recContent as (...x: unknown[]) => never)(...a);
    },
    async recProfile(...a) {
      return (recProfile as (...x: unknown[]) => never)(...a);
    },
    async recMF(...a) {
      return (recMF as (...x: unknown[]) => never)(...a);
    },
    async recRecommend(...a) {
      return (recRecommend as (...x: unknown[]) => never)(...a);
    },
    async recEval(...a) {
      return (recEval as (...x: unknown[]) => never)(...a);
    },
    async userSimilarity(...a) {
      return (userSimilarity as (...x: unknown[]) => never)(...a);
    },
    async labelsFromJSON(...a) {
      return (labelsFromJSON as (...x: unknown[]) => never)(...a);
    },
    async labelAgreement(...a) {
      return (labelAgreement as (...x: unknown[]) => never)(...a);
    },
    async labelVote(...a) {
      return (labelVote as (...x: unknown[]) => never)(...a);
    },
    async useLabels(...a) {
      return (useLabels as (...x: unknown[]) => never)(...a);
    },
    async labelNoise(...a) {
      return (labelNoise as (...x: unknown[]) => never)(...a);
    },
    async dirtyTableFromJSON(...a) {
      return (dirtyTableFromJSON as (...x: unknown[]) => never)(...a);
    },
    async dataIssues(...a) {
      return (dataIssues as (...x: unknown[]) => never)(...a);
    },
    async cleanDuplicates(...a) {
      return (cleanDuplicates as (...x: unknown[]) => never)(...a);
    },
    async cleanMissing(...a) {
      return (cleanMissing as (...x: unknown[]) => never)(...a);
    },
    async cleanUnits(...a) {
      return (cleanUnits as (...x: unknown[]) => never)(...a);
    },
    async cleanLabels(...a) {
      return (cleanLabels as (...x: unknown[]) => never)(...a);
    },
    async cleaningEval(...a) {
      return (cleaningEval as (...x: unknown[]) => never)(...a);
    },
    async activeLearning(...a) {
      return (activeLearning as (...x: unknown[]) => never)(...a);
    },
    // ----- v0.9 6단원 -----
    async timeseriesFromJSON(...a) {
      return (timeseriesFromJSON as (...x: unknown[]) => never)(...a);
    },
    async tsSplit(...a) {
      return (tsSplit as (...x: unknown[]) => never)(...a);
    },
    async tsWindow(...a) {
      return (tsWindow as (...x: unknown[]) => never)(...a);
    },
    async tsBaseline(...a) {
      return (tsBaseline as (...x: unknown[]) => never)(...a);
    },
    async tsAutoregress(...a) {
      return (tsAutoregress as (...x: unknown[]) => never)(...a);
    },
    async tsInterval(...a) {
      return (tsInterval as (...x: unknown[]) => never)(...a);
    },
    async anomalyZScore(...a) {
      return (anomalyZScore as (...x: unknown[]) => never)(...a);
    },
    async anomalyAutoencoder(...a) {
      return (anomalyAutoencoder as (...x: unknown[]) => never)(...a);
    },
    async anomalyCombine(...a) {
      return (anomalyCombine as (...x: unknown[]) => never)(...a);
    },
    async anomalyEval(...a) {
      return (anomalyEval as (...x: unknown[]) => never)(...a);
    },
    // ----- v0.9 5단원 -----
    async rlBandit(o) {
      return rlBandit(o);
    },
    async rlGridTrain(o) {
      return rlGridTrain(o);
    },
    async rlGridEval(o) {
      return rlGridEval(o);
    },
    async rlCartpoleTrain(o) {
      return rlCartpoleTrain(o);
    },
    async rlCartpoleEval(o) {
      return rlCartpoleEval(o);
    },
    async rlTicTacToeTrain(o) {
      return rlTicTacToeTrain(o);
    },
    async rlTicTacToeEval(o) {
      return rlTicTacToeEval(o);
    },
    async rlTicTacToeMove(o) {
      return rlTicTacToeMove(o);
    },
    // ----- v0.9 4단원 -----
    permutationImportance: (m, d, o) => permutationImportance(m, d, o),
    async trainPrivate(tr, te, o) {
      return trainPrivate(tr, te, o);
    },
    async privacySweep(tr, te, n, o) {
      return privacySweep(tr, te, n, o);
    },
    async federatedTrain(tr, te, o) {
      return federatedTrain(tr, te, o);
    },
    async splitClients(d, k) {
      return splitClients(d, k);
    },
    async rebalanceGroups(d, o) {
      return rebalanceGroups(d, o);
    },
    async watermark(d, o) {
      return watermark(d, o);
    },
    async removeWatermark(d, o) {
      return removeWatermark(d, o);
    },
    async generateClassRecords(o) {
      return generateClassRecords(o);
    },
    async generateGroupData(o) {
      return generateGroupData(o);
    },
    async resampleGroups(d, r, seed) {
      return resampleGroups(d, r, seed);
    },
    async bpe(text, o) {
      return bpe(text, o);
    },
    async trainSizes(data, sizes, o = {}) {
      const out: SizeResult[] = [];
      for (const sz of sizes) {
        const m = new TransformerModel({ ...sz, seed: o.seed ?? 42 });
        const t0 = performance.now();
        let last;
        for (let e = 0; e < (o.epochs ?? 5); e++) last = await m.step(data, o.validation ? { validation: o.validation } : {});
        const ins = await m.inspect();
        const [depth, heads, dim, context] = ins.architecture!;
        const r: SizeResult = { size: { depth, heads, dim, context }, params: ins.totalParams!, loss: last!.loss!, ...(last!.valLoss !== undefined ? { valLoss: last!.valLoss } : {}), ms: performance.now() - t0 };
        m.dispose();
        out.push(r);
        o.onProgress?.(r);
      }
      return out;
    },
  };
}
