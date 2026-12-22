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
import type { MLEngine, ModelConfig, ModelHandle, ModelType } from './types';

export interface EngineOptions {
  /** 예제 데이터 불러오기 함수. id 는 'fruit', 'study_score', 'spiral_300' 처럼 콘텐츠 파일 이름 */
  sampleLoader?: SampleLoader;
  /** sampleLoader 가 없을 때 fetch 할 폴더 주소. 기본 '/content/high/datasets' */
  samplesBaseUrl?: string;
  /** MobileNet 모델 위치 (교실 오프라인용 자체 호스팅 권장) */
  mobilenet?: MobileNetOptions;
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
    default:
      throw new EngineError('UNKNOWN_MODEL', `'${type}' 모델은 아직 없어요.`);
  }
}

/** 프론트엔드 계약(MLEngine)을 구현한 엔진. registerEngine(createEngine()) 로 끼우면 된다. */
export function createEngine(opts: EngineOptions = {}): MLEngine {
  const loader = opts.sampleLoader ?? fetchSampleLoader(opts.samplesBaseUrl ?? '/content/high/datasets');
  if (opts.mobilenet) configureMobileNet(opts.mobilenet);
  return {
    name: 'ml-engine 0.2',
    async loadSample(name) {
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
    async createModel(type, config) {
      return createModel(type, config);
    },
  };
}
