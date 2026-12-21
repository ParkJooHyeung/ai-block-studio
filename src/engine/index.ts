import type { MLEngine } from './types';
import { mockEngine } from './mockEngine';
import { createEngine, preloadFeatureExtractor } from '../../engine/src';

export * from './types';

const BASE = import.meta.env.BASE_URL;

/** 주소에 ?engine=mock 을 붙이면 가짜 엔진으로 돌린다 (화면 개발·비교용) */
const useMock = new URLSearchParams(window.location.search).get('engine') === 'mock';

const realEngine = useMock
  ? null
  : (createEngine({
      samplesBaseUrl: `${BASE}content/high/datasets`,
      // 교실 오프라인을 위해 MobileNet v2 (α=1.0) 모델 파일을 앱과 같이 둔다
      mobilenet: { version: 2, alpha: 1.0, modelUrl: `${BASE}models/mobilenet_v2_1.0_224/model.json` },
    }) as unknown as MLEngine);

/**
 * 실제 엔진이 아직 모르는 모델·함수는 가짜 엔진으로 대신한다 (계약 v0.3 확장이 엔진에 들어오기 전까지).
 * 엔진이 지원하면 자동으로 엔진 쪽을 쓴다.
 */
function withFallback(real: MLEngine): MLEngine {
  const unsupported = (e: unknown) => {
    const err = e as { code?: string; message?: string };
    return err?.code === 'UNKNOWN_MODEL' || err?.code === 'BAD_CONFIG' && /생성기|generator/.test(err.message ?? '') || /없어요|unknown|not supported/i.test(err?.message ?? '') && /모델|생성기|model/.test(err?.message ?? '');
  };
  return {
    ...real,
    name: real.name,
    loadSample: (n) => real.loadSample(n),
    parseCSV: (t, o) => real.parseCSV(t, o),
    selectFeatures: (d, f, l) => real.selectFeatures(d, f, l),
    split: (d, r, s) => real.split(d, r, s),
    subsample: (d, r, s) => real.subsample(d, r, s),
    normalize: (d, s) => real.normalize(d, s),
    take: (d, n, s) => real.take(d, n, s),
    async generate(kind, o) {
      try { return await real.generate(kind, o); } catch (e) { if (unsupported(e) || kind.startsWith('gate_')) return mockEngine.generate(kind, o); throw e; }
    },
    minmax: (d, s) => (typeof real.minmax === 'function' ? real.minmax(d, s) : mockEngine.minmax(d, s)),
    addProductFeature: (d, a, b) => (typeof real.addProductFeature === 'function' ? real.addProductFeature(d, a, b) : mockEngine.addProductFeature(d, a, b)),
    featureStats: (d) => (typeof real.featureStats === 'function' ? real.featureStats(d) : mockEngine.featureStats!(d)),
    async createModel(type, config) {
      try { return await real.createModel(type, config); } catch (e) { if (unsupported(e)) return mockEngine.createModel(type, config); throw e; }
    },
  };
}

let current: MLEngine = realEngine ? withFallback(realEngine) : mockEngine;

/** 다른 엔진을 끼워 넣는다. 예: registerEngine(createWorkerEngine(worker)) */
export function registerEngine(engine: MLEngine) {
  current = engine;
}

export function getEngine(): MLEngine {
  return current;
}

/** 전이학습 활동에 들어가면 MobileNet 을 미리 불러온다 */
export function preloadImageModel() {
  if (!useMock) preloadFeatureExtractor('mobilenet').catch((e: unknown) => console.warn('MobileNet 미리 불러오기 실패', e));
}
