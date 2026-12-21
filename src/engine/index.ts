import type { MLEngine } from './types';
import { mockEngine } from './mockEngine';
import { createEngine, preloadFeatureExtractor } from '../../engine/src';

export * from './types';

const BASE = import.meta.env.BASE_URL;

/** 주소에 ?engine=mock 을 붙이면 가짜 엔진으로 돌린다 (화면 개발·비교용) */
const useMock = new URLSearchParams(window.location.search).get('engine') === 'mock';

let current: MLEngine = useMock
  ? mockEngine
  : (createEngine({
      samplesBaseUrl: `${BASE}content/high/datasets`,
      // 교실 오프라인을 위해 MobileNet v2 (α=1.0) 모델 파일을 앱과 같이 둔다
      mobilenet: { version: 2, alpha: 1.0, modelUrl: `${BASE}models/mobilenet_v2_1.0_224/model.json` },
    }) as unknown as MLEngine);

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
