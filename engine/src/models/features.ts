import { EngineError } from '../core/errors';
import type { ImageInput } from '../types';

/**
 * 이미지 → 특징 벡터 추출기 (N9). 엔진은 DOM 없이 ImageInput(RGBA 픽셀)만 받는다.
 * - 'mobilenet': 사전학습 MobileNet v2 의 마지막 직전 층 출력 (TensorFlow.js, 처음 쓸 때 불러옴)
 * - 'pixels'   : 8x8 흑백으로 줄인 픽셀 64개 (사전학습 없음. 비교 실험·오프라인 대체용)
 */
export interface FeatureExtractor {
  readonly name: string;
  embed(img: ImageInput): Promise<ArrayLike<number>>;
  dispose?(): void;
}

export type ExtractorFactory = () => Promise<FeatureExtractor>;

export interface MobileNetOptions {
  /** 자체 호스팅한 모델 주소 (교실 오프라인용 권장). 예: '/models/mobilenet_v2_050/model.json' */
  modelUrl?: string;
  version?: 1 | 2;
  alpha?: 0.25 | 0.5 | 0.75 | 1.0;
}

const factories = new Map<string, ExtractorFactory>();
const loaded = new Map<string, Promise<FeatureExtractor>>();

export function registerFeatureExtractor(name: string, factory: ExtractorFactory) {
  factories.set(name, factory);
  loaded.delete(name);
}

export function getFeatureExtractor(name: string): Promise<FeatureExtractor> {
  let p = loaded.get(name);
  if (!p) {
    const f = factories.get(name);
    if (!f) throw new EngineError('NO_FEATURE_EXTRACTOR', `특징 추출기 '${name}'이(가) 없어요.`);
    p = f().catch((e) => {
      loaded.delete(name);
      throw e instanceof EngineError
        ? e
        : new EngineError('NO_FEATURE_EXTRACTOR', '사전학습 모델을 불러오지 못했어요. 인터넷 연결이나 모델 파일 위치를 확인하세요.', String(e));
    });
    loaded.set(name, p);
  }
  return p;
}

/** 미리 불러오기 (활동 시작 화면에서 호출하면 첫 학습이 빨라진다) */
export async function preloadFeatureExtractor(name = 'mobilenet') {
  await getFeatureExtractor(name);
}

export function checkImage(img: unknown): asserts img is ImageInput {
  const i = img as ImageInput;
  if (!i || typeof i.width !== 'number' || typeof i.height !== 'number' || !i.data || i.data.length !== i.width * i.height * 4)
    throw new EngineError('BAD_INPUT', '사진 데이터 모양이 맞지 않아요. (width×height×4 RGBA 픽셀이어야 해요)');
}

/** 'pixels': 박스 평균으로 size×size 흑백, 0~1 */
export function pixelFeatures(img: ImageInput, size = 8): number[] {
  checkImage(img);
  const out = new Array(size * size).fill(0);
  const cnt = new Array(size * size).fill(0);
  const { width: w, height: h, data } = img;
  for (let y = 0; y < h; y++) {
    const gy = Math.min(size - 1, Math.floor((y * size) / h));
    for (let x = 0; x < w; x++) {
      const gx = Math.min(size - 1, Math.floor((x * size) / w));
      const p = (y * w + x) * 4;
      out[gy * size + gx] += (0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]) / 255;
      cnt[gy * size + gx]++;
    }
  }
  return out.map((v, i) => (cnt[i] ? v / cnt[i] : 0));
}

registerFeatureExtractor('pixels', async () => ({ name: 'pixels', embed: async (img) => pixelFeatures(img) }));

/** MobileNet 추출기 설정 (createEngine({ mobilenet }) 에서 호출) */
export function configureMobileNet(opts: MobileNetOptions = {}) {
  registerFeatureExtractor('mobilenet', async () => {
    const tf = await import('@tensorflow/tfjs');
    const mn = await import('@tensorflow-models/mobilenet');
    await tf.ready();
    const model = await mn.load(
      opts.modelUrl
        ? { version: opts.version ?? 2, alpha: opts.alpha ?? 0.5, modelUrl: opts.modelUrl }
        : { version: opts.version ?? 2, alpha: opts.alpha ?? 0.5 },
    );
    return {
      name: 'mobilenet',
      async embed(img: ImageInput) {
        checkImage(img);
        const rgb = new Int32Array(img.width * img.height * 3);
        for (let i = 0, j = 0; i < img.data.length; i += 4) {
          rgb[j++] = img.data[i];
          rgb[j++] = img.data[i + 1];
          rgb[j++] = img.data[i + 2];
        }
        const emb = tf.tidy(() => model.infer(tf.tensor3d(rgb, [img.height, img.width, 3], 'int32'), true));
        const v = await emb.data();
        emb.dispose();
        return v;
      },
    };
  });
}

configureMobileNet();
