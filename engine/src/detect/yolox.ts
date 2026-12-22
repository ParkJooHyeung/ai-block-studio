import { EngineError } from '../core/errors';
import type { Box, ImageInput } from '../types';
import { nms } from './boxes';

/**
 * 사전학습 YOLOX-nano 탐지 (T7 ①, N17·N20). Megvii YOLOX, Apache-2.0. COCO 80종.
 * ONNX Runtime Web 으로 브라우저 안에서 돌린다 (데이터는 밖으로 나가지 않음). 모델 약 3.7MB, 입력 416×416.
 * 앱은 모델 파일과 ort wasm 파일을 같이 올리고 configureYolox({ modelUrl, wasmPaths }) 로 위치를 알려 준다.
 */
export const COCO_KO = [
  '사람', '자전거', '자동차', '오토바이', '비행기', '버스', '기차', '트럭', '배', '신호등',
  '소화전', '정지 표지판', '주차 미터기', '벤치', '새', '고양이', '개', '말', '양', '소',
  '코끼리', '곰', '얼룩말', '기린', '배낭', '우산', '핸드백', '넥타이', '여행 가방', '원반',
  '스키', '스노보드', '공', '연', '야구 방망이', '야구 글러브', '스케이트보드', '서핑보드', '테니스 라켓', '병',
  '와인잔', '컵', '포크', '나이프', '숟가락', '그릇', '바나나', '사과', '샌드위치', '오렌지',
  '브로콜리', '당근', '핫도그', '피자', '도넛', '케이크', '의자', '소파', '화분', '침대',
  '식탁', '변기', 'TV', '노트북', '마우스', '리모컨', '키보드', '휴대폰', '전자레인지', '오븐',
  '토스터', '싱크대', '냉장고', '책', '시계', '꽃병', '가위', '곰 인형', '헤어드라이어', '칫솔',
];

export interface YoloxOptions {
  /** 모델 주소 (예: `${BASE}models/yolox_nano.onnx`) */
  modelUrl?: string;
  /** 모델 바이트를 직접 줄 때 (테스트·오프라인 캐시) */
  modelData?: Uint8Array | ArrayBuffer;
  /** onnxruntime-web wasm 파일이 있는 폴더 (예: `${BASE}ort/`) */
  wasmPaths?: string;
  /** 입력 크기 (nano = 416) */
  size?: number;
}

type Ort = typeof import('onnxruntime-web/wasm');
interface Session {
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: Float32Array; dims: readonly number[] }>>;
  inputNames: readonly string[];
  outputNames: readonly string[];
}

let options: YoloxOptions = { modelUrl: '/models/yolox_nano.onnx' };
let session: Promise<{ ort: Ort; s: Session }> | undefined;

export function configureYolox(o: YoloxOptions) {
  options = { ...options, ...o };
  session = undefined;
}

async function load() {
  session ??= (async () => {
    const ort = (await import('onnxruntime-web/wasm')) as Ort;
    if (options.wasmPaths) ort.env.wasm.wasmPaths = options.wasmPaths;
    ort.env.wasm.numThreads = 1; // 교실 기기 호환 (SharedArrayBuffer 없이)
    let bytes: Uint8Array;
    if (options.modelData) bytes = options.modelData instanceof Uint8Array ? options.modelData : new Uint8Array(options.modelData);
    else {
      const res = await fetch(options.modelUrl!);
      if (!res.ok) throw new EngineError('NO_FEATURE_EXTRACTOR', `탐지 모델 파일을 불러오지 못했어요. (${res.status})`);
      bytes = new Uint8Array(await res.arrayBuffer());
    }
    const s = (await ort.InferenceSession.create(bytes)) as unknown as Session;
    return { ort, s };
  })().catch((e) => {
    session = undefined;
    throw e instanceof EngineError ? e : new EngineError('NO_FEATURE_EXTRACTOR', '탐지 모델을 준비하지 못했어요. 모델 파일 위치를 확인하세요.', String(e));
  });
  return session;
}

/** 활동 화면에 들어갈 때 미리 불러오기 */
export async function preloadYolox() {
  await load();
}

/** RGBA → 레터박스 416×416, BGR, 0~255, CHW (YOLOX 공식 전처리: 왼쪽 위에 붙이고 나머지는 114) */
export function preprocess(img: ImageInput, size = 416) {
  const r = Math.min(size / img.height, size / img.width);
  const nw = Math.round(img.width * r);
  const nh = Math.round(img.height * r);
  const t = new Float32Array(3 * size * size).fill(114);
  const plane = size * size;
  for (let y = 0; y < nh; y++) {
    const sy = (y + 0.5) / r - 0.5;
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(img.height - 1, y0 + 1);
    const fy = Math.min(1, Math.max(0, sy - y0));
    for (let x = 0; x < nw; x++) {
      const sx = (x + 0.5) / r - 0.5;
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(img.width - 1, x0 + 1);
      const fx = Math.min(1, Math.max(0, sx - x0));
      for (let c = 0; c < 3; c++) {
        const p = (yy: number, xx: number) => img.data[(yy * img.width + xx) * 4 + c];
        const v = (1 - fy) * ((1 - fx) * p(y0, x0) + fx * p(y0, x1)) + fy * ((1 - fx) * p(y1, x0) + fx * p(y1, x1));
        // RGB → BGR
        t[(2 - c) * plane + y * size + x] = v;
      }
    }
  }
  return { tensor: t, ratio: r };
}

/** 출력 [N, 85] (cx, cy, w, h 는 격자 기준, obj·cls 는 시그모이드 후) → 원본 픽셀 상자 후보 */
export function decodeYolox(out: Float32Array, size: number, ratio: number, width: number, height: number, minScore: number): Box[] {
  const boxes: Box[] = [];
  let i = 0;
  for (const stride of [8, 16, 32]) {
    const g = size / stride;
    for (let gy = 0; gy < g; gy++)
      for (let gx = 0; gx < g; gx++, i++) {
        const o = i * 85;
        const obj = out[o + 4];
        if (obj < minScore) continue;
        let cls = 0;
        for (let k = 1; k < 80; k++) if (out[o + 5 + k] > out[o + 5 + cls]) cls = k;
        const score = obj * out[o + 5 + cls];
        if (score < minScore) continue;
        const cx = ((out[o] + gx) * stride) / ratio;
        const cy = ((out[o + 1] + gy) * stride) / ratio;
        const w = (Math.exp(out[o + 2]) * stride) / ratio;
        const h = (Math.exp(out[o + 3]) * stride) / ratio;
        const x1 = Math.max(0, cx - w / 2);
        const y1 = Math.max(0, cy - h / 2);
        const x2 = Math.min(width, cx + w / 2);
        const y2 = Math.min(height, cy + h / 2);
        boxes.push({ x: x1 / width, y: y1 / height, w: (x2 - x1) / width, h: (y2 - y1) / height, cls, score, label: COCO_KO[cls] });
      }
  }
  return boxes;
}

/** 사진 한 장 탐지. score 기본 0.3, iou 기본 0.45 (YOLOX 데모 값), nms: false 면 정리 전 후보 */
export async function detectYolox(
  img: ImageInput,
  opts: { score?: number; iou?: number; maxBoxes?: number; nms?: boolean } = {},
): Promise<{ boxes: Box[]; ms: number; candidates: number }> {
  if (!img || !img.data || img.data.length !== img.width * img.height * 4)
    throw new EngineError('BAD_INPUT', '사진 데이터 모양이 맞지 않아요. (width×height×4 RGBA 픽셀이어야 해요)');
  const { ort, s } = await load();
  const size = options.size ?? 416;
  const t0 = performance.now();
  const { tensor, ratio } = preprocess(img, size);
  const res = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', tensor, [1, 3, size, size]) });
  const out = res[s.outputNames[0]].data as Float32Array;
  const cand = decodeYolox(out, size, ratio, img.width, img.height, opts.score ?? 0.3);
  const boxes = opts.nms === false ? cand : nms(cand, { iou: opts.iou ?? 0.45, maxBoxes: opts.maxBoxes ?? 50 });
  return { boxes, ms: performance.now() - t0, candidates: cand.length };
}
