/**
 * ML 엔진 인터페이스 (프론트엔드 ↔ ML 엔진 계약) v0.4
 * v0.3: 1순위 확장 (tree, perceptron, kmeans, logistic, minmax, addProductFeature, 논리 게이트 데이터)
 * v0.4: 모델 역사 트랙 1순위 (T1 LeNet, T3 ResNet, T5 창 훑기·IoU, T7 YOLO, T9 RNN, T10 LSTM).
 *       엔진 담당 초안(ml-engine/contracts/history-track-v0.4.ts)을 그대로 합치고, 화면에 필요한 것 몇 가지를 "[화면 추가]"로 표시해 더했다.
 *       MLEngine 의 v0.4 메서드는 선택(?)이라, 없으면 화면이 가짜 엔진으로 넘어간다.
 *
 * 프론트엔드는 이 파일의 타입만 보고 엔진을 호출한다.
 * 실제 엔진은 `registerEngine(engine)`(src/engine/index.ts)로 끼워 넣으면 되고,
 * 그 전까지는 src/engine/mockEngine.ts 의 가짜 엔진이 같은 인터페이스로 동작한다.
 *
 * 규칙
 * - 모든 연산 메서드는 Promise 를 돌려준다(Web Worker 로 옮겨도 화면 코드가 바뀌지 않게).
 * - 엔진은 DOM 에 접근하지 않는다. 이미지는 ImageInput(픽셀 배열)로 받는다.
 * - 데이터는 외부로 보내지 않는다.
 */

// ---------- 데이터 ----------

/** 한 행: 특징 벡터 x 와 정답 y (분류: 클래스 번호, 회귀: 숫자) */
export interface Row {
  x: number[];
  y: number;
}

export interface TabularDataset {
  /** v0.9.7 그림을 바꾼 표: 그림 한 변 크기 */
  imageSize?: number;
  kind: 'table';
  name: string;
  /** 특징 이름, rows[i].x 와 길이가 같다 */
  features: string[];
  /** 정답 열 이름 */
  label: string;
  task: 'classification' | 'regression';
  /** 분류일 때 클래스 이름. y 는 이 배열의 인덱스 */
  classNames?: string[];
  rows: Row[];
  /** CSV 원본 열(표 보기용). 선택 사항 */
  raw?: { columns: string[]; records: (string | number)[][] };
}

/** 이미지 한 장: RGBA 픽셀 (ImageData 와 같은 모양) */
export interface ImageInput {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

export interface ImageDataset {
  kind: 'image';
  name: string;
  classes: { name: string; samples: ImageInput[] }[];
}

// ---------- v0.4 작은 이미지와 순서 데이터 ----------

/** 상자: 0~1 정규화 좌표, 왼쪽 위 (x, y) + 너비·높이 */
export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
  /** 클래스 번호 */
  cls: number;
  /** 탐지 결과에만: 신뢰도 0~1 */
  score?: number;
  /** 탐지 결과에만: 클래스 이름 (YOLOX 는 COCO 80종 한국어 이름) */
  label?: string;
}

export interface PixelRow { x: Float32Array | number[]; y: number; boxes?: Box[] }

/** 작은 흑백/컬러 이미지 묶음 (T1, T3, T5, T7). 픽셀은 0~1 실수, 행 우선 [h][w][c] 를 1차원으로 */
export interface PixelDataset {
  kind: 'pixels';
  name: string;
  width: number;
  height: number;
  channels: 1 | 3;
  classNames: string[];
  /** x.length = width*height*channels, y = 클래스 번호 (탐지 데이터는 -1 이어도 된다) */
  rows: PixelRow[];
}

/** 순서 데이터 (T9, T10). 토큰은 vocab 의 번호 */
export interface SequenceDataset {
  kind: 'sequence';
  name: string;
  vocab: string[];
  /** 'next' = 다음 토큰 맞히기(글자 생성), 'classify' = 순서 전체 → 클래스 하나 */
  task: 'next' | 'classify';
  sequences: number[][];
  /** classify 일 때 */
  labels?: number[];
  classNames?: string[];
  /** [화면 추가] classify: 답을 정하는 토큰과 끝 사이 거리 (거리별 정확도) */
  distances?: number[];
  /** [화면 추가] next: 원래 글 (보기용) */
  text?: string;
}

export type Dataset = TabularDataset | ImageDataset | PixelDataset | SequenceDataset;

export interface FeatureStat { name: string; mean: number; std: number; min: number; max: number }

export type SampleName = 'fruit' | 'study' | 'fruit_outlier' | 'study_pass';
export type GeneratorKind = 'spiral' | 'circles' | 'xor' | 'blobs' | 'moons' | 'gate_and' | 'gate_or' | 'gate_nand' | 'gate_xor';

// ---------- 모델 ----------

export type ModelType = 'knn' | 'linear' | 'mlp' | 'transfer' | 'tree' | 'perceptron' | 'kmeans' | 'logistic'
  /** v0.4: cnn (T1·T3 층 블록 컴파일), yolo (T7 초소형 격자 탐지기), rnn·lstm (T9·T10 순수 JS 화이트박스) */
  | 'cnn' | 'yolo' | 'rnn' | 'lstm';

export type Activation = 'relu' | 'tanh' | 'sigmoid';

export interface LayerSpec {
  units: number;
  activation: Activation;
}

/** v0.4 층 블록 (N16). 블록 하나 = 원소 하나. 출력층은 엔진이 붙인다 */
export type LayerBlock =
  | { kind: 'conv'; filters: number; kernel: number; activation?: Activation | 'linear'; stride?: number }
  | { kind: 'pool'; size: number; mode?: 'max' | 'avg' }
  | { kind: 'flatten' }
  | { kind: 'dense'; units: number; activation?: Activation | 'linear' }
  | { kind: 'dropout'; rate: number }
  /** 잔차 블록: conv-conv (+지름길). shortcut=false 면 같은 층의 평범한 망. repeat 로 [N]개 쌓기 */
  | { kind: 'residual'; filters: number; kernel?: number; shortcut: boolean; repeat?: number };

export interface ModelConfig {
  /** [v0.9.5] linear: 'exact' 면 step() 한 번에 최소제곱 정답 (중학교 '학습하기') */
  solver?: 'gd' | 'exact';
  /** [v0.5] seq2seq 어텐션, transformer·vit·word2vec·gan 설정 */
  attention?: boolean;
  depth?: number;
  heads?: number;
  dim?: number;
  positional?: boolean;
  window?: number;
  timesteps?: number;
  /** knn */
  k?: number;
  /** mlp: 은닉층 목록 (출력층은 데이터의 클래스 수로 엔진이 정한다) */
  layers?: LayerSpec[];
  /** mlp: L2 정규화 계수 (0 이면 없음) */
  l2?: number;
  /** 모든 경사하강 모델 */
  learningRate?: number;
  loss?: 'mse' | 'crossentropy';
  /** tree: 최대 깊이 */
  maxDepth?: number;
  /** perceptron: 손으로 정한 가중치·편향 (configure 로도 바꿈) */
  weights?: number[];
  bias?: number;
  /** kmeans: 군집 개수 */
  clusters?: number;
  /** v0.4 cnn, yolo: 층 블록 */
  blocks?: LayerBlock[];
  /** v0.4 yolo: 격자 크기 S (기본 4) */
  grid?: number;
  /** v0.4 rnn, lstm: 은닉 크기 (기본 32) */
  hidden?: number;
  /** v0.4 미니배치 크기 */
  batchSize?: number;
  /** v0.4 mlp: 크기가 같은 은닉층 사이에 지름길 (T3) */
  shortcut?: boolean;
  /** 재현용 시드 */
  seed?: number;
}

/** 학습 중 한 걸음(에폭)마다 엔진이 보내는 상태 */
export interface StepInfo {
  /** [v0.9.6] 이 걸음에서 새로 감지한 발산·과적합 (engine/src/core/signals.ts) */
  signals?: import('../../engine/src/core/signals').Signal[];
  /** [v0.5] 이 에폭에 걸린 시간(ms)과 계산 장치 (T2) */
  ms?: number;
  backend?: string;
  epoch: number;
  loss?: number;
  accuracy?: number;
  valLoss?: number;
  valAccuracy?: number;
  /** linear 전용: 현재 파라미터 (손실 등고선 위 점) */
  params?: { w: number; b: number };
  /** 손실이 발산하면 true (학습률이 너무 큼) */
  diverged?: boolean;
  /** kmeans: 더 이상 바뀌지 않음 */
  converged?: boolean;
  /** [화면 추가] v0.4 cnn: 이번 걸음의 층별 기울기 크기 (입력 쪽 층이 앞) */
  gradNorms?: { layer: string; norm: number }[];
}

export interface FitOptions {
  epochs?: number;
  validation?: Dataset;
  onStep?: (s: StepInfo) => void;
  signal?: AbortSignal;
}

export interface Prediction {
  /** 분류: 가장 높은 클래스 번호 / 회귀: 예측값 */
  value: number;
  /** 분류: 클래스별 확률 */
  probs?: number[];
}

export interface EvalResult {
  accuracy?: number;
  /** confusion[실제][예측] */
  confusion?: number[][];
  mse?: number;
  r2?: number;
  count: number;
  classNames?: string[];
  /** 오답 사례 (최대 50개) */
  mistakes?: { x: number[]; y: number; predicted: number }[];
  /** H11 집단별 정확도 */
  groups?: { name: string; accuracy: number; count: number }[];
  /** [화면 추가] v0.4 pixels: 오답 사례 (최대 24개, rows 인덱스) */
  mistakeIndices?: { index: number; y: number; predicted: number }[];
  /** [화면 추가] v0.4 sequence classify: 거리별 정확도 (RNN vs LSTM) */
  byDistance?: { distance: number; accuracy: number; count: number }[];
  /** [화면 추가] v0.4 yolo: 평균 IoU, 정밀도·재현율 (IoU 0.5 기준) */
  meanIoU?: number;
  precision?: number;
  recall?: number;
}

/** 결정트리 노드. 잎이면 feature 가 없다. 왼쪽 = x[feature] <= threshold */
export interface TreeNode {
  feature?: number;
  threshold?: number;
  gini: number;
  samples: number;
  /** 클래스별 개수 */
  counts: number[];
  prediction: number;
  left?: TreeNode;
  right?: TreeNode;
}

/** inspect() 요청: 필요한 것만 계산하게 한다 */
export interface InspectRequest {
  /** 2차원 특징 공간의 결정 경계 격자 */
  grid?: { xMin: number; xMax: number; yMin: number; yMax: number; resolution: number };
  /** linear: 손실 곡면 (w,b 격자) */
  lossSurface?: { data: TabularDataset; wMin: number; wMax: number; bMin: number; bMax: number; resolution: number };
  /** mlp: 이 입력에 대한 뉴런별 출력 */
  activationsFor?: number[];
  /** knn: 이 점의 이웃 K개 */
  neighborsFor?: number[];
  /** v0.4 cnn: 이 이미지의 층별 특징맵 */
  featureMapsFor?: number[] | Float32Array;
  /** v0.4 yolo: 이 이미지의 격자 칸별 예측 */
  gridFor?: number[] | Float32Array;
  /** v0.4 rnn, lstm: 이 순서의 시간별 은닉 상태 (lstm 은 게이트도) */
  statesFor?: number[];
}

export interface Inspection {
  /** [v0.9.6] 모든 모델: 같은 모양의 구조 요약 */
  structure?: import('../../engine/src/core/signals').StructureSummary;
  type: ModelType;
  /** grid[iy][ix] = 클래스 번호, gridProb[iy][ix] = 그 클래스 확률 */
  grid?: number[][];
  gridProb?: number[][];
  /** linear */
  params?: { w: number; b: number };
  lossSurface?: number[][];
  /** mlp: 층별 뉴런 수(입력·출력 포함)와 가중치 */
  architecture?: number[];
  weights?: number[][][];
  activations?: number[][];
  /** linear: 최소제곱 정답 위치 */
  leastSquares?: { w: number; b: number; loss: number };
  biases?: number[][];
  classNames?: string[];
  epoch?: number;
  /** linear: 지금까지 지나온 경로 */
  path?: { w: number; b: number; loss: number }[];
  /** tree */
  tree?: TreeNode;
  /** perceptron, logistic: z = weights·x + bias */
  linearModel?: { weights: number[]; bias: number };
  /** kmeans */
  centroids?: number[][];
  assignments?: number[];
  /** kmeans: 반복마다의 중심 위치 [반복][군집][좌표] */
  centroidPath?: number[][][];
  /** perceptron: 진리표 (z = 가중합, out = 출력) */
  truthTable?: { x: number[]; y: number; z: number; out: number }[];
  /** logistic: 특징 1개일 때 확률 곡선 */
  sigmoidCurve?: { x: number; p: number }[];
  featureImportance?: number[];
  /** knn */
  k?: number;
  neighbors?: { x: number[]; y: number; distance: number }[];
  /** v0.4 cnn·yolo: 층 요약 */
  /** name = 영문 층 이름(conv1, res2_a ...), label = 화면용 한국어 이름 */
  layers?: { name: string; label?: string; kind: string; outputShape: number[]; params: number }[];
  totalParams?: number;
  /** v0.4 cnn: featureMaps[층][채널] = h×w 2차원 배열 (conv·pool 층만, 채널은 최대 16개) */
  featureMaps?: { layer: string; maps: number[][][] }[];
  /** [화면 추가] v0.4 cnn: 첫 합성곱 층 필터 [필터][세로][가로] (첫 입력 채널) */
  filters?: number[][][];
  /** v0.4 cnn: 최근 step 의 층별 기울기 크기 (L2 노름). gradHistory[에폭][층] */
  gradNorms?: { layer: string; norm: number }[];
  gradHistory?: number[][];
  /** v0.4 첫 에폭의 층별 기울기 크기 */
  firstGradNorms?: { layer: string; norm: number }[];
  /** v0.4 yolo: cells[iy][ix] = { obj, cls, box } */
  cells?: { obj: number; cls: number; box: Box }[][];
  /** v0.4 rnn·lstm: states[t] = 은닉 벡터 */
  states?: number[][];
  /** v0.4 lstm: gates[t] = { input, forget, output } 각 은닉 크기 벡터 */
  gates?: { input: number[]; forget: number[]; output: number[] }[];
  /** v0.4 rnn·lstm: 다음 토큰 확률 (statesFor 마지막 시점) */
  nextProbs?: number[];
}

export interface ModelHandle {
  readonly type: ModelType;
  readonly config: ModelConfig;
  /** 학습 설정 바꾸기 (학습 설정 블록) */
  configure(patch: Partial<ModelConfig>): void;
  /** 여러 에폭 학습. knn 은 데이터를 외우고 바로 끝난다 */
  fit(data: Dataset, opts?: FitOptions): Promise<StepInfo>;
  /** 한 걸음(1 에폭 또는 1 배치) 학습 */
  step(data: Dataset, opts?: { validation?: Dataset }): Promise<StepInfo>;
  predict(x: number[] | ImageInput): Promise<Prediction>;
  evaluate(data: Dataset): Promise<EvalResult>;
  inspect(req?: InspectRequest): Promise<Inspection>;
  dispose(): void;
  /** 처음 상태로 되돌리기 (선택) */
  reset?(): void;
  /** v0.4 yolo: 이미지 → 상자 (NMS 후). [화면 추가] nms:false 면 점수 기준만 넘은 상자를 정리 없이 */
  detect?(image: number[] | Float32Array, opts?: { score?: number; iou?: number; nms?: boolean }): Promise<Box[]>;
  /** v0.4 cnn: 여러 장 한 번에 예측 */
  predictMany?(images: ImageInput[]): Promise<Prediction[]>;
  /** v0.4 rnn·lstm(task 'next'): 시작 글자로 n 글자 만들기 (엔진은 이어 쓴 부분만 돌려준다) */
  generate?(prompt: string, n: number, opts?: { temperature?: number; seed?: number }): Promise<string>;
}

export interface MLEngine {
  readonly name: string;
  loadSample(name: SampleName): Promise<TabularDataset>;
  generate(kind: GeneratorKind, opts: { n: number; noise: number; seed?: number }): Promise<TabularDataset>;
  /** CSV 텍스트 → 표 데이터. label 을 안 주면 마지막 열 */
  parseCSV(text: string, opts?: { name?: string; label?: string }): Promise<TabularDataset>;
  /** 특징 열 고르기 (raw 가 있으면 raw 에서 다시 만든다) */
  selectFeatures(ds: TabularDataset, features: string[], label?: string): Promise<TabularDataset>;
  split(ds: TabularDataset, trainRatio: number, seed?: number): Promise<{ train: TabularDataset; test: TabularDataset }>;
  /** 특징 크기 맞추기(표준화: 평균 0, 표준편차 1). stats 를 주면 그 값으로 변환(테스트 데이터용) */
  normalize(ds: TabularDataset, stats?: { mean: number[]; std: number[] }): Promise<{ data: TabularDataset; stats: { mean: number[]; std: number[] } }>;
  /** 최소-최대 정규화 (0~1). 테스트 데이터는 훈련의 stats 로 */
  minmax(ds: TabularDataset, stats?: { min: number[]; max: number[] }): Promise<{ data: TabularDataset; stats: { min: number[]; max: number[] } }>;
  /** 두 특징의 곱을 새 특징 'a×b' 로 더하기 */
  addProductFeature(ds: TabularDataset, a: string, b: string): Promise<TabularDataset>;
  /** 특징별 통계 (선택: 없으면 화면이 직접 계산) */
  featureStats?(ds: TabularDataset): Promise<FeatureStat[]> | FeatureStat[];
  /** 훈련 데이터 앞에서 n개만 남기기 (과적합 실험) */
  take(ds: TabularDataset, n: number, seed?: number): Promise<TabularDataset>;
  /** 훈련 데이터 일부만 남기기 (과적합 실험) */
  subsample(ds: TabularDataset, ratio: number, seed?: number): Promise<TabularDataset>;
  createModel(type: ModelType, config: ModelConfig): Promise<ModelHandle>;

  // ---------- v0.4 모델 역사 트랙 (모두 선택. 없으면 화면이 가짜 엔진을 쓴다) ----------
  /** 엔진이 만드는 합성 데이터: 16×16 도형 조각 (원·네모·세모·배경) */
  generatePixels?(kind: 'shapes', opts: { n: number; size?: number; seed?: number; noise?: number }): Promise<PixelDataset>;
  /** 64×64 화면에 도형 1~3개, 상자 정답 포함 (T5, T7 초소형 YOLO) */
  generateDetection?(opts: { n: number; size?: number; maxObjects?: number; seed?: number }): Promise<PixelDataset>;
  /** 콘텐츠 쪽 데이터 파일 → PixelDataset ('digits' 등) */
  loadPixels?(name: string): Promise<PixelDataset>;
  /** 문장 → 글자 단위 순서 데이터 */
  textToSequences?(text: string | string[], opts?: { unit?: 'char'; window?: number; name?: string }): Promise<SequenceDataset>;
  /** T10 합성 과제: remember_first(첫 글자 기억, length 로 거리 조절), brackets(괄호 짝 맞나) */
  generateSequenceTask?(kind: 'remember_first' | 'brackets', opts: { n: number; length: number; seed?: number; mixed?: boolean }): Promise<SequenceDataset>;
  /** [화면 추가] 작은 이미지·순서 데이터 나누기 (split 은 표 데이터 전용) */
  splitAny?<T extends PixelDataset | SequenceDataset>(ds: T, trainRatio: number, seed?: number): Promise<{ train: T; test: T }>;
  /** [화면 추가] T1: 그림 내용을 상하좌우로 최대 px 픽셀 무작위로 옮기기 (위치가 바뀌어도 알아보나?) */
  shiftPixels?(ds: PixelDataset, px: number, seed?: number): Promise<PixelDataset>;
  /** 상자 유틸 */
  iou?(a: Box, b: Box): number;
  nms?(boxes: Box[], opts?: { iou?: number; score?: number; perClass?: boolean }): Box[];
  /** T5: 분류 모델로 창을 옮겨 가며 훑기. targetClass 의 확률을 점수로. [화면 추가] checked = 분류기를 부른 횟수 */
  scanWindows?(model: ModelHandle, image: ImageInput | PixelRow, opts: { window: number; stride: number; targetClass: number; score?: number }): Promise<{ boxes: Box[]; heat: number[][]; ms: number; checked?: number }>;
  /** v0.4 미리 학습된 모델 (shape_classifier: 20×20 조각 → 배경·동그라미·네모·세모) */
  pretrained?(name: 'shape_classifier'): Promise<ModelHandle>;
  /** 사전학습 YOLOX-nano 로 탐지 (T7 ①). 처음 부를 때 모델(약 3.7MB) + ONNX Runtime(wasm) 을 내려받는다 */
  detect?(image: ImageInput, opts?: { score?: number; iou?: number; maxBoxes?: number }): Promise<{ boxes: Box[]; ms: number }>;
}
