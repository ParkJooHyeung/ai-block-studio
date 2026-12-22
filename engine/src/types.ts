/**
 * ML 엔진 공개 타입.
 * 프론트엔드 계약 /mnt/project-files/frontend/contracts/engine-types.ts (v0.3)를 그대로 따르고,
 * "확장" 표시가 붙은 필드는 엔진이 더한 선택 사항이다 (없어도 v0.3 화면 코드는 그대로 동작).
 */

// ---------- 데이터 ----------

/** 한 행: 특징 벡터 x 와 정답 y (분류: 클래스 번호, 회귀: 숫자) */
export interface Row {
  x: number[];
  y: number;
  /** 확장: 집단 이름 (H11 집단별 정확도). CSV의 groupBy 열에서 채워진다 */
  group?: string;
}

export interface TabularDataset {
  kind: 'table';
  name: string;
  features: string[];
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

export type Dataset = TabularDataset | ImageDataset | SequenceDataset | PixelDataset;

/** v0.4: 순서 데이터 (T9, T10) */
export type { SequenceDataset } from './data/sequence';
import type { SequenceDataset } from './data/sequence';

/** v0.4: 상자. 0~1 정규화 좌표, (x, y) = 왼쪽 위 */
export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
  cls: number;
  score?: number;
  label?: string;
}

/** v0.4: 작은 이미지 묶음 (T1, T3, T7 직접 학습). 픽셀 0~1, [h][w][c] 행 우선을 1차원으로 */
export interface PixelDataset {
  kind: 'pixels';
  name: string;
  width: number;
  height: number;
  channels: 1 | 3;
  classNames: string[];
  rows: { x: Float32Array | number[]; y: number; boxes?: Box[] }[];
}

export type SampleName = 'fruit' | 'study' | (string & {});
/** 확장: 'moons' */
export type GeneratorKind =
  | 'spiral' | 'circles' | 'xor' | 'blobs' | 'moons'
  /** 논리 게이트 진리표 4점 (n, noise 무시). gate_nand 는 확장 */
  | 'gate_and' | 'gate_or' | 'gate_xor' | 'gate_nand';

export interface FeatureStat {
  name: string;
  mean: number;
  std: number;
  min: number;
  max: number;
}

// ---------- 모델 ----------

export type ModelType = 'knn' | 'linear' | 'mlp' | 'transfer' | 'tree' | 'perceptron' | 'kmeans' | 'logistic' | 'cnn' | 'yolo' | 'rnn' | 'lstm';
/** 확장: 'linear'(활성화 없음) */
export type Activation = 'relu' | 'tanh' | 'sigmoid' | 'linear';

export interface LayerSpec {
  units: number;
  activation: Activation;
}

export interface ModelConfig {
  /** knn */
  k?: number;
  /** mlp: 은닉층 목록 (출력층은 데이터의 클래스 수로 엔진이 정한다) */
  layers?: LayerSpec[];
  /** v0.4 mlp(T3): 크기가 같은 은닉층 사이에 지름길(잔차 연결)을 붙인다. (v0.4 부터 mlp 은닉층은 최대 24개) */
  shortcut?: boolean;
  /** mlp: L2 정규화 계수 (0 이면 없음) */
  l2?: number;
  learningRate?: number;
  loss?: 'mse' | 'crossentropy';
  seed?: number;
  /** 확장(mlp, transfer): 최적화기. 기본 'adam' */
  optimizer?: 'sgd' | 'adam';
  /** 확장(mlp, transfer): 미니배치 크기. 기본 32. step() 한 번 = 1에폭 */
  batchSize?: number;
  /** 확장(knn): 거리 'euclidean'(기본) | 'manhattan' */
  distance?: 'euclidean' | 'manhattan';
  /** 확장(transfer): 특징 추출기 이름. 기본 'mobilenet' */
  featureExtractor?: string;
  /** 확장(transfer): 분류 머리 은닉층 (기본 없음 = 소프트맥스 한 층) */
  headLayers?: LayerSpec[];
  /** tree: 최대 깊이 (기본 3) */
  maxDepth?: number;
  /** 확장(tree): 이보다 적은 샘플의 노드는 나누지 않음 (기본 2) */
  minSamples?: number;
  /** perceptron: 손으로 정한 가중치·편향. 주거나 configure 로 바꾸면 그 값으로 덮어쓴다 */
  weights?: number[];
  bias?: number;
  /** kmeans: 군집 개수 (기본 3) */
  clusters?: number;
  /** 확장(kmeans): 첫 중심 고르기. 기본 'random' (시드 고정 무작위 점) */
  init?: 'random' | 'kmeans++';
  /** 확장(kmeans): true 면 step() 이 할당과 중심 이동을 반 걸음씩 번갈아 한다 */
  halfStep?: boolean;
  /** 확장(logistic): 이 확률 이상이면 클래스 1 (기본 0.5) */
  threshold?: number;
  /** v0.4 cnn, yolo: 층 블록 (출력층은 엔진이 붙인다) */
  blocks?: LayerBlock[];
  /** v0.4 yolo: 격자 크기 S (기본 4) */
  grid?: number;
  /** v0.4 rnn, lstm: 은닉 크기 (기본 32) */
  hidden?: number;
}

export interface StepInfo {
  epoch: number;
  loss?: number;
  accuracy?: number;
  valLoss?: number;
  valAccuracy?: number;
  /** linear 전용: 현재 파라미터 (손실 등고선 위 점) */
  params?: { w: number; b: number };
  /** 확장: 손실이 너무 커져 발산했는지 (H4 학습률 너무 큼) */
  diverged?: boolean;
  /** kmeans: 더 이상 바뀌지 않음. perceptron: 한 바퀴 동안 틀린 것이 없음 */
  converged?: boolean;
  /** 확장(kmeans halfStep): 방금 한 반 걸음 */
  phase?: 'assign' | 'update';
}

export interface FitOptions {
  epochs?: number;
  validation?: Dataset;
  onStep?: (s: StepInfo) => void;
  signal?: AbortSignal;
}

export interface Prediction {
  value: number;
  probs?: number[];
  /** 확장: 분류일 때 클래스 이름 */
  label?: string;
}

export interface EvalResult {
  accuracy?: number;
  confusion?: number[][];
  mse?: number;
  count: number;
  /** 확장: confusion 의 행/열 순서 */
  classNames?: string[];
  /** 확장: 두 클래스일 때 클래스 1(양성) 기준 정밀도·재현율 */
  precision?: number;
  recall?: number;
  /** 확장: 회귀 결정계수 */
  r2?: number;
  /** 오답 사례 (최대 50개). index 는 확장: 데이터 행 번호 */
  mistakes?: { x: number[]; y: number; predicted: number; index?: number }[];
  /** H11 집단별 정확도 (행에 group 이 있을 때) */
  groups?: { name: string; accuracy: number; count: number }[];
}

export interface InspectRequest {
  grid?: { xMin: number; xMax: number; yMin: number; yMax: number; resolution: number };
  lossSurface?: { data: TabularDataset; wMin: number; wMax: number; bMin: number; bMax: number; resolution: number };
  activationsFor?: number[];
  /** 확장(knn): 이 점의 이웃 K개 */
  neighborsFor?: number[];
  /** v0.4 cnn: 이 이미지(픽셀 배열)의 층별 특징맵 */
  featureMapsFor?: number[] | Float32Array;
  /** v0.4 yolo: 이 이미지의 격자 칸별 예측 */
  gridFor?: number[] | Float32Array;
  /** v0.4 rnn·lstm: 이 순서(글자 번호 또는 문자열)의 시간별 은닉 상태 */
  statesFor?: number[] | string;
  /** v0.4 rnn·lstm: statesFor 와 함께, 기울기 크기를 잴 정답 (없으면 모델이 고른 답) */
  labelFor?: number;
}

export interface Inspection {
  type: ModelType;
  /** grid[iy][ix] = 클래스 번호 (iy=0 이 yMin), gridProb[iy][ix] = 그 클래스 확률 */
  grid?: number[][];
  gridProb?: number[][];
  params?: { w: number; b: number };
  /** lossSurface[iw][ib] 가 아니라 [ib][iw]: 행 = b, 열 = w (격자와 같은 y-행 규칙) */
  lossSurface?: number[][];
  architecture?: number[];
  /** weights[층][출력뉴런][입력뉴런] */
  weights?: number[][][];
  /** 확장: biases[층][출력뉴런] */
  biases?: number[][];
  /** activations[층][뉴런], 0번 = 입력 */
  activations?: number[][];
  k?: number;
  /** 확장(linear): 학습 경로 (reset 이후 매 걸음) */
  path?: { w: number; b: number; loss: number }[];
  /** 확장(linear): 최소제곱 정답 (학습 데이터 기준) */
  leastSquares?: { w: number; b: number; loss: number };
  /** knn: neighborsFor 결과 (가까운 순). index 는 확장: 훈련 행 번호 */
  neighbors?: { x: number[]; y: number; distance: number; index?: number }[];
  /** 확장: 지금까지 학습한 에폭 수 */
  epoch?: number;
  /** 확장: 클래스 이름 */
  classNames?: string[];
  /** tree */
  tree?: TreeNode;
  /** 확장(tree): 특징별 중요도 (지니 감소량 합, 합계 1) */
  featureImportance?: number[];
  /** perceptron, logistic: z = weights·x + bias */
  linearModel?: { weights: number[]; bias: number };
  /** perceptron: 진리표 (z = 가중합, out = 출력). 학습/마지막 데이터 기준 */
  truthTable?: { x: number[]; y: number; z: number; out: number }[];
  /** logistic: 특징 1개일 때 확률 곡선 (데이터 범위 ±10%, 101점) */
  sigmoidCurve?: { x: number; p: number }[];
  /** kmeans */
  centroids?: number[][];
  assignments?: number[];
  /** kmeans: [반복][군집][좌표]. 0번 = 첫 중심 */
  centroidPath?: number[][][];
  /** 확장(kmeans): 다음에 할 반 걸음 */
  phase?: 'assign' | 'update';
  /** v0.4 cnn·yolo: 층 요약 */
  /** name = 영문 층 이름(conv1, res2_a ...), label = 화면용 한국어 이름 */
  layers?: { name: string; label?: string; kind: string; outputShape: number[]; params: number }[];
  totalParams?: number;
  /** v0.4 cnn: featureMaps[층].maps[채널] = h×w (conv·pool·residual 층, 채널 최대 16개) */
  featureMaps?: { layer: string; maps: number[][][] }[];
  /** v0.4 cnn: 첫 합성곱 층 필터 [필터][h][w] (첫 입력 채널) */
  filters?: number[][][];
  /** v0.4 cnn: 마지막 step 의 층별 기울기 크기 (L2 노름), gradHistory[에폭][층] */
  gradNorms?: { layer: string; norm: number }[];
  gradHistory?: number[][];
  /** v0.4 mlp·cnn: 학습 첫 배치(가중치 갱신 전)의 층별 기울기 노름. T3 "첫 층 기울기" 카드용 */
  firstGradNorms?: { layer: string; norm: number }[];
  /** v0.4 yolo: cells[iy][ix] (iy=0 이 위) */
  cells?: { obj: number; cls: number; probs: number[]; box: Box }[][];
  /** v0.4 rnn·lstm: states[t] = 은닉 벡터, memory[t] = LSTM 기억 셀 */
  states?: number[][];
  memory?: number[][];
  /** v0.4 lstm: gates[t] */
  gates?: { input: number[]; forget: number[]; output: number[] }[];
  /** v0.4 rnn·lstm: statesFor 마지막 다음 토큰(또는 클래스) 확률 */
  nextProbs?: number[];
  vocab?: string[];
  /** v0.4 rnn·lstm: gradThroughTime[t] = t 시점 입력에 닿는 기울기 크기 ‖∂L/∂z_t‖ (마지막 시점 손실 기준). 시간을 거슬러 갈수록 줄어드는 정도 */
  gradThroughTime?: number[];
}

/** v0.4 층 블록 (N16). 블록 하나 = 원소 하나 */
export type LayerBlock =
  | { kind: 'conv'; filters: number; kernel: number; activation?: 'relu' | 'tanh' | 'sigmoid' | 'linear'; stride?: number }
  | { kind: 'pool'; size: number; mode?: 'max' | 'avg' }
  | { kind: 'flatten' }
  | { kind: 'dense'; units: number; activation?: 'relu' | 'tanh' | 'sigmoid' | 'linear' }
  | { kind: 'dropout'; rate: number }
  /** 잔차 블록: conv-conv (+ 지름길). shortcut=false 면 같은 모양의 평범한 망. repeat 로 [N]개 쌓기 */
  | { kind: 'residual'; filters: number; kernel?: number; shortcut: boolean; repeat?: number };

export interface TreeNode {
  feature?: number;
  threshold?: number;
  gini: number;
  samples: number;
  /** 클래스별 개수 */
  counts: number[];
  prediction: number;
  /** x[feature] <= threshold 이면 left */
  left?: TreeNode;
  right?: TreeNode;
  /** 확장 */
  featureName?: string;
  depth?: number;
}

export interface ModelHandle {
  readonly type: ModelType;
  readonly config: ModelConfig;
  configure(patch: Partial<ModelConfig>): void;
  fit(data: Dataset, opts?: FitOptions): Promise<StepInfo>;
  step(data: Dataset, opts?: { validation?: Dataset }): Promise<StepInfo>;
  predict(x: number[] | ImageInput): Promise<Prediction>;
  evaluate(data: Dataset): Promise<EvalResult>;
  inspect(req?: InspectRequest): Promise<Inspection>;
  dispose(): void;
  /** 확장: 학습 상태를 처음으로 (처음부터 버튼) */
  reset?(): void;
  /** v0.4 yolo: 그림 → 상자. nms: false 면 정리 전 */
  /** v0.4 cnn: 여러 그림을 한 번에 예측 (창 훑기가 씀) */
  predictMany?(xs: (number[] | Float32Array | ImageInput)[]): Promise<Prediction[]>;
  detect?(image: number[] | Float32Array | ImageInput, opts?: { score?: number; iou?: number; nms?: boolean }): Promise<Box[]>;
  /** v0.4 rnn·lstm('next'): 시작 글자에 이어 n 글자 만들기 */
  generate?(prompt: string, n: number, opts?: { temperature?: number; seed?: number; stopAtEnd?: boolean }): Promise<string>;
}

export interface MLEngine {
  readonly name: string;
  loadSample(name: SampleName): Promise<TabularDataset>;
  generate(kind: GeneratorKind, opts: { n: number; noise: number; seed?: number }): Promise<TabularDataset>;
  parseCSV(text: string, opts?: { name?: string; label?: string; groupBy?: string }): Promise<TabularDataset>;
  selectFeatures(ds: TabularDataset, features: string[], label?: string): Promise<TabularDataset>;
  split(ds: TabularDataset, trainRatio: number, seed?: number): Promise<{ train: TabularDataset; test: TabularDataset }>;
  /** 특징 크기 맞추기(표준화: 평균 0, 표준편차 1). stats 를 주면 그 값으로 변환(테스트 데이터용) */
  normalize(
    ds: TabularDataset,
    stats?: { mean: number[]; std: number[] },
  ): Promise<{ data: TabularDataset; stats: { mean: number[]; std: number[] } }>;
  /** 훈련 데이터 n개만 남기기 (과적합 실험) */
  take(ds: TabularDataset, n: number, seed?: number): Promise<TabularDataset>;
  /** 최소-최대 정규화 (0~1). 테스트 데이터는 훈련의 stats 로 */
  minmax(
    ds: TabularDataset,
    stats?: { min: number[]; max: number[] },
  ): Promise<{ data: TabularDataset; stats: { min: number[]; max: number[] } }>;
  /** 두 특징의 곱을 새 특징 'a×b' 로 더하기 */
  addProductFeature(ds: TabularDataset, a: string, b: string): Promise<TabularDataset>;
  featureStats?(ds: TabularDataset): Promise<FeatureStat[]> | FeatureStat[];
  // ----- v0.4 모델 역사 트랙 (화면 쪽에서는 선택) -----
  /** 'shapes' = 도형 분류(T1·T3), 'patches' = 배경 포함 4종 조각(T5 창 분류기) */
  generatePixels(kind: 'shapes' | 'patches', opts: { n: number; size?: number; seed?: number; noise?: number }): Promise<PixelDataset>;
  generateDetection(opts: { n: number; size?: number; maxObjects?: number; seed?: number; noise?: number }): Promise<PixelDataset>;
  loadPixels(name: string): Promise<PixelDataset>;
  textToSequences(text: string | string[], opts?: { window?: number; name?: string }): Promise<SequenceDataset>;
  generateSequenceTask(kind: 'remember_first' | 'brackets', opts: { n: number; length: number; seed?: number; easy?: boolean; mixed?: boolean }): Promise<SequenceDataset>;
  concatSequences(ds: SequenceDataset[], name?: string): Promise<SequenceDataset>;
  splitAny<T extends PixelDataset | SequenceDataset>(ds: T, ratio: number, seed?: number): Promise<{ train: T; test: T }>;
  shiftPixels(ds: PixelDataset, px: number, seed?: number): Promise<PixelDataset>;
  iou(a: Box, b: Box): number;
  nms(boxes: Box[], opts?: { iou?: number; score?: number; perClass?: boolean; maxBoxes?: number }): Box[];
  scanWindows(
    model: Pick<ModelHandle, 'predict'>,
    image: ImageInput | { x: Float32Array | number[]; width: number; height: number; channels: 1 | 3 },
    opts: { window: number; stride: number; targetClass: number; score?: number },
  ): Promise<{ boxes: Box[]; heat: number[][]; checked: number; ms: number }>;
  detect(image: ImageInput, opts?: { score?: number; iou?: number; maxBoxes?: number; nms?: boolean }): Promise<{ boxes: Box[]; ms: number; candidates: number }>;
  subsample(ds: TabularDataset, ratio: number, seed?: number): Promise<TabularDataset>;
  createModel(type: ModelType, config: ModelConfig): Promise<ModelHandle>;
  /** v0.4 미리 학습된 모델. 'shape_classifier' = T5 도형 조각 분류기(20×20, 배경·동그라미·네모·세모). 처음 부를 때 엔진이 합성 조각으로 몇 초 학습하고 기억해 둔다 */
  pretrained(name: 'shape_classifier'): Promise<ModelHandle>;
}
