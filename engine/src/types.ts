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

export type Dataset = TabularDataset | ImageDataset;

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

export type ModelType = 'knn' | 'linear' | 'mlp' | 'transfer' | 'tree' | 'perceptron' | 'kmeans' | 'logistic';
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
}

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
  subsample(ds: TabularDataset, ratio: number, seed?: number): Promise<TabularDataset>;
  createModel(type: ModelType, config: ModelConfig): Promise<ModelHandle>;
}
