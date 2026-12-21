/**
 * ML 엔진 인터페이스 (프론트엔드 ↔ ML 엔진 계약) v0.3 (v0.2 + 1순위 확장: tree, perceptron, kmeans, logistic, minmax, addProductFeature, 논리 게이트 데이터)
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

export type Dataset = TabularDataset | ImageDataset;

export interface FeatureStat { name: string; mean: number; std: number; min: number; max: number }

export type SampleName = 'fruit' | 'study' | 'fruit_outlier' | 'study_pass';
export type GeneratorKind = 'spiral' | 'circles' | 'xor' | 'blobs' | 'moons' | 'gate_and' | 'gate_or' | 'gate_nand' | 'gate_xor';

// ---------- 모델 ----------

export type ModelType = 'knn' | 'linear' | 'mlp' | 'transfer' | 'tree' | 'perceptron' | 'kmeans' | 'logistic';

export type Activation = 'relu' | 'tanh' | 'sigmoid';

export interface LayerSpec {
  units: number;
  activation: Activation;
}

export interface ModelConfig {
  /** tree */
  tree?: TreeNode;
  /** perceptron, logistic: z = weights·x + bias */
  linearModel?: { weights: number[]; bias: number };
  /** kmeans */
  centroids?: number[][];
  assignments?: number[];
  /** kmeans: 반복마다의 중심 위치 [반복][군집][좌표] */
  centroidPath?: number[][][];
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
  /** 재현용 시드 */
  seed?: number;
}

/** 학습 중 한 걸음(에폭)마다 엔진이 보내는 상태 */
export interface StepInfo {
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
}

export interface Inspection {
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
}
