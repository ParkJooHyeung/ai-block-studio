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
  /** v0.9.7 초등 apples_*: 정해 둔 공부(train)·시험(test) 카드. split() 이 무작위 대신 이 칸을 따른다 */
  split?: 'train' | 'test';
  /** v0.9.7 초등: 그림 카드에 쓸 글 */
  card?: string;
}

export interface TabularDataset {
  /** v0.9.7 그림(ImageDataset)에서 바꾼 표면 그림 한 변 크기. 예측 때 그림을 같은 크기로 바꾼다 */
  imageSize?: number;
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
  /** v0.5 ring8: 덩어리 중심과 σ (생성 모델 modesCovered 채점용) */
  modes?: number[][];
  modeSigma?: number;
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

export type Dataset = TabularDataset | ImageDataset | SequenceDataset | PixelDataset | SegmentationDataset | WordCorpus | Seq2SeqDataset | CaptionDataset | ShapeCaptionDataset | VideoDataset | TimeSeries;

/** v0.5: 분할(T8), 낱말(T11), 바꾸기 쌍(T12) */
export type { SegmentationDataset, WordCorpus, Seq2SeqDataset } from './data/v05';
import type { SegmentationDataset, WordCorpus, Seq2SeqDataset } from './data/v05';
export type { BPEResult } from './data/bpe';
export type { CaptionDataset } from './models/clip';
export type { ShapeCaptionDataset } from './models/captioner';
export type { VideoDataset } from './models/video';
export type { QueryPrediction } from './models/detr';
export type { AudioClip } from './data/audio';
export type { RagDoc, RagIndex, RagHit } from './data/rag';
import type { CaptionDataset } from './models/clip';
import type { ShapeCaptionDataset } from './models/captioner';
import type { VideoDataset } from './models/video';
import type { QueryPrediction } from './models/detr';
import type { AudioClip } from './data/audio';
import type { RagDoc, RagIndex, RagHit } from './data/rag';
import type { BPEResult } from './data/bpe';
import type { ForecastResult, TimeSeries } from './ts/timeseries';
export type { ForecastResult, TimeSeries, AnomalyResult } from './ts/timeseries';
import type { AttackCurvePoint, AttackResult, ImportanceResult, SaliencyResult } from './eval/trust';
import type { FederatedOptions, FederatedResult, PrivateOptions, PrivateResult } from './models/private';
export type { AttackCurvePoint, AttackResult, ImportanceResult, SaliencyResult } from './eval/trust';
export type { FederatedOptions, FederatedResult, PrivateOptions, PrivateResult } from './models/private';
export interface SizeResult {
  size: { depth: number; dim: number; heads: number; context: number };
  params: number;
  loss: number;
  valLoss?: number;
  ms: number;
}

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
  | 'gate_and' | 'gate_or' | 'gate_xor' | 'gate_nand'
  /** v0.5 T17·T18 생성 모델용 2D 점 (반지름 2 원 위 8 덩어리, noise = σ) */
  | 'ring8';

export interface FeatureStat {
  name: string;
  mean: number;
  std: number;
  min: number;
  max: number;
}

// ---------- 모델 ----------

export type ModelType = 'knn' | 'linear' | 'mlp' | 'transfer' | 'tree' | 'perceptron' | 'kmeans' | 'logistic' | 'cnn' | 'yolo' | 'rnn' | 'lstm' | 'unet' | 'word2vec' | 'seq2seq' | 'transformer' | 'vit' | 'gan' | 'vae' | 'contrastive' | 'diffusion' | 'flow' | 'ssm' | 'clip' | 'detr' | 'video_diffusion' | 'captioner' | 'forecast_rnn';
/** 확장: 'linear'(활성화 없음) */
export type Activation = 'relu' | 'tanh' | 'sigmoid' | 'linear';

export interface LayerSpec {
  units: number;
  activation: Activation;
}

export interface ModelConfig {
  /** v0.9 forecast_rnn H32: 셀 (lstm 기본, gru, rnn), 지난 날 수 (기본 28), 예측할 날 수 (기본 1). 은닉 크기는 hidden (기본 16) */
  cell?: 'lstm' | 'gru' | 'rnn';
  lags?: number;
  horizon?: number;
  /** v0.9 mlp·cnn H23: 적대적 학습 세기 eps (0/없음 = 끔). 에폭마다 공격 예제를 새로 만들어 함께 학습 */
  adversarial?: number;
  /** v0.7 ssm: 상태 크기 (기본 16), 선택적으로 잊기 (기본 true) */
  state?: number;
  /** v0.7 DETR 쿼리 수 */
  queries?: number;
  /** v0.9.4 DETR: 미리 학습한 체크포인트 (public/models/detr_q{N}.json 내용). 주면 그 상태에서 이어 학습 */
  checkpoint?: unknown;
  /** v0.7 DETR 뒤집기 데이터 불리기 (기본 켬) */
  augment?: boolean;
  /** v0.7 영상 디퓨전: 시공간 패치 두께 (기본 2, 크기는 patch 기본 4), 프레임 함께 (기본 true) */
  tpatch?: number;
  joint?: boolean;
  /** v0.7 캡션 모델: 시각 토큰 수 (4/16/64, 기본 16), 배우는 연결 층 (기본 true) */
  tokens?: number;
  /** v0.7 unet: 물체 픽셀 손실 무게 (기본 4, 1 = 예전처럼 모두 같게) */
  fgWeight?: number;
  bridge?: boolean;
  selective?: boolean;
  /** v0.6 vae: KL 벌점 켜기 (기본 true, 끄면 평범한 오토인코더) */
  kl?: boolean;
  /** v0.6 diffusion: 이름표를 조건으로 넣기 (그림 데이터 기본 true), 학습 중 조건 지우기 비율 (기본 0.1) */
  conditional?: boolean;
  dropCondition?: number;
  /** v0.6 diffusion: 그림의 노이즈 예측 모델. 'mlp' (기본: 그림을 펴서 깨끗한 그림을 맞힘, 뉴런 수 = hidden 기본 128) 또는 'unet' (노이즈를 맞힘) */
  denoiser?: 'unet' | 'mlp' | 'transformer';
  /** v0.6 contrastive: 온도 (기본 0.2), 변형 밀기 칸 수 (기본 2), 변형 노이즈 표준편차 (기본 0.05) */
  temperature?: number;
  augShift?: number;
  augNoise?: number;
  /** v0.5 unet: 줄이기 단계 수(기본 2), 첫 단계 필터 수(기본 8), 건너 잇기(기본 true) */
  levels?: number;
  filters?: number;
  skip?: boolean;
  /** v0.5 word2vec: 차원(기본 16), 주변 창(기본 2), 부정 표본 수(기본 5). transformer·vit 도 dim(기본 32) 을 쓴다 */
  dim?: number;
  window?: number;
  negatives?: number;
  /** v0.5 seq2seq: 어텐션 켜기(기본 true). 은닉 크기는 hidden(기본 32) */
  attention?: boolean;
  /** v0.5 transformer·vit: 층 수(기본 2), 헤드 수(기본 2), 문맥 길이(transformer, 기본 32), 위치 정보(기본 true), 패치 크기(vit, 기본 7) */
  depth?: number;
  heads?: number;
  context?: number;
  positional?: boolean;
  patch?: number;
  /** v0.5 diffusion: 노이즈 걸음 수 T (기본 100, β 0.1/T~20/T 선형 = DDPM 1e-4~0.02 를 T 에 맞춰 늘림) */
  timesteps?: number;
  /** v0.6 transformer: 'next' = 다음 토큰(GPT), 'mask' = 빈칸 15% 맞히기(BERT, 앞뒤 모두 봄) */
  objective?: 'next' | 'mask';
  /** v0.6 transformer: MoE 전문가 수 (0 또는 없음 = 보통 MLP) */
  experts?: number;
  /** v0.6 transformer: MoE 토큰마다 쓰는 전문가 수 (기본 1) */
  topK?: number;
  /** v0.9.5 linear: 'exact' 면 step() 한 번에 최소제곱 정답으로 맞춘다 (중학교 '학습하기'). 기본 'gd' (경사하강 한 걸음) */
  solver?: 'gd' | 'exact';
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
  /** v0.9.6 이 걸음에서 새로 감지한 발산·과적합 (fit 이 붙인다. 같은 종류·세기는 한 번만) */
  signals?: import('./core/signals').Signal[];
  /** v0.5 그림·TF.js 모델: 이 에폭에 걸린 시간(ms)과 계산 장치 (T2) */
  ms?: number;
  backend?: string;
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
  /** v0.9.7 분류: 시험 예시마다 맞힘·틀림 (그림 카드용, 앞 200개) */
  items?: { index: number; label: number; predicted: number; correct: boolean; confidence?: number }[];
  /** v0.7 점 생성: 데이터 점마다 가장 가까운 만든 점까지 평균 거리 (덮는 정도) */
  coverageError?: number;
  /** v0.6 vae: 복원 오차 (픽셀 평균제곱오차, 픽셀 0~1) */
  reconError?: number;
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
  groups?: { name: string; accuracy: number; count: number; share?: number; recall?: number; positiveRate?: number }[];
  /** v0.9 H11: 집단 정확도 중 가장 큰 값 − 가장 작은 값, 가장 낮은 집단 정확도 */
  groupGap?: number;
  groupAccuracyMin?: number;
  /** v0.5 unet: 픽셀 정확도, 클래스별 IoU, 평균 IoU (yolo 의 meanIoU 와 이름만 같음) */
  pixelAccuracy?: number;
  classIoU?: number[];
  meanIoU?: number;
  /** v0.5 seq2seq: accuracy = 통째로 맞힌 비율, charAccuracy = 글자 정확도 */
  charAccuracy?: number;
  /** v0.9 forecast_rnn: 평균 절대 오차 (horizon 개 평균), 예측 거리별 MAE, 예측값 */
  mae?: number;
  maeByHorizon?: number[];
  forecast?: ForecastResult;
  loss?: number;
  /** v0.5 gan·diffusion(2D 점): 만든 점마다 가장 가까운 데이터 점까지 거리의 평균, 덩어리 중심 3σ 안에 20개 이상 든 덩어리 수 */
  sampleError?: number;
  modesCovered?: number;
}

export interface InspectRequest {
  /** v0.5 unet: 이 그림의 분할 결과 */
  segmentFor?: number[] | Float32Array;
  /** v0.5 word2vec: 이 낱말과 비슷한 낱말 k 개 */
  similarTo?: string;
  k?: number;
  /** v0.5 seq2seq: 이 입력을 바꾼 결과와 어텐션 */
  translateFor?: string;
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
  /** v0.9.6 모든 모델: 같은 모양의 구조 요약 (층 수, 뉴런 수, 활성화, K, 깊이, 필터 수, 드롭아웃) */
  structure?: import('./core/signals').StructureSummary;
  /** v0.5 unet */
  segmentation?: { mask: number[][]; probs?: number[][][] };
  /** v0.5 word2vec: 낱말별 벡터, 2D 지도(주성분), 비슷한 낱말 */
  embeddings?: number[][];
  projection?: { word: string; x: number; y: number; count: number }[];
  similar?: { word: string; score: number }[];
  /** v0.5 seq2seq: attention[출력 글자][입력 글자] */
  translation?: { input: string; output: string; attention?: number[][] };
  /** v0.5 transformer·vit: attention[층][헤드][쿼리][키]. vit 는 키 0 = 분류 토큰, 나머지 = 패치(행 우선) */
  attention?: number[][][][];
  tokens?: string[];
  patchGrid?: [number, number];
  /** v0.5 생성 모델: 고정 노이즈로 만든 그림(또는 2D 점) 16개 */
  samples?: number[][];
  /** v0.5 vae: 잠재 공간 격자를 디코더로 그린 그림 [행][열][픽셀] */
  latentGrid?: number[][][];
  /** v0.5 diffusion: 걸음 t 에서 원래 그림이 남는 비율(signal)과 노이즈 비율 */
  schedule?: { t: number; signal: number; noise: number }[];
  /** grid[iy][ix] = 클래스 번호 (iy=0 이 yMin), gridProb[iy][ix] = 그 클래스 확률 */
  grid?: number[][];
  gridProb?: number[][];
  params?: { w: number; b: number };
  /** lossSurface[iw][ib] 가 아니라 [ib][iw]: 행 = b, 열 = w (격자와 같은 y-행 규칙) */
  lossSurface?: number[][];
  architecture?: number[];
  /** v0.6 transformer: 전체·학습하는·토큰당 활성(MoE) 파라미터 수와 비율 */
  paramCounts?: { total: number; trainable: number; active: number; trainableRatio: number; activeRatio: number; loraRank: number };
  /** v0.6 transformer MoE: statesFor 문장의 층별 라우터. picks[토큰][k], probs[토큰][전문가], usage[전문가] = 고른 비율 */
  router?: { picks: number[][]; probs: number[][]; usage: number[] }[];
  /** v0.6 transformer MoE: 지난 에폭 평균 부하 균형 벌점 (1 = 고르게) */
  auxLoss?: number;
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
  /** opts (v0.7): detr { score, nms }, clip { form }, video_diffusion { n, steps }, captioner { examples } */
  evaluate(data: Dataset, opts?: Record<string, unknown>): Promise<EvalResult>;
  inspect(req?: InspectRequest): Promise<Inspection>;
  dispose(): void;
  /** 확장: 학습 상태를 처음으로 (처음부터 버튼) */
  reset?(): void;
  /** v0.4 yolo: 그림 → 상자. nms: false 면 정리 전 */
  /** v0.4 cnn: 여러 그림을 한 번에 예측 (창 훑기가 씀) */
  predictMany?(xs: (number[] | Float32Array | ImageInput)[]): Promise<Prediction[]>;
  /** v0.5 unet: 그림 → 픽셀마다 클래스 번호 mask[행][열] */
  segment?(image: number[] | Float32Array | ImageInput): Promise<number[][]>;
  /** v0.5 gan·vae·diffusion: 새 그림(또는 2D 점) n 개. diffusion 은 label·guidance·steps, trajectory */
  sample?(n: number, opts?: { seed?: number; label?: number; guidance?: number; steps?: number }): Promise<{ images: number[][]; labels?: number[]; trajectory?: number[][][]; ms: number }>;
  /** v0.5 vae: 그림 → 다시 그린 그림 */
  reconstruct?(x: number[] | Float32Array): Promise<number[]>;
  /** v0.5 vae: 그림들의 잠재 좌표 (앞 두 차원) */
  latent?(data: PixelDataset): Promise<{ x: number; y: number; label: number }[]>;
  /** v0.5 contrastive: 정답 없이 배운 임베딩 */
  embeddings?(data: PixelDataset): Promise<number[][]>;
  /** v0.5 word2vec */
  similar?(word: string, k?: number): Promise<{ word: string; score: number }[]>;
  analogy?(a: string, b: string, c: string, k?: number): Promise<{ word: string; score: number }[]>;
  /** v0.5 seq2seq: 입력 문자열 → 바꾼 문자열과 attention[출력 글자][입력 글자] */
  translate?(text: string): Promise<{ output: string; attention?: number[][] }>;
  detect?(image: number[] | Float32Array | ImageInput, opts?: { score?: number; iou?: number; nms?: boolean }): Promise<Box[]>;
  // ----- v0.6 현대 트랙 묶음 B -----
  /** transformer: 글자 사전 (같은 사전으로 textToSequences(text, { vocab })) */
  getVocab?(): Promise<string[]> | string[];
  /** transformer(objective 'mask'): '_' 자리마다 후보 글자 */
  fillMask?(text: string, k?: number): Promise<{ position: number; candidates: { token: string; prob: number }[] }[]>;
  /** transformer: 지금 가중치를 모두 얼리기 (뒤에 붙는 분류 머리·LoRA 만 학습). 학습 전에 부르면 만들 몸통을 얼린다 */
  freeze?(): void;
  unfreeze?(): void;
  /** transformer: LoRA 어댑터 (Wq·Wv, 랭크 r). 나머지는 얼린다. 기본 학습률 0.02 */
  addLoRA?(rank?: number): void;
  /** transformer: 전체·학습하는·활성(MoE) 파라미터 */
  paramCounts?(): Promise<ParamCounts> | ParamCounts;
  /** transformer: 한 시작으로 count 문장 */
  generateMany?(prompt: string, count: number, opts?: { temperature?: number; seed?: number; maxLen?: number }): Promise<string[]>;
  /** transformer T24·T25: "요." 로 끝나는 비율 (기본 '저는' 으로 20문장, 온도 0.7) */
  styleRate?(opts?: { start?: string; count?: number; temperature?: number; seed?: number }): Promise<{ rate: number; samples: string[] }>;
  /** transformer T25: 두 답씩 n 쌍. mode 'auto' 는 "요." 로 끝나는 쪽을 고름, 'me' 는 chosen null */
  collectPreferences?(opts?: { n?: number; start?: string; mode?: 'me' | 'auto'; temperature?: number; seed?: number }): Promise<PreferencePairV06[]>;
  /** transformer T25: DPO (β 기본 0.1, steps 기본 50, 학습률 기본 3e-4) */
  dpo?(pairs: PreferencePairV06[], opts?: { beta?: number; steps?: number; learningRate?: number }): Promise<{ pairs: number; history: { step: number; loss: number; margin: number; accuracy: number }[]; ms: number }>;
  /** transformer T27: 정답 보상 강화학습 (REINFORCE, steps 기본 200, 묶음 16, 학습률 1e-4) */
  trainRL?(data: SequenceDataset, opts?: { steps?: number; batch?: number; temperature?: number; seed?: number; learningRate?: number; onStep?: (s: { step: number; steps: number; reward: number; ms: number }) => void }): Promise<{ history: { step: number; reward: number }[]; ms: number }>;
  /** cnn T29: 가중치를 bits 비트 정수로 (32 = 되돌리기) */
  quantize?(bits: number): Promise<{ params: number; bits: number; modelKB: number }>;
  sizeInfo?(): Promise<{ params: number; bits: number; modelKB: number }> | { params: number; bits: number; modelKB: number };
  /** contrastive T32: 표현은 얼리고 이름표 n 개로 선형 분류기 */
  linearProbe?(train: PixelDataset, test: PixelDataset, opts?: { n?: number; epochs?: number; seed?: number }): Promise<{ probeAccuracy: number; labels: number; count: number }>;
  /** diffusion T19: 조건 정확도와 다양성 */
  condAccuracy?(label: number, opts?: { n?: number; guidance?: number; steps?: number; seed?: number }): Promise<{ condAccuracy: number; diversity: number; images: number[][]; ms: number }>;
  /** v0.4 rnn·lstm('next'): 시작 글자에 이어 n 글자 만들기 */
  generate?(prompt: string, n: number, opts?: { temperature?: number; seed?: number; stopAtEnd?: boolean }): Promise<string>;
}

export interface ParamCounts {
  total: number;
  trainable: number;
  active: number;
  trainableRatio: number;
  activeRatio: number;
  loraRank: number;
}

export interface PreferencePairV06 {
  prompt: string;
  a: string;
  b: string;
  chosen: 'a' | 'b' | null;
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
  generatePixels(kind: 'shapes' | 'patches' | 'color_shapes', opts: { n?: number; size?: number; seed?: number; noise?: number }): Promise<PixelDataset>;
  generateDetection(opts: { n: number; size?: number; maxObjects?: number; seed?: number; noise?: number }): Promise<PixelDataset>;
  loadPixels(name: string): Promise<PixelDataset>;
  textToSequences(text: string | string[], opts?: { window?: number; name?: string }): Promise<SequenceDataset>;
  generateSequenceTask(kind: 'remember_first' | 'brackets', opts: { n: number; length: number; seed?: number; easy?: boolean; mixed?: boolean }): Promise<SequenceDataset>;
  concatSequences(ds: SequenceDataset[], name?: string): Promise<SequenceDataset>;
  /** v0.5: 분할(segmentation)·낱말(words)·바꾸기 쌍(seq2seq) 도 */
  splitAny<T extends PixelDataset | SequenceDataset | SegmentationDataset | WordCorpus | Seq2SeqDataset>(ds: T, ratio: number, seed?: number): Promise<{ train: T; test: T }>;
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
  pretrained(name: 'shape_classifier' | 'ko_gpt'): Promise<ModelHandle>;
  /** v0.5 데이터 */
  generateSegmentation(opts: { n: number; size?: number; maxObjects?: number; seed?: number }): Promise<SegmentationDataset>;
  textToWords(text: string | string[], opts?: { minCount?: number; name?: string }): Promise<WordCorpus>;
  generateDateTask(opts: { n: number; seed?: number; formats?: string[] }): Promise<Seq2SeqDataset>;
  // ----- v0.7 현대 트랙 묶음 C -----
  /** clip T15: 문장으로 그림 찾기 (가장 가까운 k 장), 임베딩 */
  retrieve?(text: string, data: Dataset, k?: number): Promise<{ index: number; score: number; label: number }[]>;
  textEmbeddings?(texts: string[]): Promise<number[][]>;
  imageEmbeddings?(data: Dataset): Promise<number[][]>;
  /** detr T33: 쿼리마다 예측 (물체 없음 포함, vis_queries) */
  queryPredictions?(rows: { x: ArrayLike<number> }[]): Promise<QueryPrediction[][]>;
  /** v0.9 forecast_rnn H32: 시험 시점마다 예측 (maeByHorizon 포함) */
  forecast?(data: Dataset): Promise<ForecastResult>;
  /** captioner T35: 그림마다 설명 문장 */
  caption?(images: { x: ArrayLike<number> }[]): Promise<string[]>;
  // ----- v0.9 4단원 책임 있는 AI (mlp·cnn 분류) -----
  /** H23 FGSM: 손실이 커지는 쪽으로 입력을 eps 씩 (그림은 0~1 로 자름). label 없으면 모델이 처음 고른 답 기준 */
  attack?(x: number[] | Float32Array | ImageInput, opts?: { eps?: number; label?: number }): Promise<AttackResult>;
  /** H23 eps 별 정확도 (n 기본 200 행) */
  attackCurve?(data: Dataset, opts?: { eps?: number[]; n?: number; seed?: number }): Promise<AttackCurvePoint[]>;
  /** H23 보호: 공격 예제 데이터 (include 면 원래 + 공격 = 적대적 학습용) */
  attackData?<T extends Dataset>(data: T, opts?: { eps?: number; include?: boolean; n?: number; seed?: number }): Promise<T>;
  /** H20 강조 지도: 그림은 h×w 0~1, 표는 특징별 */
  saliency?(x: number[] | Float32Array | ImageInput, opts?: { label?: number }): Promise<SaliencyResult>;
  // ----- v0.9 7단원 추천 (rec/rec.ts) -----
  ratingsFromJSON(...a: Parameters<typeof import('./rec/rec').ratingsFromJSON>): Promise<ReturnType<typeof import('./rec/rec').ratingsFromJSON>>;
  ratingsSplit(...a: Parameters<typeof import('./rec/rec').ratingsSplit>): Promise<ReturnType<typeof import('./rec/rec').ratingsSplit>>;
  ratingsNewItems(...a: Parameters<typeof import('./rec/rec').ratingsNewItems>): Promise<ReturnType<typeof import('./rec/rec').ratingsNewItems>>;
  recPopular(...a: Parameters<typeof import('./rec/rec').recPopular>): Promise<ReturnType<typeof import('./rec/rec').recPopular>>;
  recUserCF(...a: Parameters<typeof import('./rec/rec').recUserCF>): Promise<ReturnType<typeof import('./rec/rec').recUserCF>>;
  recNeighbors(...a: Parameters<typeof import('./rec/rec').recNeighbors>): Promise<ReturnType<typeof import('./rec/rec').recNeighbors>>;
  recContent(...a: Parameters<typeof import('./rec/rec').recContent>): Promise<ReturnType<typeof import('./rec/rec').recContent>>;
  recProfile(...a: Parameters<typeof import('./rec/rec').recProfile>): Promise<ReturnType<typeof import('./rec/rec').recProfile>>;
  recMF(...a: Parameters<typeof import('./rec/rec').recMF>): Promise<ReturnType<typeof import('./rec/rec').recMF>>;
  recRecommend(...a: Parameters<typeof import('./rec/rec').recRecommend>): Promise<ReturnType<typeof import('./rec/rec').recRecommend>>;
  recEval(...a: Parameters<typeof import('./rec/rec').recEval>): Promise<ReturnType<typeof import('./rec/rec').recEval>>;
  userSimilarity(...a: Parameters<typeof import('./rec/rec').userSimilarity>): Promise<ReturnType<typeof import('./rec/rec').userSimilarity>>;
  // ----- v0.9 8단원 라벨링·정제 (data/labeling.ts) -----
  labelsFromJSON(...a: Parameters<typeof import('./data/labeling').labelsFromJSON>): Promise<ReturnType<typeof import('./data/labeling').labelsFromJSON>>;
  labelAgreement(...a: Parameters<typeof import('./data/labeling').labelAgreement>): Promise<ReturnType<typeof import('./data/labeling').labelAgreement>>;
  labelVote(...a: Parameters<typeof import('./data/labeling').labelVote>): Promise<ReturnType<typeof import('./data/labeling').labelVote>>;
  useLabels(...a: Parameters<typeof import('./data/labeling').useLabels>): Promise<ReturnType<typeof import('./data/labeling').useLabels>>;
  labelNoise(...a: Parameters<typeof import('./data/labeling').labelNoise>): Promise<ReturnType<typeof import('./data/labeling').labelNoise>>;
  dirtyTableFromJSON(...a: Parameters<typeof import('./data/labeling').dirtyTableFromJSON>): Promise<ReturnType<typeof import('./data/labeling').dirtyTableFromJSON>>;
  dataIssues(...a: Parameters<typeof import('./data/labeling').dataIssues>): Promise<ReturnType<typeof import('./data/labeling').dataIssues>>;
  cleanDuplicates(...a: Parameters<typeof import('./data/labeling').cleanDuplicates>): Promise<ReturnType<typeof import('./data/labeling').cleanDuplicates>>;
  cleanMissing(...a: Parameters<typeof import('./data/labeling').cleanMissing>): Promise<ReturnType<typeof import('./data/labeling').cleanMissing>>;
  cleanUnits(...a: Parameters<typeof import('./data/labeling').cleanUnits>): Promise<ReturnType<typeof import('./data/labeling').cleanUnits>>;
  cleanLabels(...a: Parameters<typeof import('./data/labeling').cleanLabels>): Promise<ReturnType<typeof import('./data/labeling').cleanLabels>>;
  cleaningEval(...a: Parameters<typeof import('./data/labeling').cleaningEval>): Promise<ReturnType<typeof import('./data/labeling').cleaningEval>>;
  activeLearning(...a: Parameters<typeof import('./data/labeling').activeLearning>): Promise<ReturnType<typeof import('./data/labeling').activeLearning>>;
  // ----- v0.9 6단원 시계열 (ts/timeseries.ts 참고) -----
  timeseriesFromJSON(...a: Parameters<typeof import('./ts/timeseries').timeseriesFromJSON>): Promise<ReturnType<typeof import('./ts/timeseries').timeseriesFromJSON>>;
  tsSplit(...a: Parameters<typeof import('./ts/timeseries').tsSplit>): Promise<ReturnType<typeof import('./ts/timeseries').tsSplit>>;
  tsWindow(...a: Parameters<typeof import('./ts/timeseries').tsWindow>): Promise<ReturnType<typeof import('./ts/timeseries').tsWindow>>;
  tsBaseline(...a: Parameters<typeof import('./ts/timeseries').tsBaseline>): Promise<ReturnType<typeof import('./ts/timeseries').tsBaseline>>;
  tsAutoregress(...a: Parameters<typeof import('./ts/timeseries').tsAutoregress>): Promise<ReturnType<typeof import('./ts/timeseries').tsAutoregress>>;
  tsInterval(...a: Parameters<typeof import('./ts/timeseries').tsInterval>): Promise<ReturnType<typeof import('./ts/timeseries').tsInterval>>;
  anomalyZScore(...a: Parameters<typeof import('./ts/timeseries').anomalyZScore>): Promise<ReturnType<typeof import('./ts/timeseries').anomalyZScore>>;
  anomalyAutoencoder(...a: Parameters<typeof import('./ts/timeseries').anomalyAutoencoder>): Promise<ReturnType<typeof import('./ts/timeseries').anomalyAutoencoder>>;
  anomalyEval(...a: Parameters<typeof import('./ts/timeseries').anomalyEval>): Promise<ReturnType<typeof import('./ts/timeseries').anomalyEval>>;
  anomalyCombine(...a: Parameters<typeof import('./ts/timeseries').anomalyCombine>): Promise<ReturnType<typeof import('./ts/timeseries').anomalyCombine>>;
  // ----- v0.9 5단원 강화학습 (rl/rl.ts 참고) -----
  rlBandit(o: Parameters<typeof import('./rl/rl').rlBandit>[0]): Promise<ReturnType<typeof import('./rl/rl').rlBandit>>;
  rlGridTrain(o: Parameters<typeof import('./rl/rl').rlGridTrain>[0]): Promise<ReturnType<typeof import('./rl/rl').rlGridTrain>>;
  rlGridEval(o: Parameters<typeof import('./rl/rl').rlGridEval>[0]): Promise<ReturnType<typeof import('./rl/rl').rlGridEval>>;
  rlCartpoleTrain(o: Parameters<typeof import('./rl/rl').rlCartpoleTrain>[0]): Promise<ReturnType<typeof import('./rl/rl').rlCartpoleTrain>>;
  rlCartpoleEval(o: Parameters<typeof import('./rl/rl').rlCartpoleEval>[0]): Promise<ReturnType<typeof import('./rl/rl').rlCartpoleEval>>;
  rlTicTacToeTrain(o: Parameters<typeof import('./rl/rl').rlTicTacToeTrain>[0]): Promise<ReturnType<typeof import('./rl/rl').rlTicTacToeTrain>>;
  rlTicTacToeEval(o: Parameters<typeof import('./rl/rl').rlTicTacToeEval>[0]): Promise<ReturnType<typeof import('./rl/rl').rlTicTacToeEval>>;
  rlTicTacToeMove(o: Parameters<typeof import('./rl/rl').rlTicTacToeMove>[0]): Promise<ReturnType<typeof import('./rl/rl').rlTicTacToeMove>>;
  // ----- v0.9 4단원 책임 있는 AI -----
  /** H20 순열 특징 중요도 (표 데이터, 모든 모델) */
  permutationImportance(model: ModelHandle, data: TabularDataset, opts?: { repeats?: number; seed?: number }): Promise<ImportanceResult>;
  /** H24 차분 프라이버시 학습 (DP-SGD), 노이즈별 비교 */
  trainPrivate(train: TabularDataset | PixelDataset, test: TabularDataset | PixelDataset, opts?: PrivateOptions): Promise<PrivateResult>;
  privacySweep(train: TabularDataset | PixelDataset, test: TabularDataset | PixelDataset, noises?: number[], opts?: Omit<PrivateOptions, 'noise'>): Promise<Omit<PrivateResult, 'history'>[]>;
  /** H24 연합학습 (반별 모델 평균) */
  federatedTrain(train: TabularDataset | PixelDataset, test: TabularDataset | PixelDataset, opts?: FederatedOptions): Promise<FederatedResult>;
  splitClients(data: Dataset, opts?: number | { n?: number; mode?: 'iid' | 'byclass' | 'group'; seed?: number }): Promise<{ name: string; data: TabularDataset }[]>;
  /** H11 적은 집단을 복사해 훈련 데이터의 ratio(0~1 또는 %) 로 */
  rebalanceGroups(data: TabularDataset, opts: { ratio: number; group?: string; seed?: number }): Promise<TabularDataset>;
  /** H20 cls 클래스 그림에 점 찍기, 점 지우기 (cls 주면 그 클래스만) */
  watermark(data: PixelDataset, opts: { cls: number | string; ratio?: number; size?: number; seed?: number }): Promise<PixelDataset>;
  removeWatermark(data: PixelDataset, opts?: { cls?: number | string; size?: number }): Promise<PixelDataset>;
  /** H24 반별 동아리 데이터, H11 집단별 합격 데이터 */
  generateClassRecords(opts?: { classes?: number; perClass?: number; skew?: number; noise?: number; seed?: number }): Promise<TabularDataset>;
  generateGroupData(opts?: { n?: number; minority?: number; shift?: number; noise?: number; seed?: number; includeGroup?: boolean }): Promise<TabularDataset>;
  /** H11 집단별 비율 바꾸기 (집단 → 남길 비율 0~1) */
  resampleGroups(data: TabularDataset, ratios: Record<string, number>, seed?: number): Promise<TabularDataset>;
  /** v0.5 바꾸기 쌍 나누기 */
  splitPairs(d: Seq2SeqDataset, ratio?: number, seed?: number): Promise<{ train: Seq2SeqDataset; test: Seq2SeqDataset }>;
  /** v0.5 T2: 계산 장치 바꾸기 ('webgl' = GPU, 'cpu'). 돌려주는 값 = 실제로 쓰게 된 장치 */
  setBackend(name: 'webgl' | 'cpu'): Promise<string>;
  getBackend(): Promise<string>;
  /** v0.5 T6 R-CNN: 후보 영역 뽑기, 영역마다 분류 */
  proposeRegions(image: ImageInput | PixelImageInput, opts?: { max?: number; seed?: number }): Promise<{ boxes: Box[]; ms: number }>;
  /** background: 버릴 '배경' 클래스 번호 (기본 0, 없으면 null). nmsIou 를 주면 겹친 상자 정리까지 */
  classifyRegions(model: ModelHandle, image: ImageInput | PixelImageInput, boxes: Box[], opts?: { score?: number; nmsIou?: number; background?: number | null }): Promise<{ boxes: Box[]; ms: number; perRegionMs: number }>;
  /** v0.6 T27 덧셈 과제 (mode 'direct' | 'steps') · 같은 문제를 다른 방식으로 */
  generateArithTask(opts?: { n?: number; digits?: number; mode?: 'direct' | 'steps'; seed?: number; op?: 'add' }): Promise<SequenceDataset>;
  arithMode(data: SequenceDataset, mode: 'direct' | 'steps'): Promise<SequenceDataset>;
  /** v0.6 T14 문장 분류 과제 (animal: 주어가 강아지는·고양이는). 기본은 반반으로 맞춤. vocab = 사전학습 데이터의 사전 */
  labelSentences(text: string[], task: 'animal', opts?: { vocab?: string[]; balance?: boolean; seed?: number }): Promise<SequenceDataset>;
  /** v0.6 data_take: 앞에서 n 개 (stratified 기본 true = 클래스 비율 유지) */
  takeSome<T extends SequenceDataset | PixelDataset>(data: T, n: number, opts?: { stratified?: boolean }): Promise<T>;
  /** v0.6 미리 학습된 모델 파일 주소 (ko_gpt 기본 '/models/ko_gpt.json') */
  configurePretrained(opts: { koGptUrl?: string }): Promise<void>;
  // ----- v0.7 현대 트랙 묶음 C (데이터·계산) -----
  /** T15 숫자 그림마다 설명 문장 (forms: 0 '…을 쓴 그림', 1 '숫자 일', 2 '숫자 1') */
  captionPairs(images: PixelDataset, opts?: { kind?: 'digits'; seed?: number; forms?: number[] }): Promise<CaptionDataset>;
  /** T35 도형 장면 + 설명 ("동그라미 2개, 세모 1개") */
  generateShapeCaptions(opts?: { n?: number; size?: number; seed?: number; maxObjects?: number }): Promise<ShapeCaptionDataset>;
  /** T21 움직이는 네모 영상, 시공간 패치 수, 움직임 일관성 */
  generateVideoShapes(opts?: { n?: number; frames?: number; size?: number; seed?: number }): Promise<VideoDataset>;
  spacetimePatches(o: { width: number; height: number; frames: number; patch?: number; tpatch?: number }): Promise<{ patchCount: number; grid: [number, number, number]; patchValues: number }>;
  motionScore(videos: ArrayLike<number>[], o: { width: number; height: number; frames: number }): Promise<number>;
  /** T36 소리: 멜 스펙트로그램, 소리 → 그림 데이터, 합성 말소리 (마이크 대신) */
  melSpectrogram(clip: AudioClip, opts?: { melBins?: number; frameMs?: number; hopMs?: number }): Promise<{ mel: number[][]; frames: number; melBins: number; hopMs: number; frameMs: number }>;
  audioToPixels(clips: AudioClip[], opts: { classNames: string[]; melBins?: number; frames?: number; name?: string }): Promise<PixelDataset>;
  synthSpeech(opts?: { words?: string[]; n?: number; sampleRate?: number; seconds?: number; seed?: number; noise?: number }): Promise<AudioClip[]>;
  /** T28 RAG: 문서 색인, 찾기, 평가, 답 만들기 */
  ragIndex(docs: RagDoc[], opts?: { embedding?: 'tfidf_char2' }): Promise<RagIndex>;
  glossaryDocs(g: { terms: { id: string; ko: string; en: string; definition: string }[] }): Promise<RagDoc[]>;
  ragSearch(index: RagIndex, question: string, k?: number): Promise<RagHit[]>;
  ragEval(index: RagIndex, questions: { q: string; answer: string }[], ks?: number[]): Promise<ReturnType<typeof import('./data/rag').ragEval>>;
  ragAnswer(index: RagIndex, question: string, k?: number): Promise<ReturnType<typeof import('./data/rag').ragAnswer>>;
  /** v0.5 T22 BPE 토큰화: 글자에서 시작해 merges 번 합치기 */
  bpe(text: string | string[], opts?: { merges?: number; name?: string }): Promise<BPEResult>;
  /** v0.5 T23 GPT 크기 조절: 크기마다 transformer 를 epochs 만큼 학습해 매개변수 수와 마지막 손실 */
  trainSizes(
    data: SequenceDataset,
    sizes: { depth?: number; dim?: number; heads?: number; context?: number }[],
    opts?: { epochs?: number; validation?: SequenceDataset; seed?: number; onProgress?: (r: SizeResult) => void },
  ): Promise<SizeResult[]>;
}

/** v0.5: 0~1 픽셀 배열 그림 한 장 (width 가 없으면 정사각 흑백) */
export interface PixelImageInput {
  x: Float32Array | number[];
  width?: number;
  height?: number;
  channels?: 1 | 3;
}
