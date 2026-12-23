# @ml-edu/engine — 브라우저 ML 학습 엔진 v0.4

고등학생용 블록 코딩 ML 도구의 엔진. 서버·로그인 없이 브라우저 안에서 학습·예측한다.
프론트엔드 계약 `src/engine/types.ts` (화면 쪽 계약) **v0.3의 `MLEngine`을 그대로 구현**하고, 선택 필드 몇 개를 더했다 (아래 "계약 확장").

| 기획서 모듈 | 파일 | 활동 |
|---|---|---|
| N1 공통 인터페이스 + Worker | `src/engine.ts`, `src/worker/*` | 전체 |
| N2 KNN | `src/models/knn.ts` | H2 |
| N4 선형회귀 + 경사하강법 | `src/models/linear.ts` | H4 |
| N7 소형 MLP (+L2) | `src/models/mlp.ts`, `src/models/network.ts` | H6, H7 |
| N8 평가 | `src/eval/metrics.ts`, `src/data/preprocess.ts` | H1, H7 (H11 집단별 준비됨) |
| N9 이미지 전이학습 | `src/models/transfer.ts`, `src/models/features.ts` | H9 |
| N11 CSV 로더와 전처리 | `src/data/csv.ts`, `src/data/preprocess.ts` | H1, H13 |
| N3 결정트리 | `src/models/tree.ts` | H3, H13 |
| N6 퍼셉트론 | `src/models/perceptron.ts` | H5 |
| N5 k-평균 | `src/models/kmeans.ts` | H10 |
| N13 로지스틱 회귀 | `src/models/logistic.ts` | H15 |
| F11 도전 카드 채점기 | `src/eval/challenge.ts` | 모든 도전 카드 |
| N16 층 블록 CNN (+잔차 블록) | `src/models/cnn.ts` | T1 LeNet, T3 |
| N7 확장: 지름길 신경망 | `src/models/network.ts` (`shortcut`) | T3 ResNet |
| N17 탐지: 상자·창 훑기·격자 탐지기·YOLOX | `src/detect/*`, `src/models/cnn.ts` (`YoloModel`), `src/models/pretrained.ts` | T5, T7 |
| N18 순환 모델 | `src/models/recurrent.ts`, `src/data/sequence.ts` | T9 RNN, T10 LSTM |
| 그림 데이터 | `src/data/pixels.ts` | T1, T3, T5, T7 |

## 끼우기

```ts
// 메인 스레드에서 바로 (가장 간단, 전이학습은 이쪽 권장: tfjs WebGL 이 메인에서 가장 안정적)
import { createEngine } from '@ml-edu/engine';
registerEngine(createEngine({ samplesBaseUrl: '/content/high/datasets' }));

// Web Worker 에서 (표 데이터 학습 중에도 화면이 전혀 안 멈춤)
import { createWorkerEngine } from '@ml-edu/engine/worker';
const worker = new Worker(new URL('@ml-edu/engine/src/worker/engine.worker.ts', import.meta.url), { type: 'module' });
registerEngine(createWorkerEngine(worker));
```

- Vite 로 번들하는 것을 전제로 한다 (`moduleResolution: bundler`, 소스 import 확장자 없음). `src/`를 직접 import 해도 된다.
- H9 를 쓰려면 앱에 `@tensorflow/tfjs@4`, `@tensorflow-models/mobilenet@2` 를 설치한다 (선택 peer 의존성, 처음 전이학습할 때만 동적으로 불러옴).
- 메인 스레드 실행에서도 `fit()` 은 약 30ms 마다 화면에 양보한다.

### createEngine 옵션

| 옵션 | 뜻 |
|---|---|
| `sampleLoader(id)` | 예제 데이터 JSON 을 돌려주는 함수. 없으면 `fetch(samplesBaseUrl + '/' + id + '.json')` |
| `samplesBaseUrl` | 기본 `/content/high/datasets` |
| `mobilenet: { modelUrl, version, alpha }` | MobileNet 위치. **교실 오프라인을 위해 모델 파일을 앱에 같이 올리고 modelUrl 을 주는 것을 권장**. 없으면 tfhub.dev 의 v2 α=0.5 를 받는다 |

`loadSample('study')` 는 `study_score.json`, `'fruit'` 는 `fruit.json` 을 읽는다. 그 밖의 이름(`spiral_300` 등)은 파일 이름 그대로 읽는다.
콘텐츠 JSON 의 `y` 가 클래스 이름(fruit)이든 번호+`classNames`(spiral 등)든 `y` = 클래스 번호로 바꿔 준다.

## 모델별 동작 (콘텐츠 기준값과 맞춘 정의)

### linear — 직선 예측 모델 (H4)
- 손실 = MSE = (1/n)Σ(ŷ−y)², **1/2 없음**. 초기값 w=b=0. **특징 정규화 안 함**.
- `step()` 한 번 = 전체 배치 경사하강 1회. 기본 학습률 0.01 (블록에서 지정 권장).
- study_score 에서 학습률 0.1 → 50걸음 뒤 손실 35.77, 0.2 → 발산 (안정 한계 ≈ 0.163). Q1 기준값 18개 모두 일치.
- 발산(손실 > 1e6 또는 숫자 아님)하면 `StepInfo.diverged = true`, 값은 마지막 유한한 곳에 멈추고 `fit` 은 그 자리에서 끝난다.
- `inspect()` → `params {w,b}`, `path [{w,b,loss}]` (첫 점 = 시작점 (0,0)), `leastSquares {w,b,loss}` (정답 위치 표시용).
- `inspect({ lossSurface })` → `lossSurface[ib][iw]`: **행 = b (bMin→bMax), 열 = w (wMin→wMax), 양 끝 포함** (resolution 개 점). path 와 같은 (w,b) 좌표.
- 특징이 여러 개여도 학습되지만 `params`/`path`/`lossSurface` 는 특징 1개일 때만 나온다.

### knn — 이웃 찾기 모델 (H2)
- 기본 K=3, 유클리드 거리 (`distance: 'manhattan'` 가능). **내부 정규화 없음** → "특징 크기 맞추기" 블록(`engine.normalize`) 효과가 그대로 보인다 (과일 2특징 K=5: 약 81% → 93%, 기준값과 ±0.05 안 일치).
- 동점 투표는 더 가까운 이웃의 클래스. `probs` = 득표 비율.
- `fit()` 의 `StepInfo.accuracy` 는 훈련 정확도 (K=1 이면 100% — "외우기" 관찰용).
- `inspect({ grid, neighborsFor })` → 결정 경계 격자, 그 점의 이웃 K개 (가까운 순).
- 회귀 데이터면 이웃 평균으로 예측.

### mlp — 신경망 (H6, H7)
- `layers: [{units, activation}]` = 은닉층만. 출력층은 엔진이 정한다 (분류: 클래스 수 + 소프트맥스 + 교차 엔트로피, 회귀: 1개 + MSE).
- 기본: **Adam, 학습률 0.03, 배치 32, `step()` 한 번 = 1에폭**, 시드 42 (같은 블록이면 같은 결과).
- 활성화: relu, tanh, sigmoid, linear. 층 최대 8개, 층당 뉴런 1~128.
- `l2` = L2 정규화 세기. **`StepInfo.loss` 는 L2 항을 뺀 데이터 손실**이라 훈련/검증 곡선을 같은 눈금으로 비교할 수 있다.
- 나선 300점, 16-16 ReLU, 200에폭 → 정확도 90% 넘음, 약 0.6초 (Node 기준).
- `configure()` 로 `layers` 나 `seed` 를 바꾸면 처음부터, 학습률·L2·배치만 바꾸면 이어서 학습.
- `inspect()` → `architecture` (입력·출력 포함, 학습 전엔 입력·출력 0), `weights[층][출력][입력]`, `biases[층][출력]`, `activationsFor` → `activations[층][뉴런]` (0번 = 입력, 마지막 = 출력 확률), `grid`.

### transfer — 이미지 전이학습 (H9)
- 사진 = `ImageInput` (RGBA 픽셀, 크기 자유. MobileNet 이 224로 맞춤). DOM 없이 동작.
- 특징 추출기 `featureExtractor`: `'mobilenet'`(기본), `'pixels'`(8×8 흑백 64개, 사전학습 없음 — "사전학습 특징이 왜 필요한가" 비교용, tfjs 불필요). `registerFeatureExtractor(name, factory)` 로 추가 가능.
- 분류 머리: 기본 소프트맥스 한 층 (`headLayers` 로 은닉층 추가), Adam, 학습률 0.001, 배치 16.
- 사진마다 특징 벡터는 **한 번만 계산해 기억**하므로 반복 학습은 머리만 돈다. 사진을 추가하면 새 사진만 추출.
- 미리 불러오기: `preloadFeatureExtractor('mobilenet')` (활동 화면 진입 시 호출하면 첫 학습 대기가 없어짐).

### tree — 결정트리 (H3)
- CART 분류, 지니 불순도. 임계값 후보 = 정렬된 서로 다른 값의 중간점. **`x[feature] <= threshold` 이면 왼쪽**. 동점이면 앞 특징·작은 임계값.
- 기본 `maxDepth` 3 (0~12), `minSamples` 2. 최대 깊이·순수 노드·샘플 부족·**지니가 줄지 않으면** 나누지 않는다 (그래서 XOR 진리표는 x1, x2 만으로는 뿌리에서 멈춘다. 곱 특징을 더하면 나뉜다).
- `inspect()` → `tree` (중첩 TreeNode: feature, featureName, threshold, gini, samples, counts, prediction, depth, left, right), `featureImportance` (지니 감소량, 합계 1), `grid`.
- 과일 무게·당도: 깊이 1 테스트 약 62%, 깊이 2 약 91%, 깊이 10 훈련 100%·테스트 약 88% (콘텐츠 기준값 ±0.05 일치). 전체 데이터 깊이 2 뿌리 = 무게 <= 165.5.

### perceptron — 퍼셉트론 (H5)
- 출력 = `z = w·x + b >= 0` 이면 1. 학습 규칙 w += lr·(y−출력)·x, b += lr·(y−출력), 데이터 순서대로 한 바퀴 = `step()` 한 번. 기본 lr 0.1, 초기 0.
- `weights`·`bias` 를 주면 그 값으로 시작하고, `configure({weights, bias})` 는 지금 값을 덮어쓴다. **학습 없이도** 가중치만 있으면 `evaluate`·`predict`·`inspect` 가 된다.
- `StepInfo.converged` = 그 바퀴에 틀린 것이 없음 (`fit` 은 거기서 멈춘다). `loss` = 오답 비율.
- `inspect()` → `linearModel {weights, bias}`, `truthTable [{x, y, z, out}]` (마지막으로 학습·평가한 데이터 기준), `grid`.
- AND·OR 4바퀴, NAND 6바퀴, XOR 은 50% 에 머묾 (기준값과 가중치까지 정확히 일치).
- 데이터: `generate('gate_and' | 'gate_or' | 'gate_nand' | 'gate_xor', …)` (4점, n·noise 무시).

### kmeans — k-평균 (H10)
- 정답 없이 x 만 쓴다. 기본 `clusters` 3, `init` 'random'(시드 고정 무작위 점) | 'kmeans++'.
- `step()` 한 번 = 할당 + 중심 이동. `halfStep: true` 면 반 걸음씩 번갈아 (`StepInfo.phase`). 첫 step 에서 중심을 고른다.
- `StepInfo.loss` = 관성 = 군집 내 제곱합 (합계). 할당·중심이 그대로면 `converged` (`fit` 은 거기서 멈춘다). 빈 군집 중심은 제자리.
- `inspect()` → `centroids`, `assignments`, `centroidPath[반복][군집][좌표]` (0번 = 첫 중심), `grid`.
- `evaluate(정답 있는 데이터)` → `accuracy` = 순도, `confusion[클래스][군집]`, `clusterSizes`, `inertia`.

### logistic — 확률 예측 모델 (H15)
- 이진 분류. p = σ(w·x + b), p >= `threshold`(기본 0.5) 이면 1. 초기 0, 전체 배치 경사하강, 기본 lr 0.1, 정규화 없음.
- 손실 기본 = 평균 이진 교차엔트로피(자연로그). `loss: 'mse'` 로 바꿔 비교 가능 (바꾸면 처음부터).
- `inspect()` → `linearModel`, `params`·`path`·`lossSurface` (특징 1개, linear 과 같은 `[ib][iw]` 규칙), `sigmoidCurve [{x, p}]` (데이터 범위 ±10%, 101점), `grid`.
- study_pass: 학습률 0.1·1000걸음 손실 0.3622, 1.0·50걸음 0.3778, 최적 w 2.156, b −4.265 (기준값 12가지 일치).
- 두 클래스 평가에는 `precision`, `recall` (클래스 1 기준)이 붙는다.

## 데이터 함수

| 함수 | 동작 |
|---|---|
| `parseCSV(text, {name, label, groupBy})` | 쉼표/세미콜론/탭 자동, 따옴표·BOM·결측치(빈칸, NA, ? 등) 처리, 열 타입 추론. 정답 열이 숫자이고 값 종류가 10개 넘으면 회귀, 아니면 분류. 글자 특징은 원-핫 (`색=빨강`). 결측 있는 행은 삭제. `raw` 에 원본 보관 |
| `selectFeatures(ds, features, label?)` | `raw` 가 있으면 원본에서 다시 만들어 정답 열도 바꿀 수 있음 |
| `split(ds, ratio, seed=42)` | ratio 는 0.8 또는 80 모두 가능. 분류는 층화 분할 |
| `normalize(ds, stats?)` | 표준화 (평균 0, 표준편차 1). 테스트 데이터는 훈련의 `stats` 로 |
| `take(ds, n)` / `subsample(ds, ratio)` | 일부만 남기기. 클래스 비율 유지 |
| `generate(kind, {n, noise, seed})` | spiral, circles, xor, blobs, moons, gate_and/or/nand/xor |
| `minmax(ds, stats?)` | 0~1 최소-최대 정규화. 테스트 데이터는 훈련의 `stats` 로 (0~1 밖으로 나갈 수 있음) |
| `addProductFeature(ds, a, b)` | 두 특징의 곱을 새 특징 `a×b` 로 더함. 엔진 밖 `makeFeature` 는 square·sum·difference·ratio 도 |
| `featureStats(ds)` | 특징별 mean, std(1/n), min, max |

엔진 밖에서 직접 쓸 수 있는 추가 함수: `resampleGroups`(H11 집단 비율 조정), `computeStats`, `linearData`, `datasetFromJSON`, `accuracy`, `confusionMatrix`, `mse`, `r2`.

## 평가 (`model.evaluate(data)`)
분류: `accuracy`, `confusion[실제][예측]`, `classNames`, `mistakes` (최대 50개, `index` = 데이터 행 번호), 행에 `group` 이 있으면 `groups` (H11).
회귀: `mse`, `r2`.

## 도전 카드 채점기 (F11)
순수 함수 두 개. 화면은 실행 기록을 모아 넘기기만 하면 된다.
```ts
import { collectMetrics, gradeChallenge } from '@ml-edu/engine';
const metrics = collectMetrics({ history /* onStep 으로 받은 StepInfo 전부 */, train, val, test /* evaluate 결과 */, blocks: 6 });
const r = gradeChallenge({ id: 'H4-c1', goals: [{ metric: 'stepsToLoss', threshold: 40, op: '<=', value: 30 }] }, metrics);
// r.passed, r.results[i].message = '✔ 손실을 40 아래로 30걸음 안에 (지금 12)'
```
metric: `testAccuracy`, `trainAccuracy`, `valAccuracy`, `testMse`, `loss`, `valLoss`, `minValLoss`, `valLossRise`(마지막 검증 손실 − 최소), `steps`, `stepsToLoss`(threshold 필요), `blocks`, `diverged`(0/1), `inertia`(`modelType: 'kmeans'` 일 때 마지막 손실, 또는 kmeans `evaluate` 결과를 `train` 으로).
카드의 `constraints.requireBlocks`/`forbidBlocks` 는 `collectMetrics({ blockTypes })` 로 실행한 블록 종류를 넘기면 함께 확인해 `result.blocks` 에 담는다 (안 넘기면 빈 배열).
콘텐츠 도전 카드 20장 사본은 `test/fixtures/activities/` 에 있고, H4-c1·H7-c1·H10-c1·H15-c1 은 실제 학습으로 통과/실패를 확인한다.
잴 수 없는 지표(예: 테스트 평가 블록이 없음)는 `actual: null`, 실패, 그리고 무엇을 넣으면 되는지 한국어 힌트가 붙는다.

## v0.4 모델 역사 트랙 (T1 LeNet, T3 ResNet, T5 창 훑기, T7 YOLO, T9 RNN, T10 LSTM)

계약 `history-track-v0.4.ts` 를 구현한다. v0.3 에 더하기만 했다.

### 데이터
| 함수 | 뜻 |
|---|---|
| `generatePixels('shapes', {n, size=16})` | 동그라미·네모·세모 분류 그림 (흑백, 0~1) |
| `generatePixels('patches', {n, size=20})` | 배경·동그라미·네모·세모 조각 (T5 창 분류기 학습용) |
| `generateDetection({n, size=64, maxObjects=3})` | 도형 장면 + 정답 상자 (T5, T7) |
| `loadPixels(name)` | 콘텐츠 그림 JSON (예: `digits_pixels`) → `PixelDataset`. 0~1 또는 0~255 |
| `shiftPixels(d, px)` | 그림(과 상자)을 상하좌우 최대 px 무작위 밀기 (T1 위치 실험) |
| `splitAny(d, ratio)` | 그림·순서 데이터 나누기 (클래스 비율 유지) |
| `textToSequences(text, {window=40})` | 문장 → 글자 순서 (`'\n'` = 문장 끝) |
| `generateSequenceTask('remember_first', {n, length, easy?, mixed?})` | 첫 글자(가·나·다·라) 기억. 뒤 글자는 8종 전체(콘텐츠 시뮬과 같은 정의). 우연 25%. `mixed` 면 길이를 2~length 로 섞어 `distances`·`byDistance` 가 여러 개 |
| `generateSequenceTask('brackets', {n, length})` | 괄호 짝 맞나 (맞음·틀림 반반) |

### 모델
- `cnn`: `blocks` (conv, pool, flatten, dense, dropout, residual)를 TF.js 로 컴파일. 출력층(softmax)은 엔진이 붙인다. `inspect` → `layers`(영문 `name` + 한국어 `label`), `totalParams`, `filters`(첫 합성곱), `featureMaps`(`featureMapsFor`), `gradNorms`/`gradHistory`/`firstGradNorms`. `evaluate` → `mistakeIndices`. `predictMany`(창 훑기용 묶음 예측).
  - TF.js 변수 이름에 한글을 쓸 수 없어서 층 `name` 은 `conv1`, `pool1`, `res1_a`, `res1_proj`(지름길 맞춤 1×1), `res1_add`, `out` 처럼 영문이다. 화면에는 `label` 을 쓴다.
- `mlp` + `shortcut: true` (T3): 크기가 같은 은닉층 사이에 a ← a + f(Wa+b). 은닉층은 최대 24개. `inspect` → `gradNorms`(에폭 평균), `gradHistory`, `firstGradNorms`(첫 배치, 갱신 전). 콘텐츠 T3 시뮬(나선, 깊이 20)과 같은 경향을 확인했다.
- `yolo` (T7): 기본 층 합성곱 8-16-32-32(+풀링), 학습률 0.005. 도형 장면 400장(80% 훈련) 30에폭에 정밀도 약 0.87·재현율 약 0.84, 소프트웨어 WebGL(헤드리스 크롬)에서 에폭당 약 8초. S×S 격자(기본 4), 칸마다 [신뢰도, x, y, √w, √h, 클래스]. `detect(img, {score, iou, nms})`, `inspect({gridFor})` → `cells`, `evaluate` → `precision`·`recall`·`meanIoU`.
- `rnn`, `lstm` (T9, T10): 순수 JS, 원-핫 입력, 시간 역전파 전체, Adam(0.01), 배치 16, 기울기 노름 5로 자르기, LSTM 망각 편향 1. `generate(prompt, n, {temperature})` 는 이어 쓴 부분만 돌려준다. `inspect({statesFor})` → `states`, `memory`, `gates`(lstm), `nextProbs`, `gradThroughTime`(‖∂L/∂z_t‖, 시간을 거슬러 기울기가 얼마나 남는지). 분류 `evaluate` → `byDistance`.
- `pretrained('shape_classifier')` (T5): 20×20 조각 분류기. 가중치 파일 없이 처음 부를 때 합성 조각으로 학습(고정 seed)하고 기억한다.

### 탐지
- `iou`, `nms({iou, score, perClass})`, `matchDetections` (정밀도·재현율·평균 IoU, IoU 0.5 기준).
- `scanWindows(model, image, {window, stride, targetClass, score})` → `boxes`(정리 전), `heat[행][열]`, `checked`(창 수), `ms`. 64×64 에서 창 20·간격 4 → 144개.
- `detect(image, {score=0.3, iou=0.45, maxBoxes})`: 사전학습 **YOLOX-nano** (Megvii, Apache-2.0, COCO 80종, 한국어 이름). onnxruntime-web(wasm) 으로 돌린다. 모델은 `public/models/yolox_nano.onnx` (3.7MB) 이고 `createEngine({ yolox: { modelUrl } })` 로 위치를 준다 (기본 `/models/yolox_nano.onnx`). wasm 파일(약 15MB, gzip 3.9MB)은 Vite 가 `onnxruntime-web/wasm` 을 번들하면서 자동으로 함께 내보낸다. 다른 곳에 둘 때만 `wasmPaths` 를 준다. 입력은 416×416 letterbox(회색 114), BGR 0~255.

## v0.5 모델 역사 트랙 나머지 + 현대 트랙 묶음 A

| 활동 | 모델 type / 함수 | 핵심 설정 (기본값) | 화면에 줄 것 |
|---|---|---|---|
| T2 AlexNet | `cnn` + `generatePixels('color_shapes')`, `setBackend('webgl'\|'cpu')` | 32×32 컬러 도형 5종 | `StepInfo.ms`, `backend` |
| T4 ViT | `vit` | patch 7, depth 2, heads 2, dim 32 | `inspect({featureMapsFor})` → `patchGrid`, `attention[층][헤드][1+패치][1+패치]` (키 0 = CLS) |
| T6 R-CNN | `proposeRegions(img,{max})`, `classifyRegions(model,img,boxes,{score,nmsIou})` | 연결 덩어리 + 흔든 상자 + 무작위 상자 | `perRegionMs` |
| T8 U-Net | `unet` + `generateSegmentation` | levels 2, filters 8, skip true, lr 0.01 | `segment(img)`, `evaluate` → `pixelAccuracy`, `classIoU`, `meanIoU`; `inspect().layers[].label` |
| T11 Word2Vec | `word2vec` + `textToWords(text,{minCount})` | dim 16, window 2, negatives 5, lr 0.025 | `similar(w,k)`, `analogy(a,b,c,k)`, `inspect().projection` (2차원) |
| T12 어텐션 | `seq2seq` + `generateDateTask`, `splitPairs` | hidden 32, attention true, lr 0.01 | `translate(s)` → `output`, `attention[출력][입력]`; `evaluate` → `accuracy`(통째), `charAccuracy` |
| T13 트랜스포머(GPT) | `transformer` + `textToSequences` 또는 `bpe(...).data` | depth 2, heads 2, dim 32, context 32, positional true, lr 0.003 | `generate`, `inspect({statesFor})` → `tokens`, `attention`, `nextProbs` |
| T17 GAN · T16 VAE · T32 대조 | `gan`, `vae`, `contrastive` | gan: dim = 잡음 차원(16), hidden = G·D 크기; 1에폭 = n/64 번 | `sample(n)`, `evaluate` → `sampleError`, `modesCovered`(ring8); vae `latent`, `latentGrid`; contrastive `embeddings` |
| T18 디퓨전 | `diffusion` | timesteps 100 (β 0.1/T~20/T 선형), DDIM | `sample(n,{label,guidance,steps})` → `images`, `trajectory`; `inspect().schedule` |
| T22 BPE · T23 크기 | `bpe(text,{merges})`, `trainSizes(data,sizes,{epochs,validation})` | | `vocabSize`, `avgTokens`, `merges[]`; 크기마다 `params`, `loss`, `valLoss`, `ms` |

측정 (tfjs-node, 고정 시드): 날짜 바꾸기 10에폭 어텐션 켬 통째 0.965 / 끔 0.043, GPT(ko_sentences) 8에폭 손실 0.30 (파라미터 31,765),
크기 8/16/32/64 → 손실 2.35/1.05/0.44/0.28, GAN ring8(잡음 2, 64, 188에폭) 5회 모두 8덩어리, 디퓨전 spiral 50단계 sampleError 0.072,
U-Net 400장 20에폭 mIoU 건너 잇기 0.78 / 없음 0.59, ViT 숫자 2000장 5에폭 0.97, 컬러 도형 2000장 ReLU 4층+드롭아웃 5에폭 0.90 (시그모이드 0.20).

## v0.9 7단원 추천, 8단원 라벨링 (H34~H41)

| 블록 | 함수 |
|---|---|
| data_ratings · ratings_split | `ratingsFromJSON(json)`, `engine.ratingsSplit(d, 80)` (rating 에 test 표시가 있으면 그대로) |
| rec_popular · rec_user_cf · rec_content · rec_mf | `engine.recPopular(train)`, `recUserCF(train, { k })`, `recContent(train)`, `recMF(train, { dim, epochs, lr, reg, seed })` → RecModel { pred[u][i], itemMap, genrePurity, history } |
| rec_rerank · eval_rec | `engine.recEval(model, train, test, { lambda })` → { rmse, hitAt5, genreDiversity, coverage } |
| vis_recommend · vis_neighbors · vis_profile | `recRecommend(model, train, { user, n, lambda })`, `recNeighbors(train, { user, k })`, `recProfile(train, { user })` |
| data_new_items | `engine.ratingsNewItems(train, test, { n })` |
| data_labels · eval_agreement · label_vote · label_use | `labelsFromJSON(json)`, `labelAgreement(L, a, b)` (kappa), `labelVote(L)`, `useLabels(fruit, L, who)` |
| data_label_noise | `labelNoise(train, { rate })` |
| vis_issues · clean_* | `dirtyTableFromJSON(json)`, `dataIssues`, `cleanDuplicates`, `cleanMissing(d, 'zero'|'mean'|'drop')`, `cleanUnits(d, { feature, below, times })`, `cleanLabels`, 채점 `cleaningEval(cleaned, fruit)` |
| al_pool · al_loop | `activeLearning(d, { strategy, start, step, budget, test, k, seed })` → { accuracy, curve, queries } |

## v0.9 6단원 시계열 예측과 이상 탐지 (H30~H33)

| 블록 | 함수 | 돌려주는 값 |
|---|---|---|
| data_timeseries | `timeseriesFromJSON(json)` (canteen, sensor) | { kind: 'timeseries', rows: [{ t, y, dow?, vacation?, anomaly? }] } |
| ts_split | `engine.tsSplit(s, 80)` | { train, test, cut } (시험 쪽은 훈련 값을 history 로 이어 봄) |
| ts_window | `engine.tsWindow(s, { size, horizon })` | 표 데이터 (열 '1칸 전' …) |
| ts_baseline | `engine.tsBaseline(test, { kind: 'mean'|'last'|'ma'|'seasonal', k })` | ForecastResult { t, predicted, actual, mae, rmse } |
| model_ar | `engine.tsAutoregress(train, test, { lags, calendar })` | + weights[{ name, value }], trainResiduals |
| ts_interval | `engine.tsInterval(result, { level: 80 })` | + interval { width, lower, upper, coverage } |
| model_forecast_rnn | `createModel('forecast_rnn', { cell, hidden, lags, horizon })` → `step(train)` 반복 → `forecast(test)` / `evaluate(test)` | mae(거리 평균), maeByHorizon, predicted(1일 뒤) |
| anomaly_zscore | `engine.anomalyZScore(s, { window, th, mode: 'rolling'|'sameHour'|'stuck' })` | scores, flags, precision, recall, segments |
| anomaly_autoencoder | `engine.anomalyAutoencoder(s, { window: 24, top: 5, epochs: 20 })` | 같음 + loss |
| 합치기 | `engine.anomalyCombine(s, [a, b])` | 하나라도 이상이면 이상 |

## v0.9 5단원 강화학습 (H25~H29)

모두 순수 JS 함수이고, 결과(Q 표, 정책 가중치, 가치 표)는 평범한 객체라 다음 함수에 그대로 넘긴다. 재생은 frames 배열.

| 블록 | 함수 | 돌려주는 값 |
|---|---|---|
| env_bandit + agent_epsilon + run_steps | `engine.rlBandit({ arms: 5, eps, init, steps, seed })` | totalReward, bestArmRate, regret, values, counts, frames[{ step, action, reward, explore, total }], valueHistory |
| env_grid + agent_q + train_episodes | `engine.rlGridTrain({ map: 'maze7'|'coin5', step, goal, coin, alpha, gamma, eps, episodes, Q? })` | Q[행][열][위·아래·왼쪽·오른쪽], history[{ episode, reached, steps, coins, return }] |
| eval_policy · vis_episode (격자) | `engine.rlGridEval({ map, step, goal, coin, Q })` | successRate(=goalRate), avgSteps, coinsPerRun, return, path, frames[{ state, action, reward }] |
| env_cartpole + agent_policy + train_policy_gradient | `engine.rlCartpoleTrain({ units, episodes, learningRate, baseline, weights? })` | weights, history[{ episode, return }], recentReturn |
| eval_policy · vis_episode (막대) | `engine.rlCartpoleEval({ weights, episodes: 10 })` | avgReturn, returns, frames[{ state: [위치, 속도, 각도, 각속도], action, reward, probs }] |
| env_tictactoe + agent_value + train_selfplay | `engine.rlTicTacToeTrain({ games, alpha, eps, V? })` | V(가치 표), states, history |
| eval_vs | `engine.rlTicTacToeEval({ V, side: 'first'|'second', opp: 'random', games })` | winRate, lossRate, drawRate, frames(첫 판) |
| play_human | `engine.rlTicTacToeMove({ V, board, player })` | move, scores(칸별), winner |

## v0.9 4단원 책임 있는 AI (H11, H20, H23, H24)

모두 브라우저에서 바로 학습하는 원리판이고 데이터는 직접 합성한다.

| 블록 | 함수 | 돌려주는 값 |
|---|---|---|
| H23 공격 한 장 | `model.attack(x, { eps, label })` (mlp·cnn) | original, adversarial, noise(±eps), before/after 예측·확률, fooled, width/height |
| H23 eps 별 정확도 | `model.attackCurve(test, { eps: [...], n })` | [{ eps, accuracy, attackSuccess }] |
| H23 보호(적대적 학습) | `model.attackData(train, { eps, include: true })` 를 에폭마다 새로 만들어 `step` | 원래 + 공격 예제 데이터 |
| H20 강조 지도 | `model.saliency(x)` | map(그림 h×w 또는 특징별, 0~1), signed, prediction |
| H20 특징 중요도 | `engine.permutationImportance(model, test, { repeats })` (모든 표 모델) | { metric, baseline, features: [{ name, importance, std }] } |
| H11 집단 데이터 | `engine.generateGroupData({ n, minority, shift, includeGroup })`, `engine.resampleGroups(d, { A: 0.25 })` | 행마다 group A/B |
| H11 집단별 지표 | `model.evaluate(test).groups` | [{ name, count, share, accuracy, recall, positiveRate }] |
| H24 차분 프라이버시 | `engine.trainPrivate(train, test, { noise, clip, epochs })`, `engine.privacySweep(train, test, [0, 1, 4])` | accuracy, trainAccuracy, gap, lossGap, epsilon(대략, 노이즈 0 이면 null), history |
| H23 적대적 학습 블록 | `createModel('cnn'|'mlp', { ..., adversarial: 0.1 })` | 에폭마다 공격 예제를 새로 만들어 함께 학습 |
| H20 워터마크 | `engine.watermark(d, { cls: '7', ratio })`, `engine.removeWatermark(test, { cls: '7' })` → evaluate = cleanAccuracy | 행마다 marked |
| H11 비율 맞추기 | `engine.rebalanceGroups(train, { ratio: 30 })` (적은 집단 복사) | |
| H11 집단 차이 | `evaluate().groupGap`, `groupAccuracyMin` | |
| H24 반 나누기 | `engine.splitClients(train, { n: 5, mode: 'iid' | 'byclass' })` (그림 데이터도 됨) | [{ name, data }] |
| H24 연합학습 | `engine.federatedTrain(train, test, { clients: 5, mode, rounds, localEpochs, layers, dp: { noise, clip }, compare })` | clients[{ name, count, classes }], history[{ round, clients[{ name, accuracy }], average }], accuracy, epsilon(dp), localOnly·central(compare) |

## v0.8 사전학습 모델 시연 (Transformers.js v4)

`import { loadLLM, loadSAM, loadASR, loadVLM, HF_MODELS, configureHf } from 'engine'` — 처음 부를 때 Hugging Face 에서 내려받는다 (huggingface.co, us.aws.cdn.hf.co 가 열려 있어야 함). `device` 기본: WebGPU 가 있으면 webgpu, 아니면 wasm.

| 활동 | 함수 | 쓰는 법 | 내려받기 |
|---|---|---|---|
| T31 SmolLM2-135M | `loadLLM()` | `nextToken(prompt,k)` (vis_next_token), `generate(prompt,{maxNew,temperature,topK,chat,onToken})` (기본 이어 쓰기, `chat:true` = 대화) → `text` (앞 띄어쓰기 포함), `firstTokenMs`, `tokensPerSec` | 118MB, 교사 시연 |
| T34 SlimSAM | `loadSAM()` | `segmentBox(img, box)`, `segmentPoint(img, pt)` → `mask[행][열]`, `encodeMs`(그림당 한 번), `decodeMs`. `maskIoU(a,b)` | 14MB |
| T35 Florence-2 | `loadVLM()` | `describe(img,'<CAPTION>'\|'<DETAILED_CAPTION>'\|'<OD>')` (영어) | 215MB, 교사 시연 |
| T36 whisper-tiny | `loadASR()` | `transcribe(samples, sampleRate, {language:'korean'})` | 41MB, 교사 시연 |

- `onProgress({file, progress, loadedMB, totalMB})` 로 내려받기 진행을 보여 줄 수 있다.
- SlimSAM 내보내기 파일은 상자 입력이 없어서, 상자를 "가운데 물체 점 + 네 모서리 물체 아님 점" 으로 바꾸고 상자 밖은 지운다.
- SmolLM2 는 한국어를 거의 못 한다 (영어 질문으로 시연). whisper 는 말이 아닌 소리(합성 사인파)에는 엉뚱한 글을 지어낸다.

## v0.7 현대 트랙 묶음 C

| 활동 | 엔진 | 쓰는 법 |
|---|---|---|
| T6 R-CNN | `proposeRegions(img,{max})`, `classifyRegions(model,img,boxes,{nmsIou})` (v0.5 그대로) | `matchDetections` → precision·recall·meanIoU |
| T15 CLIP | `captionPairs(digits,{forms})` → `clip` `dim` | `evaluate(test,{form})` → `retrievalAccuracy`(상위 8장), `zeroShotAccuracy`. `retrieve(text,data,8)` |
| T20 흐름 매칭 | `flow` `hidden` | `sample(n,{steps,keep})` (paths), `evaluate(data,{steps})` → `sampleError`, `coverageError` |
| T21 영상 디퓨전 | `generateVideoShapes({n,frames})`, `spacetimePatches({patch,tpatch})` → `video_diffusion` `hidden`(UNITS), `timesteps`, `joint` | `sample(n)` → `videos`(프레임 이어 붙임), `motionScore`. `evaluate(undefined,{n})` → `motionScore`, `patchCount` |
| T28 RAG | `ragIndex(glossaryDocs(g))`, `ragSearch(idx,q,k)` | `ragEval(idx,questions,[1,3,5])` → `hitAtK`, `ragAnswer` |
| T30 SSM | `ssm` `state`, `selective` (`generateSequenceTask('remember_first',{easy:true})` 권장) | `evaluate` → `msPerSeq`, `byDistance` |
| T33 DETR | `detr` `queries` (탐지 데이터 `generateDetection`) | `evaluate(test,{nms})` → precision·recall·meanIoU·`duplicates`. `queryPredictions(rows)` (vis_queries) |
| T35 캡션(VLM) | `generateShapeCaptions({n})` → `captioner` `tokens`(4/16/64), `bridge` | `caption(rows)`, `evaluate` → `captionAccuracy`, `kindAccuracy`, `examples` |
| T36 음성 | `melSpectrogram(clip)`, `audioToPixels(clips,{classNames})`, `synthSpeech()` (마이크 대신 자동 테스트) | 멜 그림을 `cnn` 으로 분류 |

- 모델 `evaluate(data, opts)` 가 두 번째 인자를 받는다 (detr `{score,nms}`, clip `{form}`, video_diffusion `{n,steps}`, captioner `{examples}`).
- DETR 은 쿼리와 헝가리안 매칭(`hungarian(cost)`)으로 학습하고, 기본으로 뒤집기 데이터 불리기(`augment`)를 쓴다.
- 영상 디퓨전 기본 신경망은 완전연결(은닉 4×UNITS)이다. `joint:false` 는 시간 조각(tpatch 프레임)마다 같은 신경망을 따로 쓴다. `denoiser:'transformer'` (시공간 패치 트랜스포머)는 실험용이며 훨씬 오래 학습해야 한다.
- 캡션 모델은 그림 인코더를 먼저 "어떤 도형이 있나" 로 3에폭 학습해 얼린 뒤, 연결 층과 언어 모델만 학습한다. `bridge:false` 는 배우지 않는 고정 연결.

## v0.6 현대 트랙 묶음 B

| 활동 | 엔진 | 쓰는 법 |
|---|---|---|
| T14 BERT·GPT | `transformer` `objective: 'mask'\|'next'`, `labelSentences(text,'animal',{vocab})`, `freeze()` | 사전학습 뒤 분류 데이터로 `step` 하면 분류 머리가 붙는다. `fillMask('나는 _교에서')` |
| T16 VAE | `vae` `dim`(잠재), `hidden`, `kl` | `evaluate` → `reconError` (픽셀 평균제곱오차) |
| T19 조건부 디퓨전 | `diffusion` (그림 기본 = MLP 가 깨끗한 그림을 맞힘, `denoiser:'unet'` 도 됨), `conditional`, `dropCondition` | `condAccuracy(label,{guidance,n})` → `condAccuracy`, `diversity` |
| T24 LoRA | `pretrained('ko_gpt')`, `addLoRA(r)` (기본 학습률 0.02) | `paramCounts()`, `styleRate()` ("요." 로 끝나는 비율) |
| T25 DPO | `collectPreferences({n,mode})`, `dpo(pairs,{beta,steps})` | `styleRate()` = preferenceWin |
| T26 MoE | `transformer` `experts`, `topK` | `paramCounts().activeRatio`, `inspect({statesFor}).router` |
| T27 추론 | `generateArithTask({digits,mode})`, `arithMode`, `trainRL(data,{steps})` | `evaluate` → 답 정확도, `byCarry`, `examples` |
| T29 양자화 | `cnn.quantize(bits)` (32 = 되돌리기) | `modelKB` = 파라미터 × 비트 ÷ 8 ÷ 1024 |
| T32 대조 학습 | `contrastive` `temperature`, `augShift`, `augNoise` | `linearProbe(train,test,{n})` → `probeAccuracy` |

`ko_gpt` 는 `public/models/ko_gpt.json` (167KB, 31,895개) 을 불러온다. 다른 주소면 `configurePretrained({ koGptUrl })`. 다시 만들기: `npx vite-node scripts/build-ko-gpt.ts`.
디퓨전 β 일정은 0.1/T ~ 20/T (DDPM 의 1e-4~0.02 를 T 에 맞춰 늘림) 이라 걸음 수가 적어도 끝에서 순수한 노이즈가 된다.

## 오류
모든 오류는 `EngineError { code, message }`. **`message` 는 학생에게 바로 보여줄 한국어 문장**이라 블록 말풍선에 그대로 쓰면 된다.
code: `NO_DATA`, `NOT_TRAINED`, `BAD_CONFIG`, `BAD_INPUT`, `DIM_MISMATCH`, `CSV_PARSE`, `UNKNOWN_MODEL`, `NO_FEATURE_EXTRACTOR`.
설정 검사는 `createModel`/`configure` 시점에 한다 (예: K=0 → "K 값은 1~500 사이의 정수여야 해요.").
Worker 클라이언트에서는 `configure()` 가 동기 계약이라 검사 오류가 다음 호출에서 난다.

## 계약 v0.3 에 더한 선택 필드 (화면이 안 써도 됨)
- `Row.group` · `parseCSV` 의 `groupBy` (H11)
- `ModelConfig`: `optimizer`('adam'|'sgd'), `batchSize`, `distance`, `featureExtractor`, `headLayers`; `Activation` 에 `'linear'`
- `StepInfo.diverged`, `Prediction.label`(클래스 이름)
- `Inspection`: `biases`, `leastSquares`, `epoch`, `classNames`; `neighbors[].index`, `mistakes[].index`
- `ModelHandle.reset()` (처음부터 버튼)
- `ModelConfig`: `minSamples`(tree), `init`·`halfStep`(kmeans), `threshold`(logistic); `GeneratorKind` 에 `'gate_nand'`
- `StepInfo.phase`(kmeans halfStep), `TreeNode.featureName`·`depth`, `Inspection.phase`
- `EvalResult.precision`·`recall` (두 클래스), kmeans `evaluate` 의 `clusterSizes`·`inertia`

## 테스트 (Q1)
`cd engine && npm ci && npm test` — 139개. 앱이 배포하는 `public/content/high/datasets/` 와 콘텐츠 쪽 기준값 사본 `test/fixtures/*.json` 을 읽어 비교한다 (`DATASETS_DIR` 로 위치 변경). PR 마다 GitHub Actions 가 돌린다.
v0.4: 상자·NMS·탐지 채점, 지름길 신경망·순환 모델 기울기 수치 미분 검사, 글자 모델 이어 쓰기, LSTM 첫 글자 기억, CNN·잔차·창 훑기·격자 탐지기, YOLOX 강아지 사진, Worker 왕복. 기존: 최소제곱 해, 경사하강 18가지 (학습률×걸음 수, 발산 여부 포함), 과일 KNN 10가지, 역전파 수치 미분 검사, XOR, 나선, 과적합+L2, 전이학습(가짜 추출기), Worker 왕복, CSV 엣지 케이스.

## 확인 상태와 남은 일
- MobileNet 로딩: 화면 쪽에서 `storage.googleapis.com/tfjs-models/savedmodel/mobilenet_v2_1.0_224` (v2, α=1.0, graph model)를 `public/models/` 에 두고 `modelUrl` 로 넘겨 오프라인 로딩·학습·실시간 예측까지 확인함 (2026-12-21).
- 브라우저 실기기(크롬북) 성능 측정 (Q3).
- 역사 트랙 CNN·YOLO 학습 속도는 node(TF.js CPU)에서만 쟀다. 브라우저 WebGL 실측 필요 (Q3).
- 아직 없는 모듈: 텍스트 코드 변환(N12), 2·3순위 확장(옵티마이저 경주, 드롭아웃, 교차검증 등), 역사 트랙 2순위.
