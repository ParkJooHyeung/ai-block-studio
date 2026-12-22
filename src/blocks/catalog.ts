/**
 * 블록 사전 (C7의 코드 버전). 블록 하나 = 항목 하나.
 * 편집기(Blockly 정의·툴박스), 연결 규칙, 실행기, 텍스트 코드 보기가 모두 이 목록을 기준으로 쓴다.
 *
 * requires: 이 블록 위쪽(앞)에 있어야 하는 능력. 없으면 블록이 아예 끼워지지 않는다.
 * provides: 이 블록이 실행된 뒤 생기는 능력.
 * providesInside: 이 블록의 안쪽(문 입력)에서만 쓰이는 능력 (예: 신경망 안의 층).
 */

export type Capability = 'data' | 'split' | 'images' | 'model' | 'net' | 'trained';
export type CategoryId = 'data' | 'model' | 'train' | 'eval' | 'vis' | 'flow';

export interface CategoryInfo {
  id: CategoryId;
  name: string;
  colour: string;
  /** 이음새 표시 아이콘 */
  icon: string;
}

export const CATEGORIES: CategoryInfo[] = [
  { id: 'data', name: '데이터', colour: '#2f9e64', icon: '▦' },
  { id: 'model', name: '모델', colour: '#3a6fd8', icon: '◆' },
  { id: 'train', name: '학습', colour: '#e1782a', icon: '↻' },
  { id: 'eval', name: '평가', colour: '#8a52cf', icon: '✓' },
  { id: 'vis', name: '결과 보기', colour: '#c99a00', icon: '◉' },
  { id: 'flow', name: '흐름', colour: '#6b7486', icon: '⋯' },
];

type Field =
  | { type: 'field_number'; name: string; value: number; min?: number; max?: number; precision?: number }
  | { type: 'field_dropdown'; name: string; options: [string, string][] }
  | { type: 'field_input'; name: string; text: string }
  | { type: 'field_label'; name: string; text: string; class?: string }
  | { type: 'input_statement'; name: string; check?: string | string[] }
  | { type: 'input_dummy' };

export interface BlockSpec {
  type: string;
  category: CategoryId;
  /** Blockly 메시지 (%1, %2 … 가 args 순서) */
  message: string;
  args?: Field[];
  /** 두 번째 줄 이후 (문 입력이 있는 블록) */
  message1?: string;
  args1?: Field[];
  message2?: string;
  args2?: Field[];
  hat?: boolean;
  requires?: Capability[];
  provides?: Capability[];
  providesInside?: Capability[];
  /** 실행 중 블록 위에 값을 보여 줄 칸 이름 */
  preview?: string;
  help: string;
  /** "블록 열어보기"에서 보여 줄 세부 단계 */
  inside?: string[];
}

const PREVIEW = (name = 'PREVIEW'): Field => ({ type: 'field_label', name, text: '', class: 'mlb-preview' });

export const BLOCKS: BlockSpec[] = [
  // ---------- 흐름 ----------
  {
    type: 'flow_start', category: 'flow', hat: true, message: '▶ 실행하면',
    help: '실행 버튼을 누르면 이 블록 아래에 붙은 블록이 위에서부터 차례로 실행돼요.',
  },
  {
    type: 'flow_repeat', category: 'flow', message: '%1 번 반복',
    args: [{ type: 'field_number', name: 'TIMES', value: 10, min: 1, max: 1000, precision: 1 }],
    message1: '%1', args1: [{ type: 'input_statement', name: 'DO' }],
    help: '안쪽 블록을 정한 횟수만큼 되풀이해요.',
  },
  {
    type: 'flow_every', category: 'flow', message: '만약 반복 횟수가 %1 의 배수이면',
    args: [{ type: 'field_number', name: 'N', value: 10, min: 1, max: 1000, precision: 1 }],
    message1: '%1', args1: [{ type: 'input_statement', name: 'DO' }],
    help: '반복 블록 안에서만 써요. 반복 횟수가 N, 2N, 3N… 일 때만 안쪽 블록을 실행해요.',
  },

  // ---------- 데이터 ----------
  {
    type: 'data_sample', category: 'data', message: '예제 데이터 불러오기 %1',
    args: [{ type: 'field_dropdown', name: 'NAME', options: [['과일 (무게·당도)', 'fruit'], ['공부 시간-점수', 'study'], ['과일 + 이상값', 'fruit_outlier'], ['공부 시간-합격', 'study_pass']] }],
    provides: ['data'], preview: 'PREVIEW',
    help: '도구에 들어 있는 연습용 데이터를 불러와요.',
    inside: ['파일 읽기', '숫자 열은 특징, 마지막 열은 정답(레이블)으로 정하기'],
  },
  {
    type: 'data_generate', category: 'data', message: '예제 데이터 만들기 %1 점 %2 개 흩어짐 %3',
    args: [
      { type: 'field_dropdown', name: 'KIND', options: [['나선', 'spiral'], ['동심원', 'circles'], ['반달', 'moons'], ['XOR', 'xor'], ['두 덩어리', 'blobs'], ['AND 진리표', 'gate_and'], ['OR 진리표', 'gate_or'], ['NAND 진리표', 'gate_nand'], ['XOR 진리표', 'gate_xor']] },
      { type: 'field_number', name: 'N', value: 300, min: 20, max: 1000, precision: 1 },
      { type: 'field_number', name: 'NOISE', value: 0.1, min: 0, max: 1 },
    ],
    provides: ['data'], preview: 'PREVIEW',
    help: '두 종류의 점을 정한 모양으로 만들어요. 흩어짐이 클수록 두 종류가 섞여요.',
  },
  {
    type: 'data_csv', category: 'data', message: 'CSV 불러오기 파일 %1 정답 열 %2',
    args: [{ type: 'field_input', name: 'FILE', text: '' }, { type: 'field_input', name: 'LABEL', text: '' }],
    provides: ['data'], preview: 'PREVIEW',
    help: '결과 패널의 [데이터] 탭에서 올린 CSV 파일을 불러와요. 정답 열을 비우면 마지막 열이 정답이에요.',
  },
  {
    type: 'data_features', category: 'data', message: '특징 %1 , %2 고르기',
    args: [{ type: 'field_input', name: 'F1', text: '' }, { type: 'field_input', name: 'F2', text: '' }],
    requires: ['data'],
    help: '모델이 볼 특징(열)을 골라요. 두 번째 칸은 비워 둘 수 있어요.',
  },
  {
    type: 'data_normalize', category: 'data', message: '특징 크기 맞추기 (표준화)',
    requires: ['data'],
    help: '특징마다 평균 0, 표준편차 1이 되게 바꿔요. 단위가 다른 특징(g와 브릭스)을 공평하게 비교할 수 있어요.',
    inside: ['특징마다 평균 구하기', '특징마다 표준편차 구하기', '(값 − 평균) ÷ 표준편차'],
  },
  {
    type: 'data_minmax', category: 'data', message: '특징 크기 맞추기 (최소-최대)',
    requires: ['data'],
    help: '특징마다 가장 작은 값은 0, 가장 큰 값은 1이 되게 바꿔요.',
    inside: ['특징마다 최솟값·최댓값 구하기', '(값 − 최솟값) ÷ (최댓값 − 최솟값)'],
  },
  {
    type: 'data_product', category: 'data', message: '특징 만들기 %1 × %2',
    args: [{ type: 'field_input', name: 'F1', text: 'x1' }, { type: 'field_input', name: 'F2', text: 'x2' }],
    requires: ['data'],
    help: '두 특징을 곱한 새 특징을 더해요. 직선 모델도 곡선 모양의 경계를 배울 수 있게 돼요.',
  },
  {
    type: 'data_split', category: 'data', message: '훈련용 %1 % , 나머지는 %2 으로 나누기',
    args: [
      { type: 'field_number', name: 'RATIO', value: 80, min: 10, max: 95, precision: 1 },
      { type: 'field_dropdown', name: 'AS', options: [['테스트용', 'test'], ['검증용', 'validation']] },
    ],
    requires: ['data'], provides: ['split'], preview: 'PREVIEW',
    help: '데이터를 무작위로 섞어 훈련용과 테스트(또는 검증)용으로 나눠요. 모델은 훈련용만 보고 배워요.',
  },
  {
    type: 'data_take', category: 'data', message: '훈련 데이터 %1 개만 쓰기',
    args: [{ type: 'field_number', name: 'N', value: 30, min: 2, max: 1000, precision: 1 }],
    requires: ['data'], preview: 'PREVIEW',
    help: '훈련 데이터를 일부러 줄여요. 데이터가 적으면 무슨 일이 생기는지 실험할 때 써요.',
  },
  {
    type: 'data_webcam', category: 'data', message: '웹캠으로 %1 사진 모으기 %2',
    args: [{ type: 'field_input', name: 'CLASS', text: '사과' }, PREVIEW()],
    provides: ['images'], preview: 'PREVIEW',
    help: '결과 패널의 [웹캠] 탭에서 이 이름의 사진을 찍어 모아요. 분류마다 블록을 하나씩 놓아요.',
  },

  // ---------- 모델 ----------
  {
    type: 'model_knn', category: 'model', message: '이웃 찾기 모델 K = %1',
    args: [{ type: 'field_number', name: 'K', value: 3, min: 1, max: 50, precision: 1 }],
    requires: ['data'], provides: ['model'],
    help: '새 점과 가장 가까운 훈련 점 K개를 찾아, 많은 쪽 정답으로 예측해요.',
    inside: ['모든 훈련 점과 거리 재기', '가까운 순서로 K개 고르기', 'K개의 정답 중 많은 쪽으로 투표'],
  },
  {
    type: 'model_linear', category: 'model', message: '직선 예측 모델 만들기',
    requires: ['data'], provides: ['model'],
    help: '예측 = w × 입력 + b 모양의 직선 모델이에요. w(기울기)와 b(절편)를 학습으로 찾아요.',
    inside: ['w = 0, b = 0 에서 시작', '예측 = w × x + b'],
  },
  {
    type: 'model_nn', category: 'model', message: '신경망 만들기',
    message1: '%1', args1: [{ type: 'input_statement', name: 'LAYERS' }],
    message2: '출력층 (분류 개수만큼 자동)',
    requires: ['data'], provides: ['model'], providesInside: ['net'],
    help: '안쪽에 층을 쌓아 신경망을 만들어요. 입력층과 출력층은 데이터에 맞춰 자동으로 붙어요.',
    inside: ['입력층 (특징 개수만큼)', '안쪽에 쌓은 은닉층', '출력층 + 소프트맥스'],
  },
  {
    type: 'model_layer', category: 'model', message: '층 추가 뉴런 %1 개 활성화 %2',
    args: [
      { type: 'field_number', name: 'UNITS', value: 8, min: 1, max: 32, precision: 1 },
      { type: 'field_dropdown', name: 'ACT', options: [['ReLU', 'relu'], ['tanh', 'tanh'], ['시그모이드', 'sigmoid']] },
    ],
    requires: ['net'],
    help: '신경망 만들기 블록 안에만 들어가요. 뉴런이 많을수록 더 복잡한 모양을 배울 수 있어요.',
    inside: ['뉴런마다: 입력 × 가중치의 합 + 편향', '활성화 함수 통과'],
  },
  {
    type: 'model_l2', category: 'model', message: 'L2 정규화 %1',
    args: [{ type: 'field_number', name: 'L2', value: 0.01, min: 0, max: 1 }],
    requires: ['net'],
    help: '가중치가 너무 커지지 않게 벌점을 줘요. 훈련 데이터를 외우는 것(과적합)을 줄여요.',
  },
  {
    type: 'model_tree', category: 'model', message: '결정트리 모델 깊이 %1',
    args: [{ type: 'field_number', name: 'DEPTH', value: 3, min: 1, max: 10, precision: 1 }],
    requires: ['data'], provides: ['model'],
    help: '"무게가 200g 이하인가?" 같은 예/아니오 질문을 깊이만큼 이어서 분류해요.',
    inside: ['모든 특징·기준값으로 나눠 보기', '지니 불순도가 가장 많이 줄어드는 질문 고르기', '양쪽에서 깊이만큼 되풀이'],
  },
  {
    type: 'model_perceptron', category: 'model', message: '퍼셉트론 w1 %1 w2 %2 편향 %3',
    args: [
      { type: 'field_number', name: 'W1', value: 1, min: -10, max: 10 },
      { type: 'field_number', name: 'W2', value: 1, min: -10, max: 10 },
      { type: 'field_number', name: 'B', value: -1.5, min: -10, max: 10 },
    ],
    requires: ['data'], provides: ['model', 'trained'],
    help: '입력 × 가중치의 합에 편향을 더해 0보다 크면 1, 아니면 0을 내는 뉴런 하나예요. 값을 직접 정하거나 학습시킬 수 있어요.',
    inside: ['z = w1 × 입력1 + w2 × 입력2 + 편향', 'z > 0 이면 1, 아니면 0'],
  },
  {
    type: 'model_logistic', category: 'model', message: '확률 예측 모델 (로지스틱 회귀)',
    requires: ['data'], provides: ['model'],
    help: '직선의 값 z를 시그모이드 함수에 넣어 0~1 사이의 확률로 바꿔요. 0.5보다 크면 1로 예측해요.',
    inside: ['z = w · x + b', '확률 = 1 ÷ (1 + e^(−z))', '손실: 교차엔트로피'],
  },
  {
    type: 'model_kmeans', category: 'model', message: 'k-평균 군집 K = %1',
    args: [{ type: 'field_number', name: 'K', value: 3, min: 1, max: 10, precision: 1 }],
    requires: ['data'], provides: ['model'],
    help: '정답 없이 비슷한 점끼리 K개의 무리로 묶어요. 중심점을 정하고, 가까운 중심으로 나누고, 중심을 옮기기를 되풀이해요.',
    inside: ['중심점 K개를 아무 점에나 놓기', '각 점을 가장 가까운 중심의 무리로', '무리마다 평균 위치로 중심 옮기기'],
  },
  {
    type: 'model_transfer', category: 'model', message: '사전학습 특징 추출 + 분류 머리 만들기',
    requires: ['images'], provides: ['model'],
    help: '수많은 사진으로 미리 학습된 신경망(MobileNet)으로 특징을 뽑고, 그 위에 작은 분류기만 새로 학습해요.',
    inside: ['사진을 224×224로 맞추기', 'MobileNet으로 특징 벡터 뽑기 (고정)', '특징 → 분류 머리(작은 층) 학습'],
  },

  // ---------- 학습 ----------
  {
    type: 'train_config', category: 'train', message: '학습 설정 손실 %1 학습률 %2',
    args: [
      { type: 'field_dropdown', name: 'LOSS', options: [['평균제곱오차', 'mse'], ['교차엔트로피', 'crossentropy']] },
      { type: 'field_number', name: 'LR', value: 0.05, min: 0.0001, max: 5 },
    ],
    requires: ['model'],
    help: '틀린 정도를 재는 방법(손실)과 한 걸음의 크기(학습률)를 정해요.',
  },
  {
    type: 'train_fit', category: 'train', message: '학습하기 %1', args: [PREVIEW()],
    requires: ['model'], provides: ['trained'], preview: 'PREVIEW',
    help: '훈련 데이터로 모델을 학습시켜요.',
  },
  {
    type: 'train_epochs', category: 'train', message: '%1 번 반복 학습 %2',
    args: [{ type: 'field_number', name: 'EPOCHS', value: 50, min: 1, max: 2000, precision: 1 }, PREVIEW()],
    requires: ['model'], provides: ['trained'], preview: 'PREVIEW',
    help: '훈련 데이터 전체를 정한 횟수(에폭)만큼 되풀이해 학습해요.',
    inside: ['예측하기', '손실 계산', '기울기 구하기(역전파)', '가중치 조금 바꾸기'],
  },
  {
    type: 'train_step', category: 'train', message: '한 걸음 학습 %1', args: [PREVIEW()],
    requires: ['model'], provides: ['trained'], preview: 'PREVIEW',
    help: '경사를 따라 딱 한 걸음만 내려가요. 반복 블록 안에 넣어 한 걸음씩 지켜봐요.',
    inside: ['손실의 기울기 구하기', '새 값 = 지금 값 − 학습률 × 기울기'],
  },

  {
    type: 'train_cluster_step', category: 'train', message: '한 단계 군집 (나누고 중심 옮기기) %1', args: [PREVIEW()],
    requires: ['model'], provides: ['trained'], preview: 'PREVIEW',
    help: 'k-평균을 한 단계만 진행해요: 점을 가까운 중심으로 나누고, 중심을 무리의 평균으로 옮겨요.',
    inside: ['각 점 → 가장 가까운 중심', '중심 ← 무리 점들의 평균'],
  },

  // ---------- 평가 ----------
  {
    type: 'eval_accuracy', category: 'eval', message: '정확도 보기 %1', args: [PREVIEW()],
    requires: ['trained'], preview: 'PREVIEW',
    help: '테스트(또는 검증) 데이터에서 맞힌 비율을 보여 줘요. 나누지 않았다면 훈련 데이터로 재요.',
  },
  {
    type: 'eval_confusion', category: 'eval', message: '혼동행렬 보기',
    requires: ['trained'],
    help: '실제 정답과 예측을 표로 비교해 어떤 것을 무엇으로 헷갈렸는지 보여 줘요.',
  },

  // ---------- 결과 보기 ----------
  { type: 'eval_tree', category: 'vis', message: '트리 그림 보기', requires: ['trained'], help: '결정트리가 어떤 질문을 어떤 순서로 하는지 나무 그림으로 보여 줘요.' },
  { type: 'vis_truth', category: 'vis', message: '진리표 보기', requires: ['trained'], help: '입력 조합마다 가중합 z와 출력을 표로 보여 줘요.' },
  { type: 'vis_clusters', category: 'vis', message: '군집 그리기', requires: ['model'], help: '점을 무리별 색으로 칠하고, 중심점과 중심이 움직인 길을 그려요.' },
  { type: 'vis_sigmoid', category: 'vis', message: '시그모이드 곡선 그리기', requires: ['trained'], help: '가중합 z와 확률의 관계(S자 곡선)를 그리고, 데이터 점을 그 위에 찍어요.' },
  { type: 'vis_stats', category: 'vis', message: '특징 범위 보기', requires: ['data'], help: '특징마다 최솟값·평균·최댓값을 막대로 보여 줘요. 정규화 전후에 하나씩 놓아 비교해요.' },
  { type: 'vis_table', category: 'vis', message: '데이터 표 보기', requires: ['data'], help: '지금 데이터를 표로 보여 줘요.' },
  { type: 'vis_scatter', category: 'vis', message: '산점도 그리기', requires: ['data'], help: '특징 두 개를 가로·세로 축으로 점을 찍어요.' },
  { type: 'vis_fit_line', category: 'vis', message: '예측 직선 그리기', requires: ['model'], help: '데이터 점 위에 지금 모델의 예측 직선(예측 = w × x + b)을 겹쳐 그려요.' },
  { type: 'vis_boundary', category: 'vis', message: '결정 경계 그리기', requires: ['trained'], help: '평면의 모든 곳에서 모델이 무엇으로 예측하는지 색으로 칠해요.' },
  { type: 'vis_loss_curve', category: 'vis', message: '손실 곡선 그리기', requires: ['trained'], help: '학습할수록 손실이 어떻게 변했는지 그려요. 검증 데이터가 있으면 두 곡선을 같이 그려요.' },
  { type: 'vis_contour', category: 'vis', message: '손실 등고선 위에 현재 위치 찍기', requires: ['model'], help: 'w와 b에 따른 손실을 등고선 지도로 그리고, 지금 모델의 위치와 지나온 길을 찍어요.' },
  { type: 'vis_network', category: 'vis', message: '신경망 그림 보기', requires: ['model'], help: '층과 뉴런, 가중치를 그림으로 보여 줘요. 선이 굵을수록 가중치가 커요.' },
  { type: 'vis_live', category: 'vis', message: '실시간 예측 막대 보여주기', requires: ['trained'], help: '웹캠 화면을 계속 예측해 분류별 확률을 막대로 보여 줘요.' },
  {
    type: 'vis_say', category: 'vis', message: '%1 라고 말하기',
    args: [{ type: 'field_input', name: 'TEXT', text: '안녕!' }],
    help: '결과 패널에 말풍선을 띄워요.',
  },
];

export const BLOCK_MAP: Record<string, BlockSpec> = Object.fromEntries(BLOCKS.map((b) => [b.type, b]));
export const CATEGORY_MAP: Record<CategoryId, CategoryInfo> = Object.fromEntries(CATEGORIES.map((c) => [c.id, c])) as Record<CategoryId, CategoryInfo>;

export const CAPABILITY_NAMES: Record<Capability, string> = {
  data: '데이터', split: '데이터 나누기', images: '사진 데이터', model: '모델', net: '신경망 만들기 블록 안', trained: '학습',
};
