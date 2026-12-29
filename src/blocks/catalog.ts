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
    args: [{ type: 'field_dropdown', name: 'NAME', options: [['과일 (무게·당도)', 'fruit'], ['공부 시간-점수', 'study'], ['과일 + 이상값', 'fruit_outlier'], ['공부 시간-합격', 'study_pass'], ['손글씨 숫자 (28×28)', 'digits'], ['도형 장면 (64×64, 정답 상자)', 'shapes'], ['짧은 한국어 문장', 'ko_sentences'], ['컬러 도형 (16×16, 5종)', 'color_shapes'], ['존댓말 문장', 'ko_polite'], ['장학금 심사 기록 (지역 가·나)', 'scholarship'], ['화단 식물 (건강·병듦)', 'plants'], ['생활 습관과 모의고사 점수', 'habits'], ['지저분한 과일 데이터', 'fruit_dirty'], ['두 반달 (잡음, 400점)', 'moons_noisy_400'], ['반려동물 측정', 'pets'], ['키와 발 크기', 'foot_height'], ['걷기 시간과 걸음 수', 'walk_steps'], ['생활 습관 설문 (정답 없음)', 'sleep_habits'], ['급식 잔반', 'lunch_waste'], ['날씨와 매점 판매', 'snack_weather'], ['새 급식 메뉴 설문', 'menu_survey'], ['과일 카드', 'fruit_cards'], ['동물 카드', 'animal_cards'], ['사과 카드 (빨간 사과만)', 'apples_red_only'], ['사과 카드 (골고루)', 'apples_mixed'], ['기온과 아이스크림', 'icecream_days'], ['손으로 그린 도형', 'shape_doodles']] }],
    provides: ['data'], preview: 'PREVIEW',
    help: '도구에 들어 있는 연습용 데이터를 불러와요. 손글씨 숫자·도형 장면은 그림, 한국어 문장은 글자 순서 데이터예요.',
    inside: ['파일 읽기', '숫자 열은 특징, 마지막 열은 정답(레이블)으로 정하기'],
  },
  {
    type: 'data_generate', category: 'data', message: '예제 데이터 만들기 %1 점 %2 개 흩어짐 %3',
    args: [
      { type: 'field_dropdown', name: 'KIND', options: [['나선', 'spiral'], ['동심원', 'circles'], ['반달', 'moons'], ['XOR', 'xor'], ['두 덩어리', 'blobs'], ['AND 진리표', 'gate_and'], ['OR 진리표', 'gate_or'], ['NAND 진리표', 'gate_nand'], ['XOR 진리표', 'gate_xor'], ['원 위 8덩어리', 'ring8']] },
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
    type: 'data_split', category: 'data', message: '훈련용 %1 % , 나머지는 %2 으로 나누기 · 섞는 순서 %3',
    args: [
      { type: 'field_number', name: 'RATIO', value: 80, min: 10, max: 95, precision: 1 },
      { type: 'field_dropdown', name: 'AS', options: [['테스트용', 'test'], ['검증용', 'validation']] },
      { type: 'field_number', name: 'SEED', value: 42, min: 0, max: 99999, precision: 1 },
    ],
    requires: ['data'], provides: ['split'], preview: 'PREVIEW',
    help: '데이터를 섞어 훈련용과 테스트(또는 검증)용으로 나눠요. 모델은 훈련용만 보고 배워요. 섞는 순서 숫자가 같으면 늘 똑같이 나뉘고, 숫자를 바꾸면 다르게 섞여요. 0이면 실행할 때마다 새로 섞어요.',
  },
  {
    type: 'data_take', category: 'data', message: '훈련 데이터 %1 개만 쓰기',
    args: [{ type: 'field_number', name: 'N', value: 30, min: 2, max: 1000, precision: 1 }],
    requires: ['data'], preview: 'PREVIEW',
    help: '훈련 데이터를 일부러 줄여요. 데이터가 적으면 무슨 일이 생기는지 실험할 때 써요.',
  },
  {
    type: 'data_shift', category: 'data', message: '그림을 %1 픽셀까지 무작위로 밀기 대상 %2',
    args: [
      { type: 'field_number', name: 'PX', value: 4, min: 0, max: 12, precision: 1 },
      { type: 'field_dropdown', name: 'ON', options: [['테스트 데이터만', 'test'], ['모든 데이터', 'all']] },
    ],
    requires: ['data'], preview: 'PREVIEW',
    help: '그림 속 내용을 상하좌우로 조금씩 옮겨요. 위치가 바뀌어도 모델이 알아보는지 시험할 때 써요.',
  },
  {
    type: 'data_seq_task', category: 'data', message: '기억 과제 만들기 %1 길이 %2',
    args: [
      { type: 'field_dropdown', name: 'KIND', options: [['첫 글자 기억하기', 'first'], ['괄호 짝 맞추기', 'brackets']] },
      { type: 'field_number', name: 'LEN', value: 10, min: 2, max: 200, precision: 1 },
    ],
    provides: ['data'], preview: 'PREVIEW',
    help: '순서 데이터를 만들어요. 첫 글자 기억하기는 맨 앞 글자(가·나·다·라 중 하나)를 끝까지 기억해야 맞힐 수 있어요. 길이가 길수록 어려워요.',
  },
  {
    type: 'data_webcam', category: 'data', message: '웹캠으로 %1 사진 모으기 %2',
    args: [{ type: 'field_input', name: 'CLASS', text: '사과' }, PREVIEW()],
    provides: ['images'], preview: 'PREVIEW',
    help: '결과 패널의 [웹캠] 탭에서 이 이름의 사진을 찍어 모아요. 분류마다 블록을 하나씩 놓아요.',
  },
  {
    type: 'data_sound', category: 'data', message: '소리 예시 모으기 %1 %2',
    args: [{ type: 'field_input', name: 'CLASS', text: '손뼉' }, PREVIEW()],
    provides: ['data'], preview: 'PREVIEW',
    help: '결과 패널의 [소리] 탭에서 마이크 켜기를 누른 뒤 이 이름의 소리를 1초씩 녹음해 모아요. 소리는 숫자 무늬로만 바뀌고 기기 밖으로 나가지 않아요.',
  },
  {
    type: 'data_doodle', category: 'data', message: '그림 예시 모으기 %1 %2',
    args: [{ type: 'field_input', name: 'CLASS', text: '동그라미' }, PREVIEW()],
    // 그림으로 이웃 찾기·트리도 배우게 data 도 준다 (엔진 v0.9.7 이 그림을 16×16 표로 바꾼다)
    provides: ['images', 'data'], preview: 'PREVIEW',
    help: '결과 패널의 [그리기] 탭에서 이 이름의 그림을 손가락이나 마우스로 그려 모아요. 종류마다 블록을 하나씩 놓아요. 그림은 기기 밖으로 나가지 않아요.',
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
    // 초등 E1: 사람이 정한 규칙 (학습 없음)
    type: 'model_rule', category: 'model', message: '내가 정한 규칙: %1 %2 아니면 %3',
    args: [
      { type: 'field_dropdown', name: 'IF', options: [['길쭉하면', '길쭉하면'], ['빨가면', '빨가면'], ['크면', '크면'], ['작으면', '작으면']] },
      { type: 'field_dropdown', name: 'THEN', options: [['바나나', '바나나'], ['사과', '사과'], ['귤', '귤']] },
      { type: 'field_dropdown', name: 'ELSE', options: [['사과', '사과'], ['바나나', '바나나'], ['귤', '귤']] },
    ],
    requires: ['data'], provides: ['model', 'trained'],
    help: '내가 정한 규칙으로 카드를 나눠요. 길쭉한 정도가 5보다 크면 "길쭉하다", 빨간 정도가 6보다 크면 "빨갛다", 크기가 10cm보다 크면 "크다"로 봐요. 공부하기 없이 바로 써요.',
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
      { type: 'field_number', name: 'UNITS', value: 8, min: 1, max: 128, precision: 1 },
      { type: 'field_dropdown', name: 'ACT', options: [['ReLU', 'relu'], ['tanh', 'tanh'], ['시그모이드', 'sigmoid']] },
    ],
    requires: ['net'],
    help: '신경망 만들기 블록 안에만 들어가요. 뉴런이 많을수록 더 복잡한 모양을 배울 수 있어요.',
    inside: ['뉴런마다: 입력 × 가중치의 합 + 편향', '활성화 함수 통과'],
  },
  {
    type: 'layer_conv', category: 'model', message: '합성곱 층 필터 %1 개 크기 %2 활성화 %3',
    args: [
      { type: 'field_number', name: 'FILTERS', value: 6, min: 1, max: 64, precision: 1 },
      { type: 'field_number', name: 'SIZE', value: 5, min: 1, max: 9, precision: 1 },
      { type: 'field_dropdown', name: 'ACT', options: [['ReLU', 'relu'], ['tanh', 'tanh'], ['시그모이드', 'sigmoid']] },
    ],
    requires: ['net'],
    help: '작은 필터(크기×크기)를 그림 위로 미끄러뜨리며 선·모서리 같은 무늬를 찾아요. 필터마다 특징 맵이 하나씩 생겨요.',
    inside: ['필터를 한 칸씩 옮기기', '칸마다: 필터 × 그림 조각의 합 + 편향', '활성화 함수 통과 → 특징 맵'],
  },
  {
    type: 'layer_pool', category: 'model', message: '풀링 층 %1 칸씩 묶어 가장 큰 값 남기기',
    args: [{ type: 'field_number', name: 'SIZE', value: 2, min: 2, max: 4, precision: 1 }],
    requires: ['net'],
    help: '칸 묶음에서 가장 큰 값만 남겨 특징 맵을 줄여요. 무늬가 조금 옮겨져도 같은 값이 남아요.',
  },
  {
    type: 'layer_flatten', category: 'model', message: '펼치기 (2차원 → 1줄)',
    requires: ['net'],
    help: '특징 맵을 한 줄로 펼쳐 완전연결 층에 넣을 수 있게 해요. 빠뜨리면 자동으로 펼쳐요.',
  },
  {
    type: 'layer_residual', category: 'model', message: '잔차 블록 필터 %1 개 지름길 %2',
    args: [
      { type: 'field_number', name: 'UNITS', value: 16, min: 1, max: 64, precision: 1 },
      { type: 'field_dropdown', name: 'SKIP', options: [['켜기', 'on'], ['끄기', 'off']] },
    ],
    requires: ['net'],
    help: '합성곱 층 2개를 묶은 블록이에요. 지름길을 켜면 입력을 출력에 그대로 더해서, 층을 깊게 쌓아도 기울기가 앞까지 잘 전해져요.',
    inside: ['합성곱 3×3 → ReLU', '합성곱 3×3', '지름길: 위 결과 + 블록 입력', 'ReLU'],
  },
  {
    type: 'layer_repeat', category: 'model', message: '층 %1 번 쌓기',
    args: [{ type: 'field_number', name: 'TIMES', value: 4, min: 1, max: 30, precision: 1 }],
    message1: '%1', args1: [{ type: 'input_statement', name: 'DO' }],
    requires: ['net'], providesInside: ['net'],
    help: '안쪽 층들을 정한 번수만큼 이어 쌓아요. 깊은 신경망을 블록 몇 개로 만들 수 있어요.',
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
    type: 'model_pretrained', category: 'model', message: '미리 학습된 모델 %1 %2',
    args: [{ type: 'field_dropdown', name: 'NAME', options: [['도형 분류기 (작은 조각 → 배경·동그라미·네모·세모)', 'shape_classifier'], ['YOLOX-nano 물체 탐지 (COCO 80종)', 'yolox_nano'], ['작은 한국어 GPT (반말 문장으로 학습)', 'ko_gpt'], ['SmolLM2-135M (영어, 교사 시연)', 'smollm2_135m'], ['경량 분할 모델 SlimSAM (14MB)', 'sam_lite'], ['받아쓰기 whisper-tiny (교사 시연)', 'whisper_tiny'], ['그림 설명 Florence-2 (교사 시연)', 'florence2']] }, PREVIEW()],
    provides: ['model', 'trained'], preview: 'PREVIEW',
    help: '이미 학습을 마친 모델을 불러와요. 도형 분류기는 20×20 크기 창 조각이 원·네모·세모·배경 중 무엇인지 알려 주고, YOLOX-nano는 사진 속 사람·컵·의자 같은 물체 80종을 찾아요.',
  },
  {
    type: 'model_yolo', category: 'model', message: 'YOLO 탐지 모델 격자 %1 칸 × 같은 수',
    args: [{ type: 'field_number', name: 'GRID', value: 4, min: 1, max: 8, precision: 1 }],
    requires: ['data'], provides: ['model'],
    help: '사진을 격자로 나누고, 칸마다 "여기 물체 중심이 있나, 상자 크기는, 무슨 물체인가"를 한 번에 예측해요.',
    inside: ['합성곱·풀링으로 사진을 격자 크기까지 줄이기', '칸마다: 물체 신뢰도, 상자 (x, y, 너비, 높이), 종류 확률', '신뢰도 기준 넘는 칸만 상자로'],
  },
  {
    type: 'model_seq', category: 'model', message: '순환 모델 %1 은닉 크기 %2',
    args: [
      { type: 'field_dropdown', name: 'CELL', options: [['RNN', 'rnn'], ['LSTM', 'lstm']] },
      { type: 'field_number', name: 'HIDDEN', value: 32, min: 2, max: 128, precision: 1 },
    ],
    requires: ['data'], provides: ['model'],
    help: '글자를 하나씩 읽으며 은닉 상태(기억)를 갱신해요. LSTM은 입력·망각·출력 게이트로 무엇을 기억하고 잊을지 정해요.',
    inside: ['글자 → 벡터', '은닉 상태 = f(지금 글자, 이전 은닉 상태)', 'LSTM: 게이트가 셀 기억을 지키거나 지움', '마지막 은닉 상태 → 출력'],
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

  {
    type: 'detect_slide', category: 'eval', message: '창 훑기 창 크기 %1 간격 %2 %3',
    args: [
      { type: 'field_number', name: 'WIN', value: 16, min: 8, max: 64, precision: 1 },
      { type: 'field_number', name: 'STRIDE', value: 8, min: 1, max: 32, precision: 1 },
      PREVIEW(),
    ],
    requires: ['trained'], preview: 'PREVIEW',
    help: '분류 모델로 사진 위에서 작은 창을 옮겨 가며 칸마다 "여기 물체가 있나?"를 물어요. 창이 많을수록 느려요.',
    inside: ['창을 왼쪽 위에서 시작', '창 안 그림을 분류기에 넣기', '간격만큼 옮겨 되풀이', '확률이 높은 창 = 후보 상자'],
  },
  {
    type: 'detect_run', category: 'eval', message: '물체 탐지하기 %1', args: [PREVIEW()],
    requires: ['trained'], preview: 'PREVIEW',
    help: '탐지 모델로 시험 사진에서 후보 상자를 모두 찾아요. 아직 정리 전이라 상자가 많고 겹쳐 있어요.',
  },
  {
    type: 'detect_conf', category: 'eval', message: '신뢰도 %1 보다 낮은 상자 지우기 %2',
    args: [{ type: 'field_number', name: 'CONF', value: 0.5, min: 0, max: 1 }, PREVIEW()],
    requires: ['trained'], preview: 'PREVIEW',
    help: '모델이 자신 없어 하는 상자를 지워요. 기준이 높으면 놓치는 물체가, 낮으면 엉뚱한 상자가 늘어요.',
  },
  {
    type: 'detect_nms', category: 'eval', message: '겹친 상자 정리 (NMS) IoU %1 %2',
    args: [{ type: 'field_number', name: 'IOU', value: 0.5, min: 0, max: 1 }, PREVIEW()],
    requires: ['trained'], preview: 'PREVIEW',
    help: '같은 물체에 상자가 여러 개 겹치면 가장 자신 있는 상자만 남겨요. IoU가 기준보다 크게 겹치면 같은 물체로 봐요.',
    inside: ['신뢰도 높은 순으로 줄 세우기', '맨 앞 상자를 남기기', '그 상자와 IoU가 기준보다 큰 상자 지우기', '남은 상자로 되풀이'],
  },
  {
    type: 'eval_iou', category: 'eval', message: 'IoU 보기 (정답 상자와 겹친 정도) %1', args: [PREVIEW()],
    requires: ['trained'], preview: 'PREVIEW',
    help: '찾은 상자와 정답 상자가 얼마나 겹치는지 재요. IoU = 겹친 넓이 ÷ 합친 넓이, 1이면 꼭 맞아요.',
  },
  {
    type: 'eval_detect', category: 'eval', message: '탐지 성적 보기 (정밀도·재현율) %1', args: [PREVIEW()],
    requires: ['trained'], preview: 'PREVIEW',
    help: '정밀도는 찾은 상자 중 맞은 비율, 재현율은 정답 물체 중 찾아낸 비율이에요 (IoU 0.5 이상이면 맞음).',
  },
  {
    type: 'eval_by_length', category: 'eval', message: '거리별 정확도 보기 %1', args: [PREVIEW()],
    requires: ['trained'], preview: 'PREVIEW',
    help: '기억해야 할 글자와 답 사이가 멀수록 정확도가 어떻게 바뀌는지 막대로 보여 줘요. RNN과 LSTM을 번갈아 실행하면 함께 비교돼요.',
  },
  {
    type: 'gen_text', category: 'eval', message: '%1 로 시작해 글자 %2 개 만들기 온도 %3',
    args: [
      { type: 'field_input', name: 'START', text: '가는' },
      { type: 'field_number', name: 'N', value: 20, min: 1, max: 100, precision: 1 },
      { type: 'field_number', name: 'TEMP', value: 1, min: 0.1, max: 3 },
    ],
    requires: ['trained'],
    help: '학습한 모델이 다음 글자를 하나씩 골라 문장을 이어 써요. 온도가 낮으면 무난하게, 높으면 엉뚱하게 골라요.',
  },

  // ---------- 결과 보기 ----------
  { type: 'vis_featuremaps', category: 'vis', message: '특징 맵 보기', requires: ['trained'], help: '시험 그림 한 장이 합성곱·풀링 층을 지나며 어떤 무늬 지도(특징 맵)로 바뀌는지 보여 줘요.' },
  { type: 'vis_filters', category: 'vis', message: '필터 보기', requires: ['trained'], help: '첫 합성곱 층이 학습한 필터(작은 무늬판)를 그림으로 보여 줘요.' },
  { type: 'vis_cards', category: 'vis', message: '그림 카드로 보기 %1', args: [PREVIEW()], preview: 'PREVIEW', requires: ['trained'], help: '시험 예시를 카드로 보여 줘요. 맞힌 카드는 ⭕, 틀린 카드는 ❌ 이고, 몇 개 중 몇 개 맞혔는지 세어 줘요.' },
  { type: 'vis_mistakes', category: 'vis', message: '틀린 그림 보기', requires: ['trained'], help: '시험 데이터에서 모델이 틀린 그림을 정답·예측과 함께 보여 줘요.' },
  { type: 'vis_grad_norms', category: 'vis', message: '층별 기울기 크기 보기', requires: ['model'], help: '학습할 때 층마다 기울기(고칠 양)가 얼마나 큰지 막대로 보여 줘요. 입력 쪽 층의 기울기가 0에 가까우면 그 층은 거의 배우지 못해요.' },
  { type: 'vis_boxes', category: 'vis', message: '상자 그리기', requires: ['trained'], help: '시험 사진 위에 지금까지 찾은 상자(색)와 정답 상자(점선)를 그려요.' },
  { type: 'vis_grid', category: 'vis', message: '격자와 칸별 신뢰도 그리기', requires: ['trained'], help: 'YOLO가 사진을 나눈 격자와 칸마다의 물체 신뢰도를 겹쳐 그려요.' },
  { type: 'vis_live_detect', category: 'vis', message: '웹캠 실시간 탐지', requires: ['trained'], help: '웹캠 화면에서 물체를 계속 찾아 상자를 그려요. 사진은 기기 밖으로 나가지 않아요.' },
  { type: 'vis_hidden', category: 'vis', message: '은닉 상태 펼쳐 보기', requires: ['trained'], help: '글자를 하나씩 읽을 때마다 은닉 상태가 어떻게 바뀌는지 시간 순서로 펼쳐 색 지도로 보여 줘요.' },
  { type: 'vis_gates', category: 'vis', message: '게이트 열어 보기', requires: ['trained'], help: 'LSTM의 입력·망각·출력 게이트가 글자마다 얼마나 열렸는지(0~1) 보여 줘요.' },
  // ---------- 결과 보기 (기존) ----------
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
  { type: 'vis_hill', category: 'vis', message: '오차 언덕 보기', requires: ['model'], help: '기울기를 바꾸면 오차가 어떻게 달라지는지 언덕 그림으로 보여 줘요. 공(지금 모델)은 한 걸음 학습할 때마다 언덕 아래로 굴러가요.' },
  { type: 'vis_network', category: 'vis', message: '신경망 그림 보기', requires: ['model'], help: '층과 뉴런, 가중치를 그림으로 보여 줘요. 선이 굵을수록 가중치가 커요.' },
  { type: 'vis_live', category: 'vis', message: '실시간 예측 막대 보여주기', requires: ['trained'], help: '웹캠 화면을 계속 예측해 분류별 확률을 막대로 보여 줘요.' },
  {
    // 초등 E10: 노이즈를 조금씩 지워 그림이 되는 생각 (개념 시뮬레이션)
    type: 'gen_noise_picture', category: 'model', message: '지지직 그림판 준비하기 %1',
    args: [{ type: 'field_dropdown', name: 'PIC', options: [['집', '집'], ['하트', '하트'], ['별', '별'], ['웃는 얼굴', '웃는 얼굴']] }],
    provides: ['model'],
    help: '지지직한 잡음으로 가득 찬 그림판을 준비해요. 잡음을 조금씩 지우면 숨은 그림이 나타나요.',
  },
  { type: 'gen_clean_step', category: 'train', message: '잡음 조금 지우기 %1', args: [PREVIEW()], preview: 'PREVIEW', requires: ['model'], help: '그림판의 잡음을 한 번 조금 지워요. 되풀이하기 안에 넣으면 여러 번 지워요.' },
  {
    type: 'vis_say', category: 'vis', message: '%1 라고 말하기',
    args: [{ type: 'field_input', name: 'TEXT', text: '안녕!' }],
    help: '결과 패널에 말풍선을 띄워요.',
  },
  // ---------- v0.5 현대·역사 트랙 묶음 A ----------
  {
    type: 'layer_dropout', category: 'model', message: '드롭아웃 %1',
    args: [{"type": "field_number", "name": "RATE", "value": 0.5, "min": 0, "max": 0.9}], requires: ["net"],
    help: '학습할 때마다 이 자리의 뉴런을 정한 비율만큼 무작위로 끕니다. 과적합을 줄이고, 예측할 때는 모든 뉴런을 씁니다. ’신경망 만들기’ 안쪽, 완전연결 층 뒤에 둡니다.',
  },
  {
    type: 'sys_backend', category: 'train', message: '계산 장치 %1 로 바꾸기 %2',
    args: [{"type": "field_dropdown", "name": "DEVICE", "options": [["GPU (WebGL)", "webgl"], ["CPU", "cpu"]]}, PREVIEW()], preview: 'PREVIEW',
    help: '그림 모델을 GPU(WebGL)와 CPU 중 어디서 계산할지 정합니다. 기기가 GPU를 지원하지 않으면 CPU로 계산하고, 실제 쓴 장치를 결과에 표시합니다.',
  },
  {
    type: 'eval_time', category: 'eval', message: '에폭당 걸린 시간 보기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '에폭마다 걸린 시간(ms)과 계산 장치를 표로 보여 줍니다.',
  },
  {
    type: 'data_words', category: 'data', message: '낱말 사전 만들기 최소 %1 번 %2',
    args: [{"type": "field_number", "name": "MIN", "value": 2, "min": 1, "max": 20, "precision": 1}, PREVIEW()], requires: ["data"], provides: ["data"], preview: 'PREVIEW',
    help: '문장을 띄어쓰기로 나눠 낱말 사전을 만듭니다. 정한 횟수보다 적게 나온 낱말은 ’?’로 바꿉니다. 조사는 낱말에 붙은 채로 둡니다.',
  },
  {
    type: 'model_word2vec', category: 'model', message: '낱말 벡터 모델 차원 %1 주변 %2',
    args: [{"type": "field_number", "name": "DIM", "value": 16, "min": 2, "max": 128, "precision": 1}, {"type": "field_number", "name": "WINDOW", "value": 2, "min": 1, "max": 8, "precision": 1}], requires: ["data"], provides: ["model"],
    help: '가운데 낱말로 앞뒤 ’주변’ 칸 안의 낱말을 맞히게 학습해(스킵그램, 부정 표본) 낱말마다 ’차원’ 개 숫자를 얻습니다.',
  },
  {
    type: 'vis_embedding', category: 'vis', message: '낱말 지도 보기', requires: ["trained"],
    help: '낱말 벡터를 2차원으로 줄여(PCA) 지도에 찍습니다. 점 크기는 나온 횟수입니다.',
  },
  {
    type: 'eval_similar', category: 'eval', message: '%1 와 비슷한 낱말 %2 개 %3',
    args: [{"type": "field_input", "name": "WORD", "text": "고양이는"}, {"type": "field_number", "name": "K", "value": 5, "min": 1, "max": 20, "precision": 1}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '코사인 유사도가 가장 큰 낱말을 차례로 보여 줍니다.',
  },
  {
    type: 'eval_pair', category: 'eval', message: '%1 와 %2 비슷한 정도 %3',
    args: [{"type": "field_input", "name": "A", "text": "고양이는"}, {"type": "field_input", "name": "B", "text": "강아지는"}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '두 낱말 벡터의 코사인 유사도(−1~1)를 보여 줍니다. 도전 카드의 pairSimilarity가 이 값입니다.',
  },
  {
    type: 'eval_analogy', category: 'eval', message: '%1 − %2 + %3 %4',
    args: [{"type": "field_input", "name": "A", "text": "공을"}, {"type": "field_input", "name": "B", "text": "찼다."}, {"type": "field_input", "name": "C", "text": "마셨다."}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '벡터 A − B + C와 가장 가까운 낱말을 보여 줍니다(세 낱말 자신은 뺌).',
  },
  {
    type: 'data_date_task', category: 'data', message: '날짜 바꾸기 과제 %1 개 %2',
    args: [{"type": "field_number", "name": "N", "value": 2000, "min": 100, "max": 10000, "precision": 1}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '’2026년 12월 21일’, ’21/12/2026’, ’2026.12.21’ 같은 여러 형식의 날짜를 ’2026-12-21’로 바꾸는 과제를 만듭니다.',
  },
  {
    type: 'model_seq2seq', category: 'model', message: '번역 모델 은닉 %1 어텐션 %2',
    args: [{"type": "field_number", "name": "HIDDEN", "value": 32, "min": 4, "max": 128, "precision": 1}, {"type": "field_dropdown", "name": "ATTN", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["data"], provides: ["model"],
    help: '인코더가 입력을 읽고 디코더가 출력을 한 글자씩 씁니다. 어텐션을 켜면 글자마다 입력의 어디를 볼지 고릅니다.',
  },
  {
    type: 'vis_attention', category: 'vis', message: '어텐션 지도 보기', requires: ["trained"],
    help: '가로는 입력 글자, 세로는 출력 글자인 표에 어텐션 가중치를 색으로 칠합니다.',
  },
  {
    type: 'eval_translate', category: 'eval', message: '%1 바꿔 보기 %2',
    args: [{"type": "field_input", "name": "TEXT", "text": "2026년 12월 21일"}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '직접 넣은 입력을 바꾼 결과와 그때의 어텐션을 보여 줍니다.',
  },
  {
    type: 'model_transformer', category: 'model', message: '트랜스포머 층 %1 헤드 %2 차원 %3 위치 정보 %4',
    args: [{"type": "field_number", "name": "DEPTH", "value": 2, "min": 1, "max": 8, "precision": 1}, {"type": "field_number", "name": "HEADS", "value": 2, "min": 1, "max": 8, "precision": 1}, {"type": "field_number", "name": "DIM", "value": 32, "min": 4, "max": 128, "precision": 1}, {"type": "field_dropdown", "name": "POS", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["data"], provides: ["model"],
    help: '셀프 어텐션과 피드포워드 층을 쌓은 글자 단위 언어 모델(GPT식, 인과 마스크)입니다. 위치 정보를 끄면 순서를 알려 주지 않습니다.',
  },
  {
    type: 'vis_attention_heads', category: 'vis', message: '헤드별 어텐션 보기', requires: ["trained"],
    help: '문장 하나에 대해 층마다, 헤드마다 어텐션 지도를 보여 줍니다.',
  },
  {
    type: 'tok_bpe', category: 'data', message: '가장 흔한 쌍 합치기 %1 번 %2',
    args: [{"type": "field_number", "name": "MERGES", "value": 50, "min": 0, "max": 2000, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '글자에서 시작해 가장 흔한 이웃 토큰 쌍을 하나로 합치는 일을 정한 횟수만큼 반복합니다(낱말 안에서만). 사전 크기와 문장당 평균 토큰 수를 보여 줍니다.',
  },
  {
    type: 'vis_tokens', category: 'vis', message: '%1 토큰으로 보기',
    args: [{"type": "field_input", "name": "TEXT", "text": "아침에 공을 찼다."}], requires: ["data"],
    help: '문장을 지금 사전으로 나눈 토큰을 색 조각으로 보여 줍니다.',
  },
  {
    type: 'exp_scaling', category: 'train', message: '크기 %1 별로 학습해 비교 %2',
    args: [{"type": "field_input", "name": "SIZES", "text": "8,16,32"}, PREVIEW()],
    message1: '%1', args1: [{ type: 'input_statement', name: 'DO' }], requires: ["data"], provides: ["trained"], preview: 'PREVIEW',
    help: '안쪽 모델의 차원을 목록의 크기로 바꿔 가며 같은 조건으로 차례로 학습하고, 크기마다 파라미터 수와 시험 손실을 기록합니다.',
  },
  {
    type: 'vis_scaling', category: 'vis', message: '크기-손실 그래프',
    help: '크기 비교 결과를 두 축 모두 로그인 그래프에 찍고 직선을 맞춰 그립니다.',
  },
  {
    type: 'model_gan', category: 'model', message: 'GAN 생성자 %1 판별자 %2',
    args: [{"type": "field_number", "name": "G", "value": 32, "min": 4, "max": 256, "precision": 1}, {"type": "field_number", "name": "D", "value": 32, "min": 4, "max": 256, "precision": 1}], requires: ["data"], provides: ["model"],
    help: '잡음에서 점을 만드는 생성자와 진짜·가짜를 가리는 판별자를 만듭니다(각각 은닉층 둘, 뉴런 수는 칸의 값).',
  },
  {
    type: 'train_gan', category: 'train', message: '번갈아 학습 %1 번 %2',
    args: [{"type": "field_number", "name": "STEPS", "value": 2000, "min": 10, "max": 20000, "precision": 1}, PREVIEW()], requires: ["model"], provides: ["trained"], preview: 'PREVIEW',
    help: '판별자 한 번, 생성자 한 번을 한 걸음으로 정한 횟수만큼 번갈아 학습합니다.',
  },
  {
    type: 'vis_samples', category: 'vis', message: '생성 결과 보기', requires: ["trained"],
    help: '생성자가 만든 점(또는 그림)을 진짜 데이터와 겹쳐 보여 주고, 찾아간 덩어리 수를 셉니다.',
  },
  {
    type: 'diff_noise', category: 'data', message: '노이즈 더하기 %1 단계 %2',
    args: [{"type": "field_number", "name": "STEPS", "value": 50, "min": 10, "max": 1000, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '정해진 일정표(β 1e-4 → 0.02)로 데이터에 노이즈를 단계마다 더하는 과정을 만듭니다. 슬라이더로 단계별 모습을 봅니다.',
  },
  {
    type: 'model_denoiser', category: 'model', message: '노이즈 예측 모델 뉴런 %1',
    args: [{"type": "field_number", "name": "UNITS", "value": 64, "min": 4, "max": 512, "precision": 1}], requires: ["data"], provides: ["model"],
    help: '노이즈 섞인 점과 단계 번호를 받아 섞인 노이즈를 맞히는 작은 신경망입니다.',
  },
  {
    type: 'diff_sample', category: 'eval', message: '한 단계씩 되돌려 점 %1 개 %2',
    args: [{"type": "field_number", "name": "N", "value": 500, "min": 1, "max": 2000, "precision": 1}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '잡음에서 시작해 예측한 노이즈를 빼는 일을 단계 수만큼 반복해 새 점을 만듭니다.',
  },
  {
    type: 'vis_diffusion', category: 'vis', message: '단계별 점 보기', requires: ["data"],
    help: '노이즈 더하기와 되돌리기 과정을 단계 슬라이더로 보여 줍니다.',
  },

  // ---------- v0.6 현대 트랙 묶음 B ----------
  {
    type: 'model_vit', category: 'model', message: 'ViT 패치 %1 층 %2 헤드 %3 차원 %4 위치 정보 %5',
    args: [{"type": "field_number", "name": "PATCH", "value": 7, "min": 2, "max": 14, "precision": 1}, {"type": "field_number", "name": "DEPTH", "value": 2, "min": 1, "max": 8, "precision": 1}, {"type": "field_number", "name": "HEADS", "value": 2, "min": 1, "max": 8, "precision": 1}, {"type": "field_number", "name": "DIM", "value": 32, "min": 4, "max": 128, "precision": 1}, {"type": "field_dropdown", "name": "POS", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["data"], provides: ["model"],
    help: '그림을 패치로 잘라 토큰처럼 트랜스포머에 넣는 분류 모델입니다. 28×28 그림을 패치 7로 자르면 16개 토큰이 됩니다.',
  },
  {
    type: 'vis_patches', category: 'vis', message: '패치로 자른 모습 보기', requires: ["data"],
    help: '그림 한 장을 패치 격자로 나눠 보여 줍니다.',
  },
  {
    type: 'pretrain_lm', category: 'train', message: '사전학습 %1 %2 에폭 %3',
    args: [{"type": "field_dropdown", "name": "KIND", "options": [["빈칸 맞히기 (BERT)", "mask"], ["다음 글자 맞히기 (GPT)", "next"]]}, {"type": "field_number", "name": "EPOCHS", "value": 5, "min": 1, "max": 50, "precision": 1}, PREVIEW()], requires: ["data"], provides: ["model"], preview: 'PREVIEW',
    help: '이름표 없는 문장으로 작은 트랜스포머를 ’빈칸 맞히기’(BERT식) 또는 ’다음 글자 맞히기’(GPT식)로 먼저 학습합니다.',
  },
  {
    type: 'eval_fill', category: 'eval', message: '%1 빈칸 맞혀 보기 %2',
    args: [{"type": "field_input", "name": "TEXT", "text": "나는 [?] 빵을 먹었다."}, PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '[?] 자리에 모델이 넣을 낱말 상위 5개와 확률을 보여 줍니다.',
  },
  {
    type: 'data_label_task', category: 'data', message: '문장 분류 과제 %1 %2',
    args: [{"type": "field_dropdown", "name": "TASK", "options": [["주어가 동물인 문장", "animal"]]}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '문장마다 이름표를 붙입니다. animal: 주어가 강아지·고양이면 1, 아니면 0.',
  },
  {
    type: 'model_finetune', category: 'model', message: '사전학습 모델에 분류 머리 붙이기 몸통 얼리기 %1',
    args: [{"type": "field_dropdown", "name": "FREEZE", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["model"], provides: ["model"],
    help: '앞에서 사전학습한 모델 위에 작은 분류기를 붙입니다. 얼리기를 켜면 분류기만 학습합니다.',
  },
  {
    type: 'model_vae', category: 'model', message: 'VAE 잠재 차원 %1 뉴런 %2 KL 벌점 %3',
    args: [{"type": "field_number", "name": "LATENT", "value": 2, "min": 1, "max": 32, "precision": 1}, {"type": "field_number", "name": "UNITS", "value": 128, "min": 8, "max": 512, "precision": 1}, {"type": "field_dropdown", "name": "KL", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["data"], provides: ["model"],
    help: '그림을 잠재 공간의 분포로 줄였다가 되살리는 생성 모델입니다. KL 벌점을 끄면 평범한 오토인코더가 됩니다.',
  },
  {
    type: 'vis_recon', category: 'vis', message: '복원 그림 보기', requires: ["trained"],
    help: '원래 그림과 되살린 그림을 나란히 보여 줍니다.',
  },
  {
    type: 'vis_latent', category: 'vis', message: '잠재 지도 보기', requires: ["trained"],
    help: '시험 그림들이 잠재 공간 어디에 놓이는지 2D 지도로 보여 줍니다(색 = 실제 숫자).',
  },
  {
    type: 'gen_from_latent', category: 'eval', message: '잠재 지도에서 점 골라 그리기', requires: ["trained"],
    help: '지도 위를 누르거나 끌면 그 점에서 디코더가 그린 그림을 바로 보여 줍니다.',
  },
  {
    type: 'cond_label', category: 'model', message: '조건 넣기 (숫자 이름표)', requires: ["model"],
    help: '노이즈 예측 모델에 숫자 이름표를 조건으로 함께 넣습니다. 학습 중 10%는 조건을 지워 안내에 씁니다.',
  },
  {
    type: 'diff_sample_cond', category: 'eval', message: '숫자 %1 그리기 안내 강도 %2 그림 %3 장 %4',
    args: [{"type": "field_number", "name": "LABEL", "value": 3, "min": 0, "max": 9, "precision": 1}, {"type": "field_number", "name": "GUIDE", "value": 2, "min": 0, "max": 10}, {"type": "field_number", "name": "N", "value": 16, "min": 1, "max": 64, "precision": 1}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '조건을 주어 그림을 생성합니다. 안내 강도가 클수록 조건을 강하게 따릅니다. 숫자 분류기가 채점한 조건 정확도를 보여 줍니다.',
  },
  {
    type: 'lora_freeze', category: 'train', message: '가중치 얼리기 %1',
    args: [PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '지금 모델의 가중치를 모두 고정합니다. 뒤에 붙인 어댑터만 학습됩니다.',
  },
  {
    type: 'lora_adapter', category: 'model', message: 'LoRA 어댑터 랭크 %1 %2',
    args: [{"type": "field_number", "name": "RANK", "value": 4, "min": 1, "max": 32, "precision": 1}, PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '어텐션 층마다 얇은 두 행렬(랭크 r)을 붙입니다. 처음에는 0이라 원래 모델과 같습니다.',
  },
  {
    type: 'eval_trainable', category: 'eval', message: '학습하는 파라미터 수 보기 %1',
    args: [PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '전체 파라미터, 학습하는 파라미터, 토큰당 활성 파라미터(MoE)를 보여 줍니다.',
  },
  {
    type: 'eval_style', category: 'eval', message: '말투 비율 보기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '생성한 문장 20개 중 ’요.’로 끝나는 비율을 보여 줍니다.',
  },
  {
    type: 'pref_collect', category: 'data', message: '두 답 만들고 %1 번 고르기 방식 %2 %3',
    args: [{"type": "field_number", "name": "N", "value": 16, "min": 2, "max": 64, "precision": 1}, {"type": "field_dropdown", "name": "MODE", "options": [["내가 고르기", "me"], ["자동 (요.로 끝나는 쪽)", "auto"]]}, PREVIEW()], requires: ["model"], provides: ["data"], preview: 'PREVIEW',
    help: '같은 시작으로 문장 두 개를 만들어 보여 주고 더 나은 쪽을 고르게 합니다. auto는 ’존댓말을 좋아하는 가상 평가자’가 고릅니다.',
  },
  {
    type: 'train_dpo', category: 'train', message: '선호 학습 β %1 %2 번 %3',
    args: [{"type": "field_number", "name": "BETA", "value": 0.1, "min": 0.01, "max": 5}, {"type": "field_number", "name": "STEPS", "value": 50, "min": 1, "max": 1000, "precision": 1}, PREVIEW()], requires: ["model"], provides: ["trained"], preview: 'PREVIEW',
    help: '고른 답의 확률은 올리고 버린 답은 내리는 DPO 손실로 학습합니다.',
  },
  {
    type: 'vis_compare', category: 'vis', message: '학습 전후 답 비교', requires: ["trained"],
    help: '같은 시작으로 학습 전 모델과 후 모델의 문장을 나란히 보여 줍니다.',
  },
  {
    type: 'eval_preference', category: 'eval', message: '선호 비율 보기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '새로 만든 문장 중 평가 기준에 맞는 비율을 보여 줍니다.',
  },
  {
    type: 'model_moe', category: 'model', message: '전문가 %1 명 중 %2 명 고르는 트랜스포머 차원 %3',
    args: [{"type": "field_number", "name": "EXPERTS", "value": 4, "min": 1, "max": 16, "precision": 1}, {"type": "field_number", "name": "TOPK", "value": 1, "min": 1, "max": 8, "precision": 1}, {"type": "field_number", "name": "DIM", "value": 32, "min": 4, "max": 128, "precision": 1}], requires: ["data"], provides: ["model"],
    help: '피드포워드 층을 전문가 여러 명으로 나누고 라우터가 토큰마다 일부만 고르는 트랜스포머입니다.',
  },
  {
    type: 'vis_router', category: 'vis', message: '라우터 선택 보기', requires: ["trained"],
    help: '문장의 글자마다 고른 전문가를 색으로 칠하고 전문가별 사용 비율을 보여 줍니다.',
  },
  {
    type: 'data_arith_task', category: 'data', message: '%1 과제 %2 자리 %3',
    args: [{"type": "field_dropdown", "name": "OP", "options": [["덧셈", "add"]]}, {"type": "field_number", "name": "DIGITS", "value": 2, "min": 1, "max": 4, "precision": 1}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '두 수의 덧셈 문제와 답을 만듭니다.',
  },
  {
    type: 'train_mode', category: 'train', message: '학습 방식 %1 %2',
    args: [{"type": "field_dropdown", "name": "MODE", "options": [["바로 답하기", "direct"], ["풀이 쓰고 답하기", "steps"]]}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: 'direct는 문제 뒤에 답만, steps는 자릿수별 풀이를 쓴 뒤 답을 쓰도록 학습 자료를 바꿉니다.',
  },
  {
    type: 'train_rl', category: 'train', message: '정답 확인 보상으로 강화학습 %1 번 %2',
    args: [{"type": "field_number", "name": "STEPS", "value": 200, "min": 10, "max": 5000, "precision": 1}, PREVIEW()], requires: ["model"], provides: ["trained"], preview: 'PREVIEW',
    help: '모델이 쓴 답이 맞으면 보상 1, 틀리면 0을 주고 보상을 키우도록(정책 경사) 학습합니다.',
  },
  {
    type: 'quantize', category: 'train', message: '가중치 %1 비트로 줄이기 %2',
    args: [{"type": "field_number", "name": "BITS", "value": 8, "min": 1, "max": 32, "precision": 1}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '학습한 가중치를 층마다 정한 비트의 정수로 반올림합니다. 정확도와 크기를 다시 잽니다.',
  },
  {
    type: 'eval_size', category: 'eval', message: '모델 크기 보기 %1',
    args: [PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '파라미터 수 × 비트 수로 모델 크기(KB)를 보여 줍니다.',
  },
  {
    type: 'aug_pair', category: 'data', message: '같은 그림 두 변형 만들기 밀기 %1 노이즈 %2 %3',
    args: [{"type": "field_number", "name": "SHIFT", "value": 3, "min": 0, "max": 8, "precision": 1}, {"type": "field_number", "name": "NOISE", "value": 0.2, "min": 0, "max": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '그림마다 무작위로 밀고 노이즈를 더한 두 변형을 만듭니다(이름표는 쓰지 않음).',
  },
  {
    type: 'model_contrastive', category: 'model', message: '대조 학습 모델 표현 %1 차원',
    args: [{"type": "field_number", "name": "DIM", "value": 16, "min": 2, "max": 128, "precision": 1}], requires: ["data"], provides: ["model"],
    help: '같은 그림의 두 변형은 가깝게, 다른 그림은 멀게 표현하도록 학습하는 작은 합성곱 망입니다.',
  },
  {
    type: 'eval_linear_probe', category: 'eval', message: '정답 %1 개로 분류기 붙여 보기 %2',
    args: [{"type": "field_number", "name": "N", "value": 100, "min": 10, "max": 5000, "precision": 1}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '표현은 얼리고 이름표 N개로 작은 분류기만 학습해 시험 정확도를 보여 줍니다.',
  },

  // ---------- 4·5단원: 책임 있는 AI, 강화학습 ----------
  {
    type: 'data_drop_feature', category: 'data', message: '특징 %1 빼기 %2',
    args: [{"type": "field_input", "name": "FEATURE", "text": "지역"}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '고른 특징(열)을 데이터에서 지워요. 민감한 특징을 빼면 편향이 사라질까요?',
  },
  {
    type: 'data_rebalance', category: 'data', message: '%1 집단 비율을 훈련 데이터의 %2 % 로 맞추기 %3',
    args: [{"type": "field_input", "name": "GROUP", "text": "지역"}, {"type": "field_number", "name": "RATIO", "value": 30, "min": 5, "max": 95, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '적은 집단의 예를 복제해 훈련 데이터에서 그 집단이 차지하는 비율을 맞춰요.',
  },
  {
    type: 'eval_group', category: 'eval', message: '%1 집단별 정확도 %2',
    args: [{"type": "field_input", "name": "GROUP", "text": "지역"}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '집단마다 따로 정확도를 재고 가장 높은 집단과 가장 낮은 집단의 차이를 보여 줘요.',
  },
  {
    type: 'vis_group_counts', category: 'vis', message: '%1 집단별 개수 보기',
    args: [{"type": "field_input", "name": "GROUP", "text": "지역"}], requires: ["data"],
    help: '집단마다 몇 명이 있고 정답 비율이 어떤지 막대로 보여 줘요.',
  },
  {
    type: 'attack_fgsm', category: 'eval', message: '작은 노이즈로 공격하기 세기 %1 %2',
    args: [{"type": "field_number", "name": "EPS", "value": 0.1, "min": 0, "max": 1}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '정답에서 멀어지는 쪽(기울기 부호)으로 픽셀을 조금씩 바꿔 시험 그림을 공격해요(FGSM).',
  },
  {
    type: 'vis_adversarial', category: 'vis', message: '공격 그림 비교 보기', requires: ["trained"],
    help: '원래 그림, 더한 노이즈, 공격한 그림과 모델의 답을 나란히 보여 줘요.',
  },
  {
    type: 'train_adversarial', category: 'train', message: '공격 그림도 섞어 학습 세기 %1 %2',
    args: [{"type": "field_number", "name": "EPS", "value": 0.1, "min": 0, "max": 1}, PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '학습할 때마다 공격한 그림을 만들어 함께 배워요(적대적 학습). 다음 학습 블록에 적용돼요.',
  },
  {
    type: 'eval_importance', category: 'eval', message: '특징 중요도 보기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '특징 하나를 섞어 버렸을 때 정확도가 얼마나 떨어지는지로 중요도를 재요(순열 중요도).',
  },
  {
    type: 'vis_saliency', category: 'vis', message: '주목한 곳 보기', requires: ["trained"],
    help: '그림의 어느 픽셀이 답에 크게 영향을 주는지 밝기로 보여 줘요(기울기 강조 지도).',
  },
  {
    type: 'data_watermark', category: 'data', message: '숫자 %1 그림에 점 찍기 %2 % %3',
    args: [{"type": "field_dropdown", "name": "CLASS", "options": [["0", "0"], ["1", "1"], ["2", "2"], ["3", "3"], ["4", "4"], ["5", "5"], ["6", "6"], ["7", "7"], ["8", "8"], ["9", "9"]]}, {"type": "field_number", "name": "RATIO", "value": 100, "min": 0, "max": 100, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '한 숫자의 훈련 그림 구석에 작은 점을 찍어요. 모델이 숫자 대신 점을 보고 배우는지 확인해요.',
  },
  {
    type: 'data_clients', category: 'data', message: '데이터를 반 %1 개로 나누기 %2 %3',
    args: [{"type": "field_number", "name": "N", "value": 5, "min": 2, "max": 20, "precision": 1}, {"type": "field_dropdown", "name": "MODE", "options": [["고르게", "iid"], ["반마다 다른 숫자", "byclass"]]}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '훈련 데이터를 여러 반(기기)으로 나눠요. 데이터는 각자 가지고 모델만 모아요.',
  },
  {
    type: 'train_federated', category: 'train', message: '연합학습 %1 라운드 반마다 %2 에폭 %3',
    args: [{"type": "field_number", "name": "ROUNDS", "value": 10, "min": 1, "max": 100, "precision": 1}, {"type": "field_number", "name": "EPOCHS", "value": 1, "min": 1, "max": 20, "precision": 1}, PREVIEW()], requires: ["model"], provides: ["trained"], preview: 'PREVIEW',
    help: '반마다 자기 데이터로 학습하고 모델 가중치만 평균 내는 일을 라운드마다 되풀이해요.',
  },
  {
    type: 'train_dp', category: 'train', message: '개인정보 보호 학습 노이즈 %1 자르기 %2 %3',
    args: [{"type": "field_number", "name": "NOISE", "value": 1, "min": 0, "max": 10}, {"type": "field_number", "name": "CLIP", "value": 1, "min": 0.01, "max": 10}, PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '학생 한 명이 결과에 주는 영향을 줄이려고 기울기를 자르고 노이즈를 더해요(차분 프라이버시). 다음 학습 블록에 적용돼요.',
  },
  {
    type: 'vis_clients', category: 'vis', message: '반별 모델 보기', requires: ["trained"],
    help: '반마다 따로 배운 모델과 합친 모델의 정확도를 라운드별로 보여 줘요.',
  },
  {
    type: 'env_bandit', category: 'data', message: '슬롯머신 %1 대 %2',
    args: [{"type": "field_number", "name": "ARMS", "value": 5, "min": 2, "max": 10, "precision": 1}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '당기면 확률에 따라 1점을 주는 슬롯머신들이에요. 어느 머신이 가장 좋은지는 해 봐야 알아요.',
  },
  {
    type: 'agent_epsilon', category: 'model', message: '입실론 탐욕 에이전트 탐험 %1 처음 기대 %2',
    args: [{"type": "field_number", "name": "EPS", "value": 0.1, "min": 0, "max": 1}, {"type": "field_number", "name": "INIT", "value": 0, "min": 0, "max": 5}], requires: ["data"], provides: ["model"],
    help: '대부분은 지금까지 가장 좋았던 머신을 고르고, 탐험 비율만큼은 아무거나 골라 봐요.',
  },
  {
    type: 'run_steps', category: 'train', message: '%1 번 해 보기 %2',
    args: [{"type": "field_number", "name": "STEPS", "value": 500, "min": 1, "max": 10000, "precision": 1}, PREVIEW()], requires: ["model"], provides: ["trained"], preview: 'PREVIEW',
    help: '에이전트가 정한 횟수만큼 행동하고 보상을 받아요.',
  },
  {
    type: 'vis_rewards', category: 'vis', message: '보상 곡선 보기', requires: ["trained"],
    help: '지금까지 받은 보상의 합과 평균이 어떻게 늘어나는지 보여 줘요.',
  },
  {
    type: 'vis_values', category: 'vis', message: '에이전트의 기대값 보기', requires: ["trained"],
    help: '에이전트가 머신(또는 칸)마다 얼마를 기대하는지 막대로 보여 줘요.',
  },
  {
    type: 'env_grid', category: 'data', message: '미로 %1 한 걸음 %2 출구 %3 동전 %4 %5',
    args: [{"type": "field_dropdown", "name": "MAP", "options": [["7×7 미로", "maze7"], ["동전 미로", "coin5"]]}, {"type": "field_number", "name": "STEP", "value": -0.01, "min": -1, "max": 0}, {"type": "field_number", "name": "GOAL", "value": 1, "min": 0, "max": 100}, {"type": "field_number", "name": "COIN", "value": 0, "min": 0, "max": 10}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '격자 미로예요. 한 걸음마다, 출구에 닿을 때, 동전 칸을 밟을 때 받을 보상을 정해요.',
  },
  {
    type: 'agent_q', category: 'model', message: 'Q-러닝 에이전트 학습률 %1 할인 %2 탐험 %3',
    args: [{"type": "field_number", "name": "ALPHA", "value": 0.5, "min": 0, "max": 1}, {"type": "field_number", "name": "GAMMA", "value": 0.9, "min": 0, "max": 1}, {"type": "field_number", "name": "EPS", "value": 0.1, "min": 0, "max": 1}], requires: ["data"], provides: ["model"],
    help: '칸과 행동마다 앞으로 받을 보상(Q-값)을 표에 적어 가며 배워요.',
  },
  {
    type: 'train_episodes', category: 'train', message: '%1 판 학습 %2',
    args: [{"type": "field_number", "name": "EPISODES", "value": 50, "min": 1, "max": 5000, "precision": 1}, PREVIEW()], requires: ["model"], provides: ["trained"], preview: 'PREVIEW',
    help: '처음 칸에서 출발해 끝날 때까지를 한 판으로 정한 판 수만큼 연습해요.',
  },
  {
    type: 'vis_qtable', category: 'vis', message: 'Q-값 지도 보기', requires: ["trained"],
    help: '칸마다 가장 큰 Q-값을 색으로, 고를 방향을 화살표로 보여 줘요.',
  },
  {
    type: 'vis_episode', category: 'vis', message: '한 판 다시 보기', requires: ["trained"],
    help: '배운 정책으로 한 판을 움직이며 재생해요.',
  },
  {
    type: 'eval_policy', category: 'eval', message: '정책 시험하기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '탐험 없이 배운 대로만 움직여 성공했는지, 몇 걸음 걸렸는지 재요.',
  },
  {
    type: 'env_cartpole', category: 'data', message: '막대 세우기 %1',
    args: [PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '수레를 좌우로 밀어 막대가 넘어지지 않게 해요. 버틴 걸음마다 1점, 최대 200점이에요.',
  },
  {
    type: 'agent_policy', category: 'model', message: '정책 신경망 뉴런 %1',
    args: [{"type": "field_number", "name": "UNITS", "value": 16, "min": 2, "max": 128, "precision": 1}], requires: ["data"], provides: ["model"],
    help: '상태를 보고 왼쪽·오른쪽을 고를 확률을 내는 작은 신경망이에요.',
  },
  {
    type: 'train_policy_gradient', category: 'train', message: '정책 경사 %1 판 학습률 %2 기준선 %3 %4',
    args: [{"type": "field_number", "name": "EPISODES", "value": 300, "min": 1, "max": 5000, "precision": 1}, {"type": "field_number", "name": "LR", "value": 0.01, "min": 0.0001, "max": 1}, {"type": "field_dropdown", "name": "BASELINE", "options": [["켬", "on"], ["끔", "off"]]}, PREVIEW()], requires: ["model"], provides: ["trained"], preview: 'PREVIEW',
    help: '점수가 좋았던 판의 행동 확률은 올리고 나빴던 판은 내려요(REINFORCE). 기준선은 평균 점수를 빼서 흔들림을 줄여요.',
  },
  {
    type: 'vis_returns', category: 'vis', message: '판별 점수 보기', requires: ["trained"],
    help: '판마다 버틴 걸음(점수)과 그 이동 평균을 보여 줘요.',
  },
  {
    type: 'env_tictactoe', category: 'data', message: '틱택토 %1',
    args: [PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '3×3 판에서 가로·세로·대각선 한 줄을 먼저 채우면 이겨요.',
  },
  {
    type: 'agent_value', category: 'model', message: '상태 가치 에이전트 학습률 %1 탐험 %2',
    args: [{"type": "field_number", "name": "ALPHA", "value": 0.3, "min": 0, "max": 1}, {"type": "field_number", "name": "EPS", "value": 0.2, "min": 0, "max": 1}], requires: ["data"], provides: ["model"],
    help: '판 모양마다 이길 가능성(가치)을 적어 두고 가치가 가장 큰 수를 둬요.',
  },
  {
    type: 'train_selfplay', category: 'train', message: '자기 자신과 %1 판 두기 %2',
    args: [{"type": "field_number", "name": "GAMES", "value": 5000, "min": 1, "max": 50000, "precision": 1}, PREVIEW()], requires: ["model"], provides: ["trained"], preview: 'PREVIEW',
    help: '에이전트가 양쪽을 모두 두며 배워요.',
  },
  {
    type: 'eval_vs', category: 'eval', message: '%1 상대와 %2 으로 %3 판 겨루기 %4',
    args: [{"type": "field_dropdown", "name": "OPP", "options": [["무작위", "random"]]}, {"type": "field_dropdown", "name": "SIDE", "options": [["선공", "first"], ["후공", "second"]]}, {"type": "field_number", "name": "GAMES", "value": 1000, "min": 1, "max": 10000, "precision": 1}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '정한 상대와 겨뤄 이긴·진·비긴 비율을 재요.',
  },
  {
    type: 'play_human', category: 'vis', message: '나와 한 판 두기', requires: ["trained"],
    help: '결과 칸의 판에서 직접 에이전트와 둬 봐요.',
  },
  // ---------- 6·9단원: 시계열, 프로젝트 (H8, H14 포함) ----------
  {
    type: 'data_timeseries', category: 'data', message: '시계열 데이터 %1 %2',
    args: [{"type": "field_dropdown", "name": "NAME", "options": [["매점 하루 판매량 (2년)", "canteen"], ["교실 온도 센서 (시간별)", "sensor"]]}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '시간 순서대로 쌓인 값을 불러와요.',
  },
  {
    type: 'vis_series', category: 'vis', message: '시계열 그래프 보기', requires: ["data"],
    help: '시간에 따라 값이 어떻게 변하는지 선 그래프로 보여 줘요.',
  },
  {
    type: 'ts_split', category: 'data', message: '앞 %1 % 로 학습, 뒤로 시험 %2',
    args: [{"type": "field_number", "name": "RATIO", "value": 80, "min": 10, "max": 95, "precision": 1}, PREVIEW()], requires: ["data"], provides: ["split"], preview: 'PREVIEW',
    help: '시계열은 섞지 않고 시간 순서대로 앞부분으로 배우고 뒷부분으로 시험해요.',
  },
  {
    type: 'ts_window', category: 'data', message: '창 크기 %1 로 자르기 %2',
    args: [{"type": "field_number", "name": "SIZE", "value": 7, "min": 1, "max": 365, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '지난 몇 칸을 입력으로, 다음 칸을 정답으로 하는 예제로 잘라요.',
  },
  {
    type: 'ts_baseline', category: 'model', message: '기준선 예측 %1 K %2 %3',
    args: [{"type": "field_dropdown", "name": "KIND", "options": [["전체 평균", "mean"], ["어제 값", "last"], ["최근 K일 평균", "moving"], ["K일 전 같은 날", "seasonal"]]}, {"type": "field_number", "name": "K", "value": 7, "min": 1, "max": 365, "precision": 1}, PREVIEW()], requires: ["data"], provides: ["trained"], preview: 'PREVIEW',
    help: '학습 없이 정한 규칙으로 예측해요. 모델이 이것보다 나아야 의미가 있어요.',
  },
  {
    type: 'eval_forecast', category: 'eval', message: '예측 오차 재기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '시험 기간의 평균 절대 오차(MAE)를 재요.',
  },
  {
    type: 'vis_forecast', category: 'vis', message: '예측 그래프 보기', requires: ["trained"],
    help: '실제 값과 예측, 예측 구간 띠를 함께 그려요.',
  },
  {
    type: 'model_ar', category: 'model', message: '자기회귀 모델 지난 %1 일 달력 %2',
    args: [{"type": "field_number", "name": "LAGS", "value": 14, "min": 1, "max": 90, "precision": 1}, {"type": "field_dropdown", "name": "CAL", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["data"], provides: ["model"],
    help: '지난 며칠의 값(과 요일·방학)으로 다음 날을 맞히는 직선 모델이에요.',
  },
  {
    type: 'vis_weights', category: 'vis', message: '가중치 보기', requires: ["trained"],
    help: '모델이 지난 며칠과 달력 정보에 준 무게를 막대로 보여 줘요.',
  },
  {
    type: 'ts_interval', category: 'eval', message: '예측 구간 %1 % %2',
    args: [{"type": "field_number", "name": "LEVEL", "value": 80, "min": 50, "max": 99, "precision": 1}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '훈련 오차로 예측값 위아래에 띠를 그려요. 실제 값이 띠 안에 드는 비율을 재요.',
  },
  {
    type: 'model_forecast_rnn', category: 'model', message: '%1 예측 모델 은닉 %2 창 %3 일 앞 %4 일',
    args: [{"type": "field_dropdown", "name": "CELL", "options": [["LSTM", "lstm"], ["RNN", "rnn"]]}, {"type": "field_number", "name": "HIDDEN", "value": 16, "min": 1, "max": 256, "precision": 1}, {"type": "field_number", "name": "LAGS", "value": 28, "min": 2, "max": 120, "precision": 1}, {"type": "field_number", "name": "HORIZON", "value": 7, "min": 1, "max": 30, "precision": 1}], requires: ["data"], provides: ["model"],
    help: '지난 창의 값을 순서대로 읽고 앞으로 며칠을 한꺼번에 예측해요.',
  },
  {
    type: 'vis_horizon_error', category: 'vis', message: '며칠 뒤까지 오차 보기', requires: ["trained"],
    help: '1일 뒤, 2일 뒤 … 예측 거리마다 평균 오차를 막대로 보여 줘요.',
  },
  {
    type: 'anomaly_zscore', category: 'eval', message: 'z-점수로 이상 찾기 창 %1 기준 %2 비교 %3 %4',
    args: [{"type": "field_number", "name": "WINDOW", "value": 72, "min": 2, "max": 1000, "precision": 1}, {"type": "field_number", "name": "TH", "value": 3, "min": 0.5, "max": 10}, {"type": "field_dropdown", "name": "MODE", "options": [["같은 시각끼리", "sameHour"], ["바로 앞 창", "window"], ["값이 멈춘 구간", "stuck"]]}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '평소에서 얼마나 벗어났는지(표준편차 몇 배인지)로 이상한 점을 골라요. 값이 멈춘 구간은 같은 값이 기준 번 이상 이어지면 이상으로 봐요. 이상 찾기 블록을 여러 개 놓으면 결과를 합쳐요.',
  },
  {
    type: 'anomaly_autoencoder', category: 'eval', message: '오토인코더로 이상 찾기 창 %1 상위 %2 % %3',
    args: [{"type": "field_number", "name": "WINDOW", "value": 24, "min": 2, "max": 200, "precision": 1}, {"type": "field_number", "name": "TOP", "value": 2, "min": 0.1, "max": 50}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '평소 모양을 압축했다 되살리게 배우고, 잘 되살리지 못하는 구간을 이상으로 봐요.',
  },
  {
    type: 'eval_anomaly', category: 'eval', message: '이상 찾기 채점 %1',
    args: [PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '찾은 이상과 정답 이상을 비교해 정밀도·재현율을 재요.',
  },
  {
    type: 'vis_anomaly', category: 'vis', message: '이상한 점 표시 보기', requires: ["data"],
    help: '그래프 위에 찾은 이상(빨강)과 놓친 이상(빈 원)을 표시해요.',
  },
  {
    type: 'plan_problem', category: 'flow', message: '문제 %1 쓰는 사람 %2 기준 %3 목표 %4',
    args: [{"type": "field_input", "name": "PROBLEM", "text": "풀고 싶은 문제"}, {"type": "field_input", "name": "USER", "text": "누가 쓰나요"}, {"type": "field_dropdown", "name": "METRIC", "options": [["재현율", "recall"], ["정밀도", "precision"], ["F1", "f1"], ["정확도", "accuracy"], ["평균 절대 오차", "mae"]]}, {"type": "field_number", "name": "TARGET", "value": 0.7, "min": 0, "max": 1000}],
    help: '만들기 전에 문제, 쓰는 사람, 무엇으로 평가할지와 목표를 적어요. 보고서 첫 장에 들어가요.',
  },
  {
    type: 'model_dummy', category: 'model', message: '늘 %1 로 답하는 모델',
    args: [{"type": "field_input", "name": "CLASS", "text": "mean"}], requires: ["data"], provides: ["model"],
    help: '입력을 보지 않고 늘 같은 답을 내요(평균, 또는 한 클래스). 진짜 모델이 넘어야 할 바닥이에요.',
  },
  {
    type: 'eval_metrics', category: 'eval', message: '정밀도·재현율·F1 보기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '양성 클래스 기준으로 정밀도, 재현율, F1을 재요.',
  },
  {
    type: 'data_weight', category: 'data', message: '%1 예를 %2 배로 늘리기 %3',
    args: [{"type": "field_input", "name": "CLASS", "text": "병듦"}, {"type": "field_number", "name": "TIMES", "value": 3, "min": 1, "max": 20, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '훈련 데이터에서 그 클래스 예를 여러 번 복사해 모델이 더 신경 쓰게 해요.',
  },
  {
    type: 'eval_cv', category: 'eval', message: '%1 겹 교차검증 %2',
    args: [{"type": "field_number", "name": "FOLDS", "value": 5, "min": 2, "max": 20, "precision": 1}, PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '데이터를 k조각으로 나눠 한 조각씩 돌아가며 시험해 평균과 흔들림을 재요.',
  },
  {
    type: 'flow_seeds', category: 'flow', message: '섞는 순서 %1 가지로 반복',
    args: [{"type": "field_number", "name": "N", "value": 3, "min": 1, "max": 20, "precision": 1}],
    message1: '%1', args1: [{ type: 'input_statement', name: 'DO' }],
    help: '안쪽 블록을 섞는 시드만 바꿔 여러 번 해요. 결과가 우연인지 확인해요.',
  },
  {
    type: 'exp_record', category: 'eval', message: '결과 표에 %1 로 적기 %2',
    args: [{"type": "field_input", "name": "NAME", "text": "실험 1"}, PREVIEW()], preview: 'PREVIEW',
    help: '바로 앞 교차검증 결과를 결과 표에 한 줄로 적어요. 같은 이름은 평균을 내요.',
  },
  {
    type: 'vis_results_table', category: 'vis', message: '결과 표 보기',
    help: '적어 둔 실험 결과를 평균이 높은 순서로 보여 줘요.',
  },
  {
    type: 'eval_regression', category: 'eval', message: '회귀 오차 보기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '평균 절대 오차(MAE)와 RMSE를 재요.',
  },
  {
    type: 'export_report', category: 'eval', message: '보고서 내보내기 %1',
    args: [{"type": "field_dropdown", "name": "FORMAT", "options": [["HTML", "html"], ["PDF", "pdf"]]}],
    help: '문제 정의, 결과 표, 평가, 안내 문구를 묶어 보고서 파일로 내보내요.',
  },
  {
    type: 'demo_mode', category: 'vis', message: '데모 화면 열기', requires: ["trained"],
    help: '작업대를 숨기고 입력 칸과 예측만 보이는 발표용 화면을 열어요.',
  },
  {
    type: 'demo_note', category: 'vis', message: '데모 안내 문구 %1',
    args: [{"type": "field_input", "name": "TEXT", "text": "이 모델은 이런 경우에 틀릴 수 있어요."}],
    help: '데모 화면 아래에 쓰는 사람에게 알릴 주의 문구를 적어요.',
  },
  {
    type: 'view_code', category: 'vis', message: '텍스트 코드 보기',
    help: '블록 흐름을 파이썬과 비슷한 코드로 보여 줘요.',
  },
  {
    type: 'data_draw', category: 'data', message: '그림판에 그리기', provides: ["data"],
    help: '28×28 그림판에 직접 그린 그림을 데이터로 써요.',
  },
  {
    type: 'filter_edit', category: 'model', message: '필터 %1 %2 %3 / %4 %5 %6 / %7 %8 %9',
    args: [{"type": "field_number", "name": "W1", "value": 0, "min": -9, "max": 9}, {"type": "field_number", "name": "W2", "value": 0, "min": -9, "max": 9}, {"type": "field_number", "name": "W3", "value": 0, "min": -9, "max": 9}, {"type": "field_number", "name": "W4", "value": 0, "min": -9, "max": 9}, {"type": "field_number", "name": "W5", "value": 0, "min": -9, "max": 9}, {"type": "field_number", "name": "W6", "value": 0, "min": -9, "max": 9}, {"type": "field_number", "name": "W7", "value": 0, "min": -9, "max": 9}, {"type": "field_number", "name": "W8", "value": 0, "min": -9, "max": 9}, {"type": "field_number", "name": "W9", "value": 0, "min": -9, "max": 9}], requires: ["data"],
    help: '3×3 필터 숫자를 직접 정해요. 왼쪽 위부터 줄 순서예요.',
  },
  {
    type: 'vis_filter_result', category: 'vis', message: '필터 결과 보기', requires: ["data"],
    help: '필터를 그림 위로 밀며 곱해 더한 결과를 음수 파랑, 양수 빨강으로 보여 줘요.',
  },
  {
    type: 'flow_range', category: 'flow', message: '%1 를 %2 부터 %3 까지 바꾸며 반복',
    args: [{"type": "field_input", "name": "VAR", "text": "K"}, {"type": "field_number", "name": "FROM", "value": 1, "min": -1000, "max": 1000}, {"type": "field_number", "name": "TO", "value": 15, "min": -1000, "max": 1000}],
    message1: '%1', args1: [{ type: 'input_statement', name: 'DO' }],
    help: '안쪽 블록에서 이름이 같은 칸(예: K)을 하나씩 바꿔 가며 되풀이해요.',
  },
  // ---------- 7·8단원: 추천, 데이터·라벨 ----------
  {
    type: 'data_ratings', category: 'data', message: '별점 데이터 %1 %2',
    args: [{"type": "field_dropdown", "name": "NAME", "options": [["도서관 책 별점 (90명 × 42권)", "books"]]}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '학생 × 책 별점표를 불러와요. 대부분 빈칸이에요(안 읽은 책).',
  },
  {
    type: 'vis_ratings', category: 'vis', message: '별점표 보기', requires: ["data"],
    help: '별점 행렬을 색 칸으로 보여 줘요. 빈칸은 회색이에요.',
  },
  {
    type: 'ratings_split', category: 'data', message: '별점 %1 % 학습 %2',
    args: [{"type": "field_number", "name": "RATIO", "value": 80, "min": 10, "max": 95, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '있는 별점 칸 중 일부를 숨겨 시험으로 써요.',
  },
  {
    type: 'data_new_items', category: 'data', message: '새 책 %1 권 넣기 %2',
    args: [{"type": "field_number", "name": "N", "value": 6, "min": 1, "max": 6, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '장르마다 책 한 권의 학습 별점을 모두 지워 ‘아무도 안 읽은 새 책’을 만들어요. 채점 RMSE는 새 책 칸으로만 재요.',
  },
  {
    type: 'rec_popular', category: 'model', message: '인기 책 추천', requires: ["data"], provides: ["model", "trained"],
    help: '책마다 평균 별점으로 예측해서 모두에게 비슷한 목록을 권해요.',
  },
  {
    type: 'rec_user_cf', category: 'model', message: '비슷한 친구 %1 명으로 추천',
    args: [{"type": "field_number", "name": "K", "value": 10, "min": 1, "max": 89, "precision": 1}], requires: ["data"], provides: ["model", "trained"],
    help: '별점이 비슷한 학생 K명의 별점을 유사도로 가중 평균해 예측해요(사용자 기반 협업 필터링).',
  },
  {
    type: 'rec_content', category: 'model', message: '장르 취향으로 추천', requires: ["data"], provides: ["model", "trained"],
    help: '학생이 장르마다 평소보다 얼마나 좋게 봤는지로 예측해요(콘텐츠 기반). 새 책도 예측할 수 있어요.',
  },
  {
    type: 'rec_mf', category: 'model', message: '행렬 분해 차원 %1 에폭 %2 학습률 %3 규제 %4 %5',
    args: [{"type": "field_number", "name": "DIM", "value": 4, "min": 1, "max": 32, "precision": 1}, {"type": "field_number", "name": "EPOCHS", "value": 30, "min": 1, "max": 300, "precision": 1}, {"type": "field_number", "name": "LR", "value": 0.02, "min": 0.0001, "max": 1}, {"type": "field_number", "name": "REG", "value": 0.05, "min": 0, "max": 1}, PREVIEW()], requires: ["data"], provides: ["model", "trained"], preview: 'PREVIEW',
    help: '학생과 책을 짧은 벡터로 나타내고, 두 벡터의 내적이 별점이 되도록 경사하강법으로 배워요.',
  },
  {
    type: 'rec_rerank', category: 'model', message: '다양성 재정렬 λ %1',
    args: [{"type": "field_number", "name": "LAMBDA", "value": 0.5, "min": 0, "max": 5}], requires: ["model"],
    help: '추천 5권을 고를 때 이미 고른 책과 장르가 같으면 점수에서 λ × (같은 장르 수)를 빼요.',
  },
  {
    type: 'eval_rec', category: 'eval', message: '추천 채점 %1',
    args: [PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '숨긴 별점 RMSE, 좋아한 책이 상위 5권에 든 비율(hitAt5), 장르 수, 추천된 책 비율을 재요.',
  },
  {
    type: 'vis_neighbors', category: 'vis', message: '%1 번 학생의 이웃 보기',
    args: [{"type": "field_number", "name": "USER", "value": 1, "min": 1, "max": 90, "precision": 1}], requires: ["model"],
    help: '고른 학생과 가장 비슷한 학생들과 유사도, 그들이 좋아한 장르를 보여 줘요.',
  },
  {
    type: 'vis_recommend', category: 'vis', message: '%1 번 학생 추천 목록',
    args: [{"type": "field_number", "name": "USER", "value": 1, "min": 1, "max": 90, "precision": 1}], requires: ["model"],
    help: '고른 학생에게 추천한 5권과 예측 별점, 장르를 보여 줘요.',
  },
  {
    type: 'vis_profile', category: 'vis', message: '%1 번 학생 취향 보기',
    args: [{"type": "field_number", "name": "USER", "value": 1, "min": 1, "max": 90, "precision": 1}], requires: ["data"],
    help: '학생이 장르마다 평소보다 얼마나 높게(낮게) 별점을 줬는지 막대로 보여 줘요.',
  },
  {
    type: 'vis_item_embedding', category: 'vis', message: '책 임베딩 보기', requires: ["trained"],
    help: '행렬 분해로 배운 책 벡터를 2차원 점으로, 장르별 색으로 그려요.',
  },
  {
    type: 'vis_rec_coverage', category: 'vis', message: '추천된 책 분포', requires: ["model"],
    help: '책마다 몇 명에게 추천됐는지 막대로 보여 줘요.',
  },
  {
    type: 'data_labels', category: 'data', message: '라벨러 데이터 %1 %2',
    args: [{"type": "field_dropdown", "name": "NAME", "options": [["세 사람이 붙인 과일 라벨", "fruit_labels"]]}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '같은 과일 150개에 세 사람(가·나·다)이 붙인 라벨을 불러와요.',
  },
  {
    type: 'vis_label_compare', category: 'vis', message: '라벨 비교표', requires: ["data"],
    help: '줄마다 세 사람의 라벨을 나란히 보여 주고 서로 다른 줄을 표시해요. 직접 라벨을 붙여 볼 수도 있어요.',
  },
  {
    type: 'eval_agreement', category: 'eval', message: '%1 와 %2 일치도 %3',
    args: [{"type": "field_dropdown", "name": "A", "options": [["가", "가"], ["나", "나"], ["다", "다"], ["나 (직접)", "나(직접)"]]}, {"type": "field_dropdown", "name": "B", "options": [["나", "나"], ["가", "가"], ["다", "다"], ["나 (직접)", "나(직접)"]]}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '두 사람이 같은 라벨을 붙인 비율과 코헨 카파(우연히 같을 확률을 뺀 일치도)를 재요.',
  },
  {
    type: 'label_vote', category: 'data', message: '다수결로 합치기 %1',
    args: [PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '세 사람 중 두 사람 이상이 붙인 라벨로 ‘다수결’ 라벨을 만들어요.',
  },
  {
    type: 'label_use', category: 'data', message: '%1 라벨 쓰기 %2',
    args: [{"type": "field_dropdown", "name": "WHO", "options": [["가", "가"], ["나", "나"], ["다", "다"], ["다수결", "다수결"], ["진짜", "진짜"], ["나 (직접)", "나(직접)"]]}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '학습에 쓸 라벨을 골라요. 시험 채점은 언제나 진짜 라벨로 해요.',
  },
  {
    type: 'vis_issues', category: 'vis', message: '문제 찾기 %1',
    args: [PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '중복 줄, 빈칸, 단위가 의심되는 값, 클래스 목록에 없는 라벨을 찾아 개수와 줄을 보여 줘요.',
  },
  {
    type: 'clean_duplicates', category: 'data', message: '중복 지우기 %1',
    args: [PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '모든 칸이 같은 줄을 하나만 남겨요.',
  },
  {
    type: 'clean_missing', category: 'data', message: '빈칸 %1 %2',
    args: [{"type": "field_dropdown", "name": "MODE", "options": [["평균으로 채우기", "mean"], ["0으로 채우기", "zero"], ["줄 지우기", "drop"]]}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '빈칸이 있는 줄을 지우거나, 그 열의 평균이나 0으로 채워요.',
  },
  {
    type: 'clean_units', category: 'data', message: '%1 가 %2 보다 작으면 %3 배 %4',
    args: [{"type": "field_input", "name": "FEATURE", "text": "무게(g)"}, {"type": "field_number", "name": "BELOW", "value": 5, "min": -100000, "max": 100000}, {"type": "field_number", "name": "TIMES", "value": 1000, "min": -100000, "max": 100000}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '규칙에 맞는 값의 단위를 고쳐요. 규칙은 데이터를 보고 세워요.',
  },
  {
    type: 'clean_labels', category: 'data', message: '라벨 오타 고치기 %1',
    args: [PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '앞뒤 공백을 지우고, 클래스 이름과 한 글자만 다른 라벨을 그 클래스로 고쳐요.',
  },
  {
    type: 'al_pool', category: 'data', message: '라벨 없는 풀 처음 %1 개 시험 %2 개 %3',
    args: [{"type": "field_number", "name": "START", "value": 6, "min": 2, "max": 200, "precision": 1}, {"type": "field_number", "name": "TEST", "value": 100, "min": 10, "max": 1000, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '시험 데이터를 떼고, 나머지에서 처음 몇 개만 라벨을 붙인 채 시작해요.',
  },
  {
    type: 'al_loop', category: 'train', message: '능동 학습 %1 %2 개씩 %3 개까지 %4',
    args: [{"type": "field_dropdown", "name": "STRATEGY", "options": [["헷갈리는 것부터", "uncertain"], ["무작위", "random"]]}, {"type": "field_number", "name": "STEP", "value": 4, "min": 1, "max": 50, "precision": 1}, {"type": "field_number", "name": "BUDGET", "value": 50, "min": 2, "max": 500, "precision": 1}, PREVIEW()], requires: ["model"], provides: ["trained"], preview: 'PREVIEW',
    help: '학습 → 고르기 → 라벨 붙이기를 라벨 수가 정한 개수가 될 때까지 반복해요.',
  },
  {
    type: 'vis_learning_curve', category: 'vis', message: '학습 곡선', requires: ["trained"],
    help: '라벨 수에 따른 시험 정확도를 그려요. 두 전략을 실행했으면 겹쳐 그려요.',
  },
  {
    type: 'data_label_noise', category: 'data', message: '훈련 라벨 %1 % 틀리게 %2',
    args: [{"type": "field_number", "name": "RATE", "value": 20, "min": 0, "max": 90, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '훈련 줄 중 일부의 라벨을 다른 클래스로 무작위로 바꿔요. 나누기 블록 뒤에 둬요.',
  },
  {
    type: 'data_card', category: 'flow', message: '데이터 카드 목적 %1 출처 %2 라벨링 %3 한계 %4',
    args: [{"type": "field_input", "name": "PURPOSE", "text": "무엇에 쓰나요"}, {"type": "field_input", "name": "SOURCE", "text": "어디서 왔나요"}, {"type": "field_input", "name": "LABELING", "text": "라벨은 누가 어떻게"}, {"type": "field_input", "name": "LIMITS", "text": "한계와 주의점"}],
    help: '데이터의 설명서를 적어요. 보고서에 함께 들어가요.',
  },

  // ---------- v0.7 현대 트랙 묶음 C ----------
  {
    type: 'detect_propose', category: 'eval', message: '후보 영역 %1 개 뽑기 %2',
    args: [{"type": "field_number", "name": "MAX", "value": 30, "min": 1, "max": 300, "precision": 1}, PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '색·밝기가 뭉친 덩어리를 찾아 물체가 있을 법한 상자 후보를 크기 제각각으로 뽑습니다(R-CNN의 1단계).',
  },
  {
    type: 'detect_classify', category: 'eval', message: '영역마다 분류하기 %1',
    args: [PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '후보 영역마다 사진을 잘라 분류기에 넣고 ’배경’이 아닌 것만 상자로 남깁니다. 실행 횟수와 시간을 함께 보여 줍니다.',
  },
  {
    type: 'data_segment', category: 'data', message: '분할 데이터 %1 장 %2',
    args: [{"type": "field_number", "name": "N", "value": 240, "min": 20, "max": 2000, "precision": 1}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '64×64 도형 장면과, 픽셀마다 배경·동그라미·네모·세모를 적은 정답 지도를 만듭니다.',
  },
  {
    type: 'model_unet', category: 'model', message: 'U-Net 단계 %1 필터 %2 건너 잇기 %3',
    args: [{"type": "field_number", "name": "LEVELS", "value": 2, "min": 1, "max": 4, "precision": 1}, {"type": "field_number", "name": "FILTERS", "value": 8, "min": 2, "max": 64, "precision": 1}, {"type": "field_dropdown", "name": "SKIP", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["data"], provides: ["model"],
    help: '줄이기 경로와 키우기 경로로 픽셀마다 클래스를 예측합니다. 건너 잇기를 끄면 줄이기 단계의 특징을 키우기 단계에 넘기지 않습니다.',
  },
  {
    type: 'vis_segment', category: 'vis', message: '분할 지도 보기', requires: ["trained"],
    help: '사진, 예측 분할 지도, 정답 지도를 나란히 색으로 보여 줍니다.',
  },
  {
    type: 'eval_seg', category: 'eval', message: '분할 채점 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '픽셀 정확도와 클래스별 IoU, 평균 IoU(meanIoU)를 보여 줍니다.',
  },
  {
    type: 'data_caption_pairs', category: 'data', message: '그림-설명 짝 %1 %2',
    args: [{"type": "field_dropdown", "name": "KIND", "options": [["손글씨 숫자 + 설명", "digits"], ["도형 장면 + 설명", "shapes"]]}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '그림과 한국어 설명 문장 짝을 만듭니다. digits: ’일곱을 쓴 그림’·’숫자 7’ 등, shapes: ’세모 하나와 동그라미 둘’ 등.',
  },
  {
    type: 'model_clip', category: 'model', message: 'CLIP 모델 차원 %1',
    args: [{"type": "field_number", "name": "DIM", "value": 16, "min": 2, "max": 128, "precision": 1}], requires: ["data"], provides: ["model"],
    help: '그림 인코더(작은 CNN)와 문장 인코더(작은 트랜스포머)를 같은 차원으로 맞추고 짝 대조 학습을 합니다.',
  },
  {
    type: 'eval_retrieve', category: 'eval', message: '%1 문장으로 그림 찾기 %2',
    args: [{"type": "field_input", "name": "TEXT", "text": "일곱을 쓴 그림"}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '문장 벡터와 가장 가까운 시험 그림 8장을 보여 주고 맞는 비율(retrievalAccuracy)을 셉니다.',
  },
  {
    type: 'eval_zero_shot', category: 'eval', message: '이름표 없이 분류하기 (제로샷) %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '그림 벡터를 클래스 이름 문장 벡터들과 비교해 가장 가까운 것으로 분류하고 정확도(zeroShotAccuracy)를 보여 줍니다.',
  },
  {
    type: 'model_flow', category: 'model', message: '흐름 매칭 모델 뉴런 %1',
    args: [{"type": "field_number", "name": "UNITS", "value": 64, "min": 4, "max": 512, "precision": 1}], requires: ["data"], provides: ["model"],
    help: '직선 경로 위의 점과 시간 t를 받아 데이터 쪽 속도를 맞히는 작은 신경망입니다.',
  },
  {
    type: 'flow_sample', category: 'eval', message: '%1 걸음으로 점 %2 개 만들기 %3',
    args: [{"type": "field_number", "name": "STEPS", "value": 10, "min": 1, "max": 200, "precision": 1}, {"type": "field_number", "name": "N", "value": 500, "min": 10, "max": 2000, "precision": 1}, PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '잡음 점에서 출발해 예측한 속도를 따라 정한 걸음 수만큼 이동해 새 점을 만듭니다. sampleError, 덮임 오차 coverageError(데이터 점마다 가장 가까운 생성 점까지의 평균 거리), sampleSteps를 기록합니다.',
  },
  {
    type: 'vis_paths', category: 'vis', message: '이동 경로 보기',
    help: '생성 점들이 잡음에서 데이터로 옮겨 간 경로를 선으로 그립니다.',
  },
  {
    type: 'data_video', category: 'data', message: '움직이는 도형 영상 %1 개 %2 프레임 %3',
    args: [{"type": "field_number", "name": "N", "value": 300, "min": 10, "max": 2000, "precision": 1}, {"type": "field_number", "name": "FRAMES", "value": 8, "min": 2, "max": 32, "precision": 1}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '16×16 그림 위에서 도형 하나가 일정한 방향으로 움직이는 짧은 영상을 만듭니다.',
  },
  {
    type: 'vis_spacetime', category: 'vis', message: '시공간 패치 크기 %1 두께 %2 %3',
    args: [{"type": "field_number", "name": "PATCH", "value": 4, "min": 1, "max": 16, "precision": 1}, {"type": "field_number", "name": "TPATCH", "value": 2, "min": 1, "max": 8, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '영상을 가로·세로 패치 크기, 시간 두께로 자른 격자를 보여 주고 패치 수(patchCount)를 셉니다.',
  },
  {
    type: 'model_video_denoiser', category: 'model', message: '영상 노이즈 예측 모델 뉴런 %1 프레임 함께 %2',
    args: [{"type": "field_number", "name": "UNITS", "value": 64, "min": 4, "max": 512, "precision": 1}, {"type": "field_dropdown", "name": "JOINT", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["data"], provides: ["model"],
    help: '시공간 패치를 받아 노이즈를 맞힙니다. ’프레임 함께’를 끄면 프레임마다 따로 예측합니다.',
  },
  {
    type: 'vis_video', category: 'vis', message: '영상으로 보기',
    help: '생성한 영상을 재생하고 움직임 일관성(motionScore)을 보여 줍니다.',
  },
  {
    type: 'rag_index', category: 'data', message: '%1 로 문단 사전 만들기 임베딩 %2 %3',
    args: [{"type": "field_dropdown", "name": "SOURCE", "options": [["용어집", "glossary"]]}, {"type": "field_dropdown", "name": "EMB", "options": [["글자 조각 (TF-IDF)", "tfidf"], ["문장 인코더", "sentence_encoder"]]}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '용어집의 용어마다 ’이름 + 영어 + 정의’를 문단으로 저장하고 벡터로 바꿉니다. tfidf는 글자 2개 조각 겹침, sentence_encoder는 사전학습 문장 임베딩입니다.',
  },
  {
    type: 'rag_search', category: 'eval', message: '%1 질문으로 문단 %2 개 찾기 %3',
    args: [{"type": "field_input", "name": "QUESTION", "text": "학습할 때 뉴런 일부를 무작위로 끄는 이유가 뭐야?"}, {"type": "field_number", "name": "K", "value": 3, "min": 1, "max": 10, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '질문 벡터와 코사인 유사도가 가장 큰 문단 K개를 근거로 보여 줍니다.',
  },
  {
    type: 'rag_eval', category: 'eval', message: '질문 20개로 찾기 정확도 보기 (상위 %1 ) %2',
    args: [{"type": "field_number", "name": "K", "value": 3, "min": 1, "max": 10, "precision": 1}, PREVIEW()], requires: ["data"], preview: 'PREVIEW',
    help: '정답 문단이 정해진 질문 20개로 상위 K 안에 정답이 든 비율(hitAtK)을 셉니다.',
  },
  {
    type: 'model_ssm', category: 'model', message: '상태공간 모델 상태 %1 선택 %2',
    args: [{"type": "field_number", "name": "STATE", "value": 16, "min": 2, "max": 128, "precision": 1}, {"type": "field_dropdown", "name": "SELECTIVE", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["data"], provides: ["model"],
    help: '상태 h를 이어 가며 순서를 읽는 상태공간 층입니다. 선택을 켜면 입력에 따라 무엇을 남기고 잊을지 고르고(Mamba식), 끄면 모든 입력을 같은 비율로 섞습니다(고정형). 계산은 길이에 비례합니다.',
  },
  {
    type: 'eval_cost', category: 'eval', message: '길이별 계산 시간 보기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '입력 길이를 늘려 가며 한 순서당 계산 시간(msPerSeq)을 그래프로 보여 줍니다.',
  },
  {
    type: 'gen_llm', category: 'eval', message: '%1 다음 토큰 %2 개 이어 쓰기 온도 %3 상위 %4 %5',
    args: [{"type": "field_input", "name": "PROMPT", "text": "Once upon a time"}, {"type": "field_number", "name": "N", "value": 30, "min": 1, "max": 200, "precision": 1}, {"type": "field_number", "name": "TEMP", "value": 0.7, "min": 0.1, "max": 2}, {"type": "field_number", "name": "TOPK", "value": 40, "min": 1, "max": 200, "precision": 1}, PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '사전학습 언어 모델로 다음 토큰 뽑기를 반복해 글을 이어 씁니다.',
  },
  {
    type: 'vis_next_token', category: 'vis', message: '%1 다음 토큰 확률 보기',
    args: [{"type": "field_input", "name": "PROMPT", "text": "The capital of France is"}], requires: ["model"],
    help: '다음 토큰 확률 상위 10개를 막대로 보여 줍니다.',
  },
  {
    type: 'model_detr', category: 'model', message: 'DETR 쿼리 %1 개 · 시작 %2',
    args: [{"type": "field_number", "name": "QUERIES", "value": 8, "min": 1, "max": 32, "precision": 1}, {"type": "field_dropdown", "name": "START", "options": [["미리 30에폭 학습한 상태", "pre"], ["처음부터", "scratch"]]}], requires: ["data"], provides: ["model"],
    help: '작은 CNN과 트랜스포머 디코더로 쿼리마다 상자 하나와 클래스(또는 ’없음’)를 냅니다. 학습 때 일대일 짝 맞추기로 채점합니다. 처음부터 30에폭은 GPU 없는 기기에서 3분 넘게 걸려서, 쿼리 3·5·8개는 미리 30에폭 학습한 상태에서 이어 학습할 수 있어요.',
  },
  {
    type: 'vis_queries', category: 'vis', message: '쿼리별 상자 보기',
    help: '쿼리마다 다른 색으로 상자를 그리고 ’없음’을 낸 쿼리 수를 보여 줍니다.',
  },
  {
    type: 'seg_prompt', category: 'eval', message: '%1 프롬프트로 분할 %2',
    args: [{"type": "field_dropdown", "name": "KIND", "options": [["점", "point"], ["상자", "box"]]}, PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '사진 위에 점을 찍거나 상자를 그리면 사전학습 분할 모델이 가리킨 물체의 마스크를 냅니다.',
  },
  {
    type: 'model_captioner', category: 'model', message: '그림 설명 모델 이미지 토큰 %1 연결 층 %2',
    args: [{"type": "field_dropdown", "name": "TOKENS", "options": [["4", "4"], ["16", "16"], ["64", "64"]]}, {"type": "field_dropdown", "name": "BRIDGE", "options": [["켬", "on"], ["끔", "off"]]}], requires: ["data"], provides: ["model"],
    help: '그림 인코더 → 연결 층 → 문장 디코더로 그림 설명을 쓰는 작은 VLM 원리판입니다.',
  },
  {
    type: 'gen_caption', category: 'eval', message: '설명 쓰기', requires: ["trained"],
    help: '시험 그림 몇 장에 대해 모델이 쓴 설명을 보여 줍니다.',
  },
  {
    type: 'eval_caption', category: 'eval', message: '설명 채점 보기 %1',
    args: [PREVIEW()], requires: ["trained"], preview: 'PREVIEW',
    help: '도형 종류와 개수를 모두 맞힌 설명의 비율(captionAccuracy)을 셉니다.',
  },
  {
    type: 'data_mic', category: 'data', message: '마이크 소리 모으기 %1 %2',
    args: [{"type": "field_input", "name": "CLASS", "text": "예"}, PREVIEW()], provides: ["data"], preview: 'PREVIEW',
    help: '1초짜리 소리를 클래스 이름으로 녹음해 모읍니다. 녹음은 기기 밖으로 나가지 않습니다.',
  },
  {
    type: 'vis_mel', category: 'vis', message: '멜 스펙트로그램 보기', requires: ["data"],
    help: '녹음한 소리를 시간 × 주파수 그림으로 바꿔 보여 줍니다. 이 그림이 신경망의 입력이 됩니다.',
  },
  {
    type: 'asr_transcribe', category: 'eval', message: '받아쓰기 %1',
    args: [PREVIEW()], requires: ["model"], preview: 'PREVIEW',
    help: '사전학습 음성 인식 모델(whisper-tiny)로 마이크 소리를 글자로 바꿉니다.',
  },

];

export const BLOCK_MAP: Record<string, BlockSpec> = Object.fromEntries(BLOCKS.map((b) => [b.type, b]));
export const CATEGORY_MAP: Record<CategoryId, CategoryInfo> = Object.fromEntries(CATEGORIES.map((c) => [c.id, c])) as Record<CategoryId, CategoryInfo>;

export const CAPABILITY_NAMES: Record<Capability, string> = {
  data: '데이터', split: '데이터 나누기', images: '사진 데이터', model: '모델', net: '신경망 만들기 블록 안', trained: '학습',
};
