/**
 * MVP 활동 6개의 임시 정의. 콘텐츠 담당의 활동 JSON(content/high/activities/*.json)이 오면
 * src/activities/content/ 에 넣어 같은 id 를 덮어쓴다 (index.ts 참고).
 */
import type { ActivityDef } from './schema';

export const BUILTIN_ACTIVITIES: ActivityDef[] = [
  {
    id: 'H1', level: 'high', unit: 1, title: '블록 작업대와 데이터', minutes: 50,
    summary: '데이터를 불러와 표와 산점도로 보고, 훈련용과 테스트용으로 나눠 본다.',
    toolbox: ['data_sample', 'data_csv', 'data_features', 'data_split', 'vis_table', 'vis_scatter', 'vis_say', 'flow_repeat'],
    startBlocks: [{ type: 'flow_start' }, { type: 'data_sample', fields: { NAME: 'fruit' } }],
    solution: [
      { type: 'flow_start' }, { type: 'data_sample', fields: { NAME: 'fruit' } }, { type: 'vis_table' },
      { type: 'data_features', fields: { F1: '무게', F2: '당도' } }, { type: 'data_split', fields: { RATIO: 80, AS: 'test' } }, { type: 'vis_scatter' },
    ],
    steps: [
      { kind: 'intro', text: '이름표가 떨어진 과일이 있다. 무게와 당도만 보고 무슨 과일인지 맞힐 수 있을까?' },
      { kind: 'task', text: "'예제 데이터 불러오기' 아래에 '데이터 표 보기'를 붙이고 ▶ 실행을 눌러 보자.", widget: 'data', check: { type: 'hasBlock', block: 'vis_table' } },
      { kind: 'task', text: "'특징 고르기'로 특징 두 개를 고르고 '산점도 그리기'를 붙여 실행해 보자.", widget: 'chart', check: { type: 'hasBlock', block: 'vis_scatter' } },
      { kind: 'observe', text: "'훈련용 80% 나누기'를 산점도 앞에 넣고 다시 실행하자. 테스트용 점은 속이 빈 원으로 보인다." },
      { kind: 'quiz', text: '테스트 데이터를 따로 떼어 두는 가장 큰 이유는?', choices: ['학습을 빨리 끝내려고', '모델이 처음 보는 데이터에서 얼마나 잘하는지 재려고', '데이터를 아끼려고'], answer: 1, explain: '시험 문제를 미리 보면 실력을 잴 수 없듯, 모델도 처음 보는 데이터로 평가해야 한다.' },
    ],
    ethics: '과일 대신 사람 데이터를 모은다면, 어떤 특징은 모으지 말아야 할까?',
  },
  {
    id: 'H2', level: 'high', unit: 1, title: '가까운 이웃과 결정 경계', minutes: 50,
    challenges: [{ id: 'c1', title: '작고 정확하게', text: '▶ 아래 블록 6개 이하로 테스트 정확도 90%를 넘겨 보자.', goals: [{ metric: 'blocks', op: '<=', value: 6 }, { metric: 'testAccuracy', op: '>=', value: 0.9 }] }],
    summary: 'KNN으로 과일을 분류하고, K와 정규화가 결정 경계를 어떻게 바꾸는지 본다.',
    toolbox: ['data_sample', 'data_features', 'data_normalize', 'data_split', 'model_knn', 'train_fit', 'eval_accuracy', 'vis_scatter', 'vis_boundary', 'vis_say', 'flow_repeat'],
    startBlocks: [{ type: 'flow_start' }, { type: 'data_sample', fields: { NAME: 'fruit' } }, { type: 'data_split', fields: { RATIO: 80, AS: 'test' } }],
    solution: [
      { type: 'flow_start' }, { type: 'data_sample', fields: { NAME: 'fruit' } }, { type: 'data_normalize' },
      { type: 'data_split', fields: { RATIO: 80, AS: 'test' } }, { type: 'model_knn', fields: { K: 5 } }, { type: 'train_fit' },
      { type: 'eval_accuracy' }, { type: 'vis_boundary' },
    ],
    steps: [
      { kind: 'intro', text: '새 과일이 왔을 때, 가장 비슷한 과일 몇 개에게 물어보면 어떨까?' },
      { kind: 'task', text: "'이웃 찾기 모델' → '학습하기' → '정확도 보기' → '결정 경계 그리기'를 붙여 실행하자.", widget: 'chart', check: { type: 'hasBlock', block: 'vis_boundary' } },
      { kind: 'observe', text: 'K를 1, 5, 25로 바꿔 가며 실행하자. 아래 K별 정확도 표가 쌓인다.', check: { type: 'runs', count: 3 } },
      { kind: 'task', text: "'특징 크기 맞추기'를 데이터 바로 아래에 넣고 다시 실행하자. 정확도가 어떻게 바뀌나?", check: { type: 'hasBlock', block: 'data_normalize' } },
      { kind: 'quiz', text: 'K = 1 일 때 결정 경계가 울퉁불퉁한 이유는?', choices: ['가장 가까운 점 하나만 따라가서', '학습이 덜 돼서', '데이터가 너무 많아서'], answer: 0 },
    ],
  },
  {
    id: 'H4', level: 'high', unit: 2, title: '손실의 산 내려가기', minutes: 50,
    challenges: [{ id: 'c1', title: '빠르게 골짜기로', text: '20걸음 안에 손실을 40 아래로 내려 보자. 학습률을 잘 골라야 해요. 너무 크면 발산해요.', goals: [{ metric: 'stepsToLoss', threshold: 40, op: '<=', value: 20 }, { metric: 'diverged', op: '<=', value: 0 }] }],
    summary: '직선 모델을 한 걸음씩 학습시키며 손실 등고선 위에서 경사하강법을 눈으로 본다.',
    toolbox: ['data_sample', 'model_linear', 'train_config', 'train_step', 'train_epochs', 'vis_scatter', 'vis_fit_line', 'vis_contour', 'vis_loss_curve', 'vis_say', 'flow_repeat', 'flow_every'],
    startBlocks: [{ type: 'flow_start' }, { type: 'data_sample', fields: { NAME: 'study' } }, { type: 'model_linear' }],
    solution: [
      { type: 'flow_start' }, { type: 'data_sample', fields: { NAME: 'study' } }, { type: 'model_linear' },
      { type: 'train_config', fields: { LOSS: 'mse', LR: 0.05 } },
      { type: 'flow_repeat', fields: { TIMES: 30 }, inputs: { DO: [{ type: 'train_step' }, { type: 'vis_contour' }] } },
      { type: 'vis_loss_curve' }, { type: 'vis_say', fields: { TEXT: '학습률을 0.5로 바꾸면?' } },
    ],
    steps: [
      { kind: 'intro', text: '안개 낀 산에서 가장 낮은 곳을 찾으려면? 발밑의 경사만 보고 한 걸음씩 내려간다.' },
      { kind: 'task', text: "'학습 설정'과 '30번 반복' 안에 '한 걸음 학습'·'손실 등고선 위에 현재 위치 찍기'를 넣어 실행하자.", widget: 'chart', check: { type: 'hasBlock', block: 'vis_contour' } },
      { kind: 'observe', text: '학습률을 0.01, 0.05, 0.5로 바꿔 보자. ⏭ 한 칸 실행으로 한 걸음씩 볼 수도 있다.' },
      { kind: 'quiz', text: '학습률이 너무 크면?', choices: ['더 천천히 내려간다', '골짜기를 넘어 튕겨 나가 손실이 커질 수 있다', '아무 변화가 없다'], answer: 1 },
    ],
  },
  {
    id: 'H6', level: 'high', unit: 3, title: '신경망 놀이터', minutes: 50,
    summary: '층과 뉴런을 쌓아 직선으로는 나눌 수 없는 나선 데이터를 분류한다.',
    toolbox: ['data_generate', 'data_split', 'model_nn', 'model_layer', 'train_config', 'train_step', 'train_epochs', 'eval_accuracy', 'vis_scatter', 'vis_boundary', 'vis_loss_curve', 'vis_network', 'vis_say', 'flow_repeat', 'flow_every'],
    startBlocks: [{ type: 'flow_start' }, { type: 'data_generate', fields: { KIND: 'spiral', N: 300, NOISE: 0.1 } }, { type: 'model_nn', inputs: { LAYERS: [{ type: 'model_layer', fields: { UNITS: 8, ACT: 'relu' } }] } }],
    solution: [
      { type: 'flow_start' }, { type: 'data_generate', fields: { KIND: 'spiral', N: 300, NOISE: 0.1 } },
      { type: 'model_nn', inputs: { LAYERS: [{ type: 'model_layer', fields: { UNITS: 8, ACT: 'relu' } }, { type: 'model_layer', fields: { UNITS: 8, ACT: 'relu' } }] } },
      { type: 'train_config', fields: { LOSS: 'crossentropy', LR: 0.03 } },
      { type: 'flow_repeat', fields: { TIMES: 200 }, inputs: { DO: [{ type: 'train_step' }, { type: 'flow_every', fields: { N: 10 }, inputs: { DO: [{ type: 'vis_boundary' }] } }] } },
      { type: 'vis_loss_curve' }, { type: 'vis_network' },
    ],
    steps: [
      { kind: 'intro', text: '나선처럼 꼬인 두 무리를 직선 하나로 나눌 수 있을까?' },
      { kind: 'task', text: "층을 하나 더 쌓고, '200번 반복' 안에 '한 걸음 학습'과 '만약 반복 횟수가 10의 배수이면 결정 경계 그리기'를 넣어 실행하자.", widget: 'chart', check: { type: 'hasBlock', block: 'vis_boundary' } },
      { kind: 'observe', text: '뉴런 수와 활성화 함수를 바꿔 보자. 신경망 그림 보기로 구조도 확인하자.' },
      { kind: 'quiz', text: '활성화 함수가 없다면 층을 여러 개 쌓아도?', choices: ['더 복잡한 경계를 배운다', '결국 직선 하나와 같다', '학습이 안 된다'], answer: 1 },
    ],
  },
  {
    id: 'H7', level: 'high', unit: 3, title: '외우기 vs 이해하기', minutes: 50,
    challenges: [{ id: 'c1', title: '다시 오르지 않게', text: '훈련 데이터 30개 그대로, 검증 손실이 가장 낮았던 때보다 0.05 넘게 다시 오르지 않게 만들어 보자.', goals: [{ metric: 'valLossRise', op: '<=', value: 0.05 }, { metric: 'valAccuracy', op: '>=', value: 0.75 }], constraints: { requireBlocks: ['data_take'] } }],
    summary: '데이터를 줄이고 신경망을 키워 과적합을 일부러 만든 뒤, L2 정규화로 줄여 본다.',
    toolbox: ['data_generate', 'data_split', 'data_take', 'model_nn', 'model_layer', 'model_l2', 'train_config', 'train_epochs', 'train_step', 'eval_accuracy', 'vis_boundary', 'vis_loss_curve', 'vis_say', 'flow_repeat', 'flow_every'],
    startBlocks: [
      { type: 'flow_start' }, { type: 'data_generate', fields: { KIND: 'moons', N: 400, NOISE: 0.6 } },
      { type: 'data_split', fields: { RATIO: 70, AS: 'validation' } },
    ],
    solution: [
      { type: 'flow_start' }, { type: 'data_generate', fields: { KIND: 'moons', N: 400, NOISE: 0.6 } },
      { type: 'data_split', fields: { RATIO: 70, AS: 'validation' } }, { type: 'data_take', fields: { N: 30 } },
      { type: 'model_nn', inputs: { LAYERS: [{ type: 'model_layer', fields: { UNITS: 32, ACT: 'relu' } }, { type: 'model_layer', fields: { UNITS: 32, ACT: 'relu' } }, { type: 'model_l2', fields: { L2: 0.01 } }] } },
      { type: 'train_config', fields: { LOSS: 'crossentropy', LR: 0.05 } }, { type: 'train_epochs', fields: { EPOCHS: 300 } },
      { type: 'vis_loss_curve' }, { type: 'vis_boundary' }, { type: 'eval_accuracy' },
    ],
    steps: [
      { kind: 'intro', text: '시험 문제를 통째로 외운 학생과 원리를 이해한 학생은 새 문제에서 어떻게 다를까?' },
      { kind: 'task', text: "'훈련 데이터 30개만 쓰기'와 뉴런 32개짜리 층 두 개로 300번 학습하고 손실 곡선을 그리자.", widget: 'chart', check: { type: 'hasBlock', block: 'data_take' } },
      { kind: 'observe', text: '훈련 손실은 내려가는데 검증 손실이 올라가는 지점을 찾자.' },
      { kind: 'task', text: "신경망 안에 'L2 정규화 0.01'을 넣고 다시 실행해 두 곡선을 비교하자.", check: { type: 'hasBlock', block: 'model_l2' } },
      { kind: 'quiz', text: '과적합을 줄이는 방법이 아닌 것은?', choices: ['데이터 더 모으기', 'L2 정규화', '뉴런을 훨씬 많이 늘리기'], answer: 2 },
    ],
  },
  {
    id: 'H9', level: 'high', unit: 3, title: '전이학습 이미지 분류', minutes: 50,
    summary: '웹캠으로 사진을 모으고, 미리 학습된 신경망의 특징 위에 분류기만 학습시킨다.',
    toolbox: ['data_webcam', 'model_transfer', 'train_fit', 'vis_live', 'vis_say'],
    startBlocks: [{ type: 'flow_start' }, { type: 'data_webcam', fields: { CLASS: '가위' } }, { type: 'data_webcam', fields: { CLASS: '바위' } }],
    solution: [
      { type: 'flow_start' }, { type: 'data_webcam', fields: { CLASS: '가위' } }, { type: 'data_webcam', fields: { CLASS: '바위' } },
      { type: 'model_transfer' }, { type: 'train_fit' }, { type: 'vis_live' },
    ],
    steps: [
      { kind: 'intro', text: '사진 수십 장만으로 이미지 분류기를 만들 수 있을까? 이미 많이 배운 신경망의 눈을 빌리자.' },
      { kind: 'task', text: '[웹캠] 탭에서 분류마다 사진을 20장 이상 찍자. 사진은 이 기기 밖으로 나가지 않는다.', widget: 'webcam' },
      { kind: 'task', text: "'사전학습 특징 추출 + 분류 머리' → '학습하기' → '실시간 예측 막대 보여주기'를 붙여 실행하자.", widget: 'webcam', check: { type: 'hasBlock', block: 'vis_live' } },
      { kind: 'observe', text: '배경이나 조명을 바꾸면 예측이 어떻게 되나? 한 분류의 사진만 줄여 보자.' },
      { kind: 'quiz', text: '전이학습에서 새로 학습하는 부분은?', choices: ['신경망 전체', '마지막 분류 머리', '아무것도 없다'], answer: 1 },
    ],
    ethics: '친구 얼굴 사진으로 분류기를 만든다면, 무엇을 먼저 물어봐야 할까?',
  },
];
