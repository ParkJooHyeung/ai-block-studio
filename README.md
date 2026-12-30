# ML 블록 실험실 — 프론트엔드 (F1·F2·F3·F4·F5 일부·F8·F9)

고등학생용 블록 코딩 ML/DL 도구의 브라우저 화면. React + TypeScript + Vite + Blockly 13.

```bash
npm install
npm run dev        # http://localhost:5173
npm run build      # dist/ (정적 파일, 아무 웹 서버에나 올리면 됨)
```

주소: `#H2` = 활동, `#H2-solution` = 모범 답안을 놓은 상태(저장 안 함), `?engine=mock` = 가짜 엔진.

## 구조

| 경로 | 내용 |
|---|---|
| `src/blocks/catalog.ts` | **블록 사전** (34개). 이름·묶음·필드·requires/provides·도움말·"블록 열어보기" 내용. 편집기·실행기·코드 보기가 모두 이것을 기준으로 씀 |
| `src/blocks/register.ts` | Blockly 등록: 자체 테마(6색), 종류 맞춤 연결 규칙(`ml_checker`), 툴박스, 블록 열어보기 메뉴 |
| `src/runner/plan.ts` | 블록 배치 → 실행 계획 JSON (블록 id 포함) |
| `src/runner/runner.ts` | 실행기: 단계별 엔진 호출, 실행 중 블록 강조, 한 칸 실행·멈춤·처음부터, 블록 옆 오류 말풍선, 블록 안 미니 미리보기 |
| `src/runner/codegen.ts` | 읽기 전용 텍스트 코드 보기 (파이썬과 비슷한 형태) |
| `src/engine/types.ts` | **엔진 계약 v0.2** (contracts/engine-types.ts 와 같음) |
| `src/engine/index.ts` | 실제 엔진(`engine/src`, ml-engine 담당) 연결. `registerEngine()` 로 교체 가능 |
| `src/engine/mockEngine.ts` | 같은 계약의 가짜 엔진 (`?engine=mock`) |
| `src/activities/schema.ts` | **활동 정의 JSON 스키마** + BlockNode → Blockly JSON 변환 |
| `src/activities/content/*.json` | 콘텐츠 담당 활동 JSON (H1, H2, H4, H6, H7, H9). `builtin.ts` 는 같은 id 의 임시 정의(대체용) |
| `src/storage/store.ts` | **저장 계층**. `ProjectStore` 인터페이스 + `LocalProjectStore`(localStorage). 계정/서버 저장은 같은 인터페이스로 만들어 `setStore()` |
| `src/components/` | 홈(단원·활동 목록), 활동 화면(툴바·안내·작업대·결과 패널), 차트, 웹캠 |
| `engine/` | ml-engine 소스 복사본 (`/mnt/project-files/ml-engine/src`) |
| `public/content/high/datasets/` | 예제 데이터 (콘텐츠 담당) |
| `public/models/mobilenet_v2_1.0_224/` | MobileNet v2 모델 파일 (오프라인 전이학습용, 14MB) |
| `mobile/` | 스마트폰 앱 (안드로이드·아이폰). 같은 활동과 엔진을 쓰고 화면만 휴대폰용 → [mobile/README.md](mobile/README.md) |
| `src/platform.ts` | 웹과 앱에서 다른 부분(파일 저장, 읽어 주기, 작업대 옵션)의 연결점 |
| `public/blockly-media/`, `public/sw.js` | 오프라인용 Blockly 그림, 서비스 워커(PWA) |

## 연결 규칙
블록마다 `requires`(앞에 있어야 하는 것)와 `provides`(만드는 것)가 있다. 능력: data, split, images, model, net(신경망 블록 안쪽), trained.
끼워 넣을 때 위쪽 블록들이 만든 능력을 모아서, 끌고 온 블록 줄의 requires 를 다 채우지 못하면 붙지 않고, 놓는 순간 이유를 알려 준다 (예: "'학습하기' 블록 앞에 모델 블록이 먼저 있어야 해요.").

## 자동 테스트 훅 (Q2)
`window.__mlblocks.run()` → 실행이 끝나면 결과 상태(정확도, 학습 기록, 그린 그래프 등)를 돌려준다. `__mlblocks.ws()` = Blockly 작업대.

## 새 엔진·콘텐츠 반영
```bash
cp -r /mnt/project-files/ml-engine/src engine/
cp /mnt/project-files/content/high/activities/*.json src/activities/content/
cp /mnt/project-files/content/high/datasets/*.json public/content/high/datasets/
```

MobileNet 모델 파일은 공유 폴더 복사본에서 뺐다(14MB). 받는 법:
`cd public/models/mobilenet_v2_1.0_224 && curl -O https://storage.googleapis.com/tfjs-models/savedmodel/mobilenet_v2_1.0_224/model.json` 후 model.json 의 weightsManifest 에 있는 group1-shard1of4 ~ 4of4 도 같은 주소에서 받는다.

## 라이선스

Copyright (c) 2026 JhPark. All rights reserved. 자세한 내용은 [LICENSE](LICENSE), 포함된 오픈소스 구성 요소는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 보세요.
