# 이어서 할 일 (2026-12-21 멈춘 지점, 브랜치 wip/expansion-1)

끝난 것: 계약 v0.3(tree, perceptron, kmeans, logistic, minmax, addProductFeature, gate_*), 가짜 엔진 대체(엔진이 모르는 모델은 mock 으로),
새 블록 13개(catalog.ts), 실행기 새 동작·지표(metrics), 도전 카드 채점기(src/challenges/grade.ts), 진행 기록·설정(store.ts),
결과 그림(charts2.tsx: 트리, 진리표, 군집, 시그모이드, 특징 범위), 시뮬레이션 지적 1~7번 수정(아직 브라우저 확인 전).

남은 것:
1. 홈 화면을 단원 × 기초/심화/도전 단계 지도(F10)로 바꾸기 + 교사 모드(모두 열기, store.getSettings)
2. builtin.ts 에 H3, H5, H10, H13, H15 임시 정의 (콘텐츠 JSON 오면 덮어씀), ALL_TITLES·MVP_IDS 갱신
3. 엔진 PR(engine/) · 콘텐츠 새 JSON 가져와 붙이기
4. tsc · 빌드 · 헤드리스 크롬으로 11개 활동 모범 답안 + 고친 점 확인
5. main 에 합쳐 Pages 재배포
