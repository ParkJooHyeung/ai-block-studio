# ML 블록 실험실 — 스마트폰 앱 (안드로이드 · 아이폰)

웹사이트와 **같은 활동·블록·엔진**(`../src`, `../engine`, `../public`)을 가져다 쓰고, 화면 틀만 휴대폰에 맞게 바꾼 앱이다.
[Capacitor](https://capacitorjs.com)로 안드로이드와 아이폰 앱을 한 코드에서 만든다. 활동을 고치면 사이트와 앱에 함께 반영된다.

| 경로 | 내용 |
|---|---|
| `src/PhoneShell.tsx` | 안내 · 블록 · 결과 탭, ⋯ 메뉴, 실행하면 결과로·오류가 나면 블록으로 이동 |
| `src/mobile.css` | 휴대폰 화면 배치 (`../src/styles.css` 위에 얹음) |
| `src/editor.ts` | 작업대 배율, 손가락에 맞춘 끼우기 거리 |
| `src/native.ts` | 파일 공유, 읽어 주기, 뒤로 가기, 작품 백업 |
| `src/CameraSwitch.tsx` | 앞·뒤 카메라 바꾸기 |
| `android/`, `ios/` | 각 플랫폼 프로젝트 |

웹사이트 쪽 연결점은 `../src/platform.ts` 하나다. 사이트는 기본값을 쓰므로 동작이 바뀌지 않는다.

## 만들기 (Node 24 이상)

```bash
npm ci && cd mobile && npm ci
npm run dev                      # 브라우저에서 화면만 보기 (http://localhost:5174)
npm run sync                     # www/ 를 만들고 android/·ios/ 에 넣기
cd android && ./gradlew assembleDebug   # app/build/outputs/apk/debug/app-debug.apk (JDK 21, Android SDK)
npx cap open ios                 # Xcode (맥에서만)
```

`스마트폰 앱 빌드` 워크플로가 PR 마다 APK(`ml-blocks-android`)를 만들고 에뮬레이터에서 켜 본다.

## 확인

```bash
npm run build
node test/phone.mjs              # 모든 활동을 360×740 화면에서 실행
node test/phone.mjs H2,H9 --shots
node test/touch.mjs              # 손가락으로 블록 끌기
node test/android.mjs            # 연결된 기기·에뮬레이터에 설치된 앱
```

## 스토어에 올리기 전에

- `debug.keystore` 는 시험 설치용이다. 스토어용 서명 열쇠는 따로 만들어 저장소에 올리지 않는다.
- 공개 사전학습 모델(Whisper 등) 활동만 처음 한 번 인터넷에서 모델을 내려받는다. 나머지는 인터넷 없이 된다.
