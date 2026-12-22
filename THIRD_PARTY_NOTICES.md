# 서드파티 고지 (Third-Party Notices)

이 앱은 아래 오픈소스 구성 요소를 포함합니다. 각 구성 요소의 저작권은 원저작자에게 있으며 해당 라이선스를 따릅니다. 저장소의 LICENSE(All rights reserved)는 이 구성 요소들에 적용되지 않습니다.

## 주요 구성 요소

| 구성 요소 | 라이선스 | 저작권 |
|---|---|---|
| Blockly | Apache License 2.0 | Copyright Google LLC / Raspberry Pi Foundation |
| TensorFlow.js | Apache License 2.0 | Copyright Google LLC |
| @tensorflow-models/mobilenet (코드) | Apache License 2.0 | Copyright Google LLC |
| MobileNet v2 사전학습 가중치 (public/models/mobilenet_v2_1.0_224) | Apache License 2.0 | Copyright Google LLC. storage.googleapis.com/tfjs-models 에서 받은 파일을 수정 없이 포함 |
| React, React DOM | MIT | Copyright Meta Platforms, Inc. and affiliates |
| ONNX Runtime Web (onnxruntime-web, wasm 파일 포함) | MIT | Copyright (c) Microsoft Corporation |
| Transformers.js (@huggingface/transformers) | Apache License 2.0 | Copyright Hugging Face, Inc. |
| YOLOX-nano 사전학습 가중치 (public/models/yolox_nano.onnx) | Apache License 2.0 | Copyright (c) 2021-2022 Megvii Inc. github.com/Megvii-BaseDetection/YOLOX 릴리스 0.1.1rc0 의 yolox_nano.onnx 를 수정 없이 포함 |

Apache License 2.0 전문: https://www.apache.org/licenses/LICENSE-2.0
MIT License 전문: https://opensource.org/licenses/MIT

엔진 테스트 그림 engine/test/fixtures/images/dog.jpg 는 YOLOX 저장소(assets/dog.jpg, Apache License 2.0)에서 가져왔으며 배포 빌드에는 들어가지 않습니다.

각 패키지의 원본 LICENSE 파일은 npm install 후 node_modules/<패키지>/LICENSE 에 있습니다.

## 실행 중에 내려받는 사전학습 모델 (교사 시연, 앱에 포함하지 않음)

처음 쓸 때 사용자의 브라우저가 Hugging Face(huggingface.co, us.aws.cdn.hf.co)에서 직접 내려받습니다.

| 모델 | 저장소 | 라이선스 | 내려받기 |
|---|---|---|---|
| SmolLM2-135M-Instruct | HuggingFaceTB/SmolLM2-135M-Instruct | Apache License 2.0 (Hugging Face) | 약 118MB (q4f16) |
| SlimSAM (SAM 경량판) | Xenova/slimsam-77-uniform (원본 Zigeng/SlimSAM-uniform-77, SAM 기반) | Apache License 2.0 | 약 14MB (q8) |
| whisper-tiny | Xenova/whisper-tiny (원본 openai/whisper-tiny) | Apache License 2.0 | 약 41MB (q8) |
| Florence-2-base-ft | onnx-community/Florence-2-base-ft (원본 microsoft/Florence-2-base-ft) | MIT | 약 215MB (q4) |

## 배포 빌드에 들어가는 전체 패키지 (npm ls --omit=dev)

Transformers.js 를 따라 설치되는 sharp, @img/sharp-*(libvips, LGPL-3.0 포함), onnxruntime-node 는 Node 전용이라 브라우저 배포 빌드(dist)에는 들어가지 않습니다.

| 패키지 | 버전 | 라이선스 |
|---|---|---|
| @emnapi/runtime | 1.11.3 | MIT |
| @exodus/bytes | 1.16.0 | MIT |
| @huggingface/jinja | 0.5.13 | MIT |
| @huggingface/tokenizers | 0.2.0 | Apache-2.0 |
| @huggingface/transformers | 4.3.2 | Apache-2.0 |
| @img/colour | 1.1.0 | MIT |
| @img/sharp-libvips-linux-x64 | 1.3.5 | LGPL-3.0-or-later |
| @img/sharp-linux-x64 | 0.35.6 | Apache-2.0 |
| @img/sharp-wasm32 | 0.35.6 | Apache-2.0 AND LGPL-3.0-or-later AND MIT |
| @protobufjs/aspromise | 1.1.2 | BSD-3-Clause |
| @protobufjs/base64 | 1.1.2 | BSD-3-Clause |
| @protobufjs/codegen | 2.0.5 | BSD-3-Clause |
| @protobufjs/eventemitter | 1.1.1 | BSD-3-Clause |
| @protobufjs/fetch | 1.1.1 | BSD-3-Clause |
| @protobufjs/float | 1.0.2 | BSD-3-Clause |
| @protobufjs/path | 1.1.2 | BSD-3-Clause |
| @protobufjs/pool | 1.1.0 | BSD-3-Clause |
| @protobufjs/utf8 | 1.1.2 | BSD-3-Clause |
| @tensorflow-models/mobilenet | 2.1.1 | Apache-2.0 |
| @tensorflow/tfjs | 4.22.0 | Apache-2.0 |
| @tensorflow/tfjs-backend-cpu | 4.22.0 | Apache-2.0 |
| @tensorflow/tfjs-backend-webgl | 4.22.0 | Apache-2.0 |
| @tensorflow/tfjs-converter | 4.22.0 | Apache-2.0 |
| @tensorflow/tfjs-core | 4.22.0 | Apache-2.0 |
| @tensorflow/tfjs-data | 4.22.0 | Apache-2.0 |
| @tensorflow/tfjs-layers | 4.22.0 | Apache-2.0 AND MIT |
| @types/long | 4.0.2 | MIT |
| @types/node | 26.6.12 | MIT |
| @types/node-fetch | 2.6.13 | MIT |
| @types/offscreencanvas | 2019.3.0 | MIT |
| @types/offscreencanvas | 2019.7.3 | MIT |
| @types/seedrandom | 2.4.34 | MIT |
| @webgpu/types | 0.1.38 | BSD-3-Clause |
| adm-zip | 0.6.1 | MIT |
| ansi-regex | 5.0.1 | MIT |
| ansi-styles | 4.3.0 | MIT |
| argparse | 1.0.10 | MIT |
| asynckit | 0.4.0 | MIT |
| bcp-47 | 3.0.1 | MIT |
| bcp-47-match | 3.0.0 | MIT |
| blockly | 13.5.1 | Apache-2.0 |
| call-bind-apply-helpers | 1.0.2 | MIT |
| chalk | 4.1.2 | MIT |
| character-entities | 2.0.2 | MIT |
| cliui | 7.0.4 | ISC |
| color-convert | 2.0.1 | MIT |
| color-name | 1.1.4 | MIT |
| combined-stream | 1.0.8 | MIT |
| core-js | 3.29.1 | MIT |
| data-urls | 8.0.0 | MIT |
| decimal.js | 10.6.0 | MIT |
| define-data-property | 1.1.4 | MIT |
| define-properties | 1.2.1 | MIT |
| delayed-stream | 1.0.0 | MIT |
| detect-libc | 2.1.2 | Apache-2.0 |
| dunder-proto | 1.0.1 | MIT |
| emoji-regex | 8.0.0 | MIT |
| entities | 9.0.0 | BSD-2-Clause |
| es-define-property | 1.0.1 | MIT |
| es-errors | 1.3.0 | MIT |
| es-object-atoms | 1.1.2 | MIT |
| es-set-tostringtag | 2.1.0 | MIT |
| escalade | 3.2.0 | MIT |
| escape-string-regexp | 4.0.0 | MIT |
| flatbuffers | 25.9.23 | Apache-2.0 |
| form-data | 4.0.7 | MIT |
| function-bind | 1.1.2 | MIT |
| get-caller-file | 2.0.5 | ISC |
| get-intrinsic | 1.3.0 | MIT |
| get-proto | 1.0.1 | MIT |
| global-agent | 4.1.11 | BSD-3-Clause |
| globalthis | 1.0.4 | MIT |
| gopd | 1.2.0 | MIT |
| guid-typescript | 1.0.9 | ISC |
| has-flag | 4.0.0 | MIT |
| has-property-descriptors | 1.0.2 | MIT |
| has-symbols | 1.1.0 | MIT |
| has-tostringtag | 1.0.2 | MIT |
| hasown | 2.0.4 | MIT |
| html-encoding-sniffer | 7.0.0 | MIT |
| is-alphabetical | 2.0.1 | MIT |
| is-alphanumerical | 2.0.1 | MIT |
| is-decimal | 2.0.1 | MIT |
| is-fullwidth-code-point | 3.0.0 | MIT |
| is-potential-custom-element-name | 1.0.1 | MIT |
| jsdom | 31.3.0 | MIT |
| long | 4.0.0 | Apache-2.0 |
| long | 5.3.2 | Apache-2.0 |
| lru-cache | 11.6.4 | BlueOak-1.0.0 |
| matcher | 4.0.0 | MIT |
| math-intrinsics | 1.1.0 | MIT |
| mime-db | 1.52.0 | MIT |
| mime-types | 2.1.35 | MIT |
| node-fetch | 2.6.13 | MIT |
| object-keys | 1.1.1 | MIT |
| onnxruntime-common | 1.30.0 | MIT |
| onnxruntime-common | 1.31.0-dev.20260911-2a43ec07e | MIT |
| onnxruntime-common | 1.31.1 | MIT |
| onnxruntime-node | 1.30.0 | MIT |
| onnxruntime-web | 1.31.0-dev.20260914-8d85527a0 | MIT |
| onnxruntime-web | 1.31.1 | MIT |
| parse5 | 8.1.1 | MIT |
| parse5-parser-stream | 8.1.1 | MIT |
| platform | 1.3.6 | MIT |
| protobufjs | 7.6.6 | BSD-3-Clause |
| punycode | 2.3.1 | MIT |
| react | 19.3.1 | MIT |
| react-dom | 19.3.1 | MIT |
| regenerator-runtime | 0.13.11 | MIT |
| require-directory | 2.1.1 | MIT |
| safe-buffer | 5.2.1 | MIT |
| saxes | 6.0.0 | ISC |
| scheduler | 0.28.0 | MIT |
| seedrandom | 3.0.5 | MIT |
| semver | 7.8.6 | ISC |
| serialize-error | 8.1.0 | MIT |
| sharp | 0.35.6 | Apache-2.0 |
| sprintf-js | 1.0.3 | BSD-3-Clause |
| string-width | 4.2.3 | MIT |
| string_decoder | 1.4.0 | MIT |
| strip-ansi | 6.0.1 | MIT |
| supports-color | 7.2.0 | MIT |
| tldts | 7.6.10 | MIT |
| tldts-core | 7.6.10 | MIT |
| tough-cookie | 6.1.1 | BSD-3-Clause |
| tr46 | 0.0.3 | MIT |
| tr46 | 7.0.0 | MIT |
| tslib | 2.9.1 | 0BSD |
| type-fest | 0.20.2 | (MIT OR CC0-1.0) |
| undici | 8.14.1 | MIT |
| undici-types | 8.9.0 | MIT |
| w3c-xmlserializer | 6.0.0 | MIT |
| webidl-conversions | 3.0.1 | BSD-2-Clause |
| webidl-conversions | 8.0.1 | BSD-2-Clause |
| whatwg-mimetype | 5.0.0 | MIT |
| whatwg-url | 17.3.2 | MIT |
| whatwg-url | 5.0.0 | MIT |
| wrap-ansi | 7.0.0 | MIT |
| xml-name-validator | 5.0.0 | Apache-2.0 |
| xmlchars | 2.2.0 | MIT |
| y18n | 5.0.8 | ISC |
| yargs | 16.2.2 | MIT |
| yargs-parser | 20.2.9 | ISC |
