/** 오픈소스 고지: 이 도구가 쓰는 라이브러리와 미리 학습된 모델 */
const LIBS: [string, string, string][] = [
  ['React', 'MIT', 'https://github.com/facebook/react'],
  ['Blockly', 'Apache-2.0', 'https://github.com/google/blockly'],
  ['TensorFlow.js', 'Apache-2.0', 'https://github.com/tensorflow/tfjs'],
  ['TensorFlow.js MobileNet', 'Apache-2.0', 'https://github.com/tensorflow/tfjs-models'],
  ['ONNX Runtime Web', 'MIT', 'https://github.com/microsoft/onnxruntime'],
  ['Transformers.js', 'Apache-2.0', 'https://github.com/huggingface/transformers.js'],
  ['Vite (만들 때만 씀)', 'MIT', 'https://github.com/vitejs/vite'],
];
const MODELS: [string, string, string, string][] = [
  ['MobileNetV2', '사진 분류 전이학습', 'Apache-2.0', 'https://github.com/tensorflow/models'],
  ['YOLOX-Nano (Megvii)', '물체 탐지', 'Apache-2.0', 'https://github.com/Megvii-BaseDetection/YOLOX'],
  ['SmolLM2-135M-Instruct (Hugging Face)', '글 이어 쓰기', 'Apache-2.0', 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct'],
  ['SlimSAM (Xenova/slimsam-77-uniform)', '상자로 물체 분할', 'Apache-2.0', 'https://huggingface.co/Xenova/slimsam-77-uniform'],
  ['Whisper tiny (OpenAI, Xenova 변환)', '말소리 받아쓰기', 'MIT', 'https://huggingface.co/Xenova/whisper-tiny'],
  ['Florence-2 base (Microsoft, onnx-community 변환)', '사진 설명 쓰기', 'MIT', 'https://huggingface.co/onnx-community/Florence-2-base-ft'],
];

export function Notices() {
  return (
    <div className="home notices">
      <a href="#" className="back">← 처음으로</a>
      <h1>오픈소스 고지</h1>
      <p className="muted">AI 블록 스튜디오는 아래 오픈소스 라이브러리와 미리 학습된 모델을 씁니다. 각 저작권은 원저작자에게 있고, 표시한 라이선스를 따릅니다. 미리 학습된 모델은 처음 쓸 때 Hugging Face에서 내려받습니다(학교 망에서 huggingface.co, us.aws.cdn.hf.co 접속이 필요해요).</p>
      <h2>라이브러리</h2>
      <table className="rec-table"><thead><tr><th>이름</th><th>라이선스</th></tr></thead>
        <tbody>{LIBS.map(([n, l, u]) => <tr key={n}><td><a href={u} target="_blank" rel="noreferrer">{n}</a></td><td>{l}</td></tr>)}</tbody></table>
      <h2>미리 학습된 모델</h2>
      <table className="rec-table"><thead><tr><th>모델</th><th>쓰는 곳</th><th>라이선스</th></tr></thead>
        <tbody>{MODELS.map(([n, w, l, u]) => <tr key={n}><td><a href={u} target="_blank" rel="noreferrer">{n}</a></td><td>{w}</td><td>{l}</td></tr>)}</tbody></table>
      <h2>이 도구의 코드와 활동</h2>
      <p>AI 블록 스튜디오의 코드, 활동, 문제, 예제 데이터는 저작권자가 모든 권리를 가집니다(저장소의 LICENSE 참고). 예제 데이터는 수업용으로 만든 가상 데이터예요.</p>
    </div>
  );
}
