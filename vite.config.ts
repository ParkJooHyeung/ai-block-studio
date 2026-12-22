import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { cpSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { resolve } from 'node:path';

/** 공개 사전학습 모델(Transformers.js)용 ONNX 실행 파일을 CDN 대신 우리 사이트에서 준다 (학교망에서 cdn.jsdelivr.net 이 막혀도 되게) */
const ORT_HF = resolve(__dirname, 'node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist');
function ortHf(): Plugin {
  return {
    name: 'ort-hf',
    apply: 'build',
    closeBundle() {
      if (!existsSync(ORT_HF)) return;
      const out = resolve(__dirname, 'dist/ort-hf');
      mkdirSync(out, { recursive: true });
      for (const f of readdirSync(ORT_HF)) if (/^ort-wasm-simd-threaded(\.(asyncify|jsep))?\.(mjs|wasm)$/.test(f)) cpSync(resolve(ORT_HF, f), resolve(out, f));
    },
  };
}

export default defineConfig({
  plugins: [react(), ortHf()],
  base: './',
  server: { host: true, port: 5173 },
});
