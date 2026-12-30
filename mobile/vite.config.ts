import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { cpSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';

const here = import.meta.dirname;
const root = resolve(here, '..');
const out = resolve(here, 'www');

/** 앱에 필요한 것만 남긴다: ONNX 실행 파일은 ort-hf 에 한 벌만 두고, 웹 전용 파일은 뺀다 */
function appAssets(): Plugin {
  return {
    name: 'app-assets',
    apply: 'build',
    closeBundle() {
      const from = resolve(root, 'node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist');
      mkdirSync(resolve(out, 'ort-hf'), { recursive: true });
      for (const f of readdirSync(from)) if (/^ort-wasm-simd-threaded(\.asyncify)?\.(mjs|wasm)$/.test(f)) cpSync(resolve(from, f), resolve(out, 'ort-hf', f));
      // 엔진이 wasmPaths 를 ort-hf 로 정하므로 번들러가 따로 넣은 사본은 쓰이지 않는다
      for (const f of readdirSync(resolve(out, 'assets'))) if (/\.asyncify-.*\.wasm$/.test(f)) rmSync(resolve(out, 'assets', f));
      for (const f of ['sw.js', 'manifest.webmanifest']) rmSync(resolve(out, f), { force: true });
    },
  };
}

export default defineConfig({
  root: here,
  base: './',
  publicDir: resolve(root, 'public'),
  plugins: [react(), appAssets()],
  build: { outDir: out, emptyOutDir: true, chunkSizeWarningLimit: 6000 },
  server: { host: true, port: 5174, fs: { allow: [root] } },
});
