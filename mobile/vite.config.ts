import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { cpSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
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
      // 앱의 내장 서버는 확장자 없는 주소를 화면 주소로 보고 index.html 을 준다. 모델 조각 파일에 .bin 을 붙인다
      const net = resolve(out, 'models/mobilenet_v2_1.0_224');
      const spec = JSON.parse(readFileSync(resolve(net, 'model.json'), 'utf8')) as { weightsManifest: { paths: string[] }[] };
      for (const g of spec.weightsManifest) g.paths = g.paths.map((f) => { renameSync(resolve(net, f), resolve(net, `${f}.bin`)); return `${f}.bin`; });
      writeFileSync(resolve(net, 'model.json'), JSON.stringify(spec));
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
