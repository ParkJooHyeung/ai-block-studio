/// <reference lib="webworker" />
/** 바로 쓸 수 있는 Worker 진입점. Vite: new Worker(new URL('@ml-edu/engine/src/worker/engine.worker.ts', import.meta.url), { type: 'module' }) */
import { exposeEngine } from './host';
exposeEngine();
