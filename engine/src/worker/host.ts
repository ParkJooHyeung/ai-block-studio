import { createEngine, type EngineOptions } from '../engine';
import { EngineError } from '../core/errors';
import type { MLEngine, ModelHandle } from '../types';
import { isDataRef, type Req, type Res } from './protocol';

interface Port {
  postMessage(m: unknown): void;
  addEventListener(t: 'message', l: (e: MessageEvent) => void): void;
}

/**
 * Worker 안에서 호출: 엔진을 메시지로 노출한다.
 *   // engine.worker.ts
 *   import { exposeEngine } from '@ml-edu/engine/worker';
 *   exposeEngine();
 */
export function exposeEngine(opts: EngineOptions = {}, port: Port = self as unknown as Port, engine: MLEngine = createEngine(opts)) {
  const models = new Map<number, ModelHandle>();
  const data = new Map<number, unknown>();
  const aborts = new Map<number, AbortController>();
  let nextHandle = 1;
  const post = (m: Res) => port.postMessage(m);
  const deref = (v: unknown): unknown => {
    if (isDataRef(v)) {
      const d = data.get(v.__dataRef);
      if (!d) throw new EngineError('NO_DATA', '데이터를 찾을 수 없어요. 데이터 블록을 다시 실행하세요.');
      return d;
    }
    if (v && typeof v === 'object' && !Array.isArray(v) && !ArrayBuffer.isView(v)) {
      const o: Record<string, unknown> = {};
      for (const [k, x] of Object.entries(v)) o[k] = deref(x);
      return o;
    }
    return v;
  };

  port.addEventListener('message', async (e: MessageEvent) => {
    const req = e.data as Req;
    try {
      if (req.op === 'abort') {
        aborts.get(req.target)?.abort();
        return;
      }
      if (req.op === 'putData') {
        data.set(req.dataId, req.data);
        post({ id: req.id, ok: true, value: null });
        return;
      }
      const args = req.args.map(deref);
      if (req.op === 'engine') {
        if (req.method === 'createModel' || req.method === 'pretrained') {
          const m = req.method === 'pretrained' ? await engine.pretrained(args[0] as any) : await engine.createModel(args[0] as any, args[1] as any);
          const h = nextHandle++;
          models.set(h, m);
          post({ id: req.id, ok: true, value: { handle: h, type: m.type, config: m.config } });
          return;
        }
        if (req.method === 'dropData') {
          data.delete(args[0] as number);
          post({ id: req.id, ok: true, value: null });
          return;
        }
        const fn = (engine as any)[req.method];
        if (typeof fn !== 'function') throw new EngineError('UNKNOWN_STEP', `엔진에 '${req.method}' 기능이 없어요.`);
        post({ id: req.id, ok: true, value: await fn.apply(engine, args) });
        return;
      }
      const m = models.get(req.handle);
      if (!m) throw new EngineError('BAD_CONFIG', '모델을 찾을 수 없어요. 모델 블록을 다시 실행하세요.');
      if (req.method === 'fit') {
        const ac = new AbortController();
        aborts.set(req.id, ac);
        const o = (args[1] ?? {}) as Record<string, unknown>;
        try {
          const v = await m.fit(args[0] as any, {
            epochs: o.epochs as number,
            validation: o.validation as any,
            signal: ac.signal,
            onStep: (s) => post({ id: req.id, event: 'step', value: s }),
          });
          post({ id: req.id, ok: true, value: v });
        } finally {
          aborts.delete(req.id);
        }
        return;
      }
      if (req.method === 'dispose') {
        m.dispose();
        models.delete(req.handle);
        post({ id: req.id, ok: true, value: null });
        return;
      }
      const fn = (m as any)[req.method];
      if (typeof fn !== 'function') throw new EngineError('UNKNOWN_STEP', `모델에 '${req.method}' 기능이 없어요.`);
      // 오래 걸리는 강화학습은 걸음마다 진행 알림 (화면의 진행 막대·보상 곡선)
      if (req.method === 'trainRL') args[1] = { ...((args[1] as object) ?? {}), onStep: (s: unknown) => post({ id: req.id, event: 'step', value: s }) };
      const value = await fn.apply(m, args);
      post({ id: req.id, ok: true, value: req.method === 'configure' ? m.config : value });
    } catch (err) {
      const ee = err as EngineError;
      post({ id: req.id, ok: false, error: { code: ee.code, message: ee.message ?? String(err), detail: ee.detail } });
    }
  });
}
