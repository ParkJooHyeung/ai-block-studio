import { describe, expect, it } from 'vitest';
import { exposeEngine, createWorkerEngine } from '../src/worker';
import { createEngine } from '../src';
import { loadDataset } from './helpers';

function pair() {
  const ch = new MessageChannel();
  const loader = async (id: string) => loadDataset(id);
  exposeEngine({}, ch.port1 as any, createEngine({ sampleLoader: loader }));
  ch.port1.start();
  ch.port2.start();
  return { engine: createWorkerEngine(ch.port2 as any), close: () => (ch.port1.close(), ch.port2.close()) };
}

describe('N1 Worker 래퍼 (MessageChannel 로 흉내)', () => {
  it('메인 스레드와 같은 결과 + onStep 전달 + 멈춤', async () => {
    const { engine, close } = pair();
    const study = await engine.loadSample('study');
    const m = await engine.createModel('linear', { learningRate: 0.1 });
    const steps: number[] = [];
    const last = await m.fit(study, { epochs: 50, onStep: (s) => steps.push(s.loss!) });
    expect(steps.length).toBe(50);
    expect(last.loss!).toBeCloseTo(35.77, 1);
    const ins = await m.inspect({ lossSurface: { data: study, wMin: 0, wMax: 20, bMin: 0, bMax: 40, resolution: 5 } });
    expect(ins.lossSurface!.length).toBe(5);

    const sp = await engine.loadSample('spiral_300');
    const mlp = await engine.createModel('mlp', { layers: [{ units: 8, activation: 'relu' }] });
    const ac = new AbortController();
    let n = 0;
    await mlp.fit(sp, { epochs: 1000, signal: ac.signal, onStep: () => ++n === 3 && ac.abort() });
    expect(n).toBeLessThan(1000);
    close();
  });

  it('오류가 EngineError 로 돌아온다', async () => {
    const { engine, close } = pair();
    const m = await engine.createModel('knn', { k: 3 });
    await expect(m.predict([1, 2])).rejects.toMatchObject({ code: 'NOT_TRAINED', name: 'EngineError' });
    await expect(engine.createModel('knn', { k: -1 })).rejects.toThrow(/K 값은/);
    close();
  });
});
