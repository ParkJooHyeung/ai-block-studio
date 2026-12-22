import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import jpeg from 'jpeg-js';
import {
  CNNModel,
  MLPModel,
  RecurrentModel,
  YoloModel,
  configureYolox,
  createEngine,
  generateDetection,
  generatePatches,
  generateSequenceTask,
  generateShapes,
  iou,
  matchDetections,
  nms,
  scanWindows,
  shiftPixels,
  splitAny,
  textToSequences,
} from '../src';
import { exposeEngine, createWorkerEngine } from '../src/worker';
import { sample } from './helpers';

const here = dirname(fileURLToPath(import.meta.url));

describe('v0.4 상자 계산 (T5)', () => {
  it('IoU: 콘텐츠 퀴즈 값', () => {
    const b = (x: number, y: number, w: number, h: number) => ({ x, y, w, h, cls: 0 });
    expect(iou(b(0, 0, 10, 10), b(5, 0, 10, 10))).toBeCloseTo(1 / 3, 6); // T5-q1
    expect(iou(b(0, 0, 20, 20), b(0, 0, 10, 10))).toBeCloseTo(0.25, 6); // T5-q3
    expect(iou(b(0, 0, 1, 1), b(2, 2, 1, 1))).toBe(0);
  });
  it('NMS 는 가장 확신하는 상자만 남기고, 다른 클래스·먼 상자는 남긴다', () => {
    const boxes = [
      { x: 0, y: 0, w: 0.2, h: 0.2, cls: 0, score: 0.9 },
      { x: 0.02, y: 0.01, w: 0.2, h: 0.2, cls: 0, score: 0.8 },
      { x: 0.02, y: 0.01, w: 0.2, h: 0.2, cls: 1, score: 0.7 },
      { x: 0.6, y: 0.6, w: 0.2, h: 0.2, cls: 0, score: 0.6 },
      { x: 0.6, y: 0.0, w: 0.2, h: 0.2, cls: 0, score: 0.2 },
    ];
    const kept = nms(boxes, { iou: 0.5, score: 0.3 });
    expect(kept.map((b) => b.score)).toEqual([0.9, 0.7, 0.6]);
    expect(nms(boxes, { iou: 0.5, perClass: false, score: 0.3 }).map((b) => b.score)).toEqual([0.9, 0.6]);
  });
  it('matchDetections: 정밀도·재현율·평균 IoU', () => {
    const truth = [
      { x: 0, y: 0, w: 0.2, h: 0.2, cls: 0 },
      { x: 0.5, y: 0.5, w: 0.2, h: 0.2, cls: 1 },
    ];
    const pred = [
      { x: 0, y: 0, w: 0.2, h: 0.2, cls: 0, score: 0.9 },
      { x: 0.5, y: 0.5, w: 0.2, h: 0.2, cls: 0, score: 0.8 }, // 클래스 틀림
    ];
    const m = matchDetections([pred], [truth], 0.5);
    expect([m.tp, m.fp, m.fn]).toEqual([1, 1, 1]);
    expect(m.precision).toBe(0.5);
    expect(m.recall).toBe(0.5);
    expect(m.meanIoU).toBeCloseTo(1, 6);
  });
});

describe('v0.4 그림 데이터', () => {
  it('도형·조각·탐지 장면 생성, 밀기, 나누기', () => {
    const s = generateShapes({ n: 30, size: 16 });
    expect(s.rows).toHaveLength(30);
    expect(s.rows[0].x).toHaveLength(256);
    expect(s.classNames).toEqual(['동그라미', '네모', '세모']);
    const p = generatePatches({ n: 40 });
    expect(p.classNames[0]).toBe('배경');
    expect(p.rows.filter((r) => r.y === 0)).toHaveLength(10);
    const d = generateDetection({ n: 20 });
    for (const r of d.rows) {
      expect(r.boxes!.length).toBeGreaterThan(0);
      for (const b of r.boxes!) expect(b.x >= 0 && b.y >= 0 && b.x + b.w <= 1.0001 && b.y + b.h <= 1.0001).toBe(true);
    }
    // 밀기: 픽셀 합은 같거나 줄고(밖으로 밀려남), 상자도 함께 움직인다
    const sh = shiftPixels(d, 3, 2);
    const sum = (a: ArrayLike<number>) => Array.from(a).reduce((x, y) => x + y, 0);
    expect(sum(sh.rows[0].x)).toBeLessThanOrEqual(sum(d.rows[0].x) + 1e-6);
    const { train, test } = splitAny(s, 0.8);
    expect(train.rows.length + test.rows.length).toBe(30);
    expect(test.rows.filter((r) => r.y === 0)).toHaveLength(2);
  });
});

describe('v0.4 T3 지름길 신경망 (mlp shortcut)', () => {
  it('지름길 신경망의 기울기가 숫자 미분과 같다', () => {
    const d = sample('spiral_300');
    const m = new MLPModel({ layers: [{ units: 6, activation: 'tanh' }, { units: 6, activation: 'sigmoid' }, { units: 6, activation: 'relu' }], shortcut: true, seed: 3 });
    (m as any).build(d);
    const net = (m as any).net;
    const X = d.rows.slice(0, 8).map((r) => r.x);
    const Y = d.rows.slice(0, 8).map((r) => r.y);
    const { gW } = net.gradients([0, 1, 2, 3, 4, 5, 6, 7], X, Y);
    const L = () => net.loss(X, Y).loss;
    let worst = 0;
    for (let l = 0; l < net.W.length; l++)
      for (const i of [0, 5, net.W[l].length - 1]) {
        const w = net.W[l];
        const o = w[i];
        w[i] = o + 1e-5;
        const a = L();
        w[i] = o - 1e-5;
        const b = L();
        w[i] = o;
        worst = Math.max(worst, Math.abs((a - b) / 2e-5 - gW[l][i]));
      }
    expect(worst).toBeLessThan(1e-6);
  });
  it('깊이 20, sigmoid: 지름길이 없으면 첫 층 기울기가 사라진다 (콘텐츠 T3 기준과 같은 경향)', async () => {
    const d = sample('spiral_300');
    const layers = (act: 'sigmoid') => [{ units: 16, activation: 'tanh' as const }, ...Array.from({ length: 20 }, () => ({ units: 16, activation: act }))];
    const plain = new MLPModel({ layers: layers('sigmoid'), learningRate: 0.01 });
    const res = new MLPModel({ layers: layers('sigmoid'), learningRate: 0.01, shortcut: true });
    await plain.step(d);
    await res.step(d);
    const pi = await plain.inspect();
    const ri = await res.inspect();
    expect(pi.firstGradNorms![1].norm).toBeLessThan(1e-8);
    expect(ri.firstGradNorms![1].norm).toBeGreaterThan(0.01);
    expect(ri.firstGradNorms![1].layer).toBe('은닉2(+지름길)');
    expect(ri.gradHistory).toHaveLength(1);
    expect(ri.gradNorms).toHaveLength(22);
  });
});

describe('v0.4 순환 모델 (T9 RNN, T10 LSTM)', () => {
  it('시간 역전파 기울기가 숫자 미분과 같다 (rnn·lstm, next·classify)', () => {
    for (const type of ['rnn', 'lstm'] as const)
      for (const task of ['next', 'classify'] as const) {
        const d = task === 'next' ? textToSequences(['오늘은 학교에 간다'], { window: 12 }) : generateSequenceTask('remember_first', { n: 4, length: 6 });
        const m = new RecurrentModel(type, { hidden: 5, seed: 2 });
        (m as any).bind(d, 't');
        const seq = d.sequences[0];
        const label = task === 'classify' ? d.labels![0] : undefined;
        const zeros = () => (m as any).zeros(d.vocab.length, (m as any).outSize(d));
        const gr = zeros();
        (m as any).backward(seq, label, gr);
        const lossOf = () => (m as any).backward(seq, label, zeros())[0];
        const p = (m as any).p;
        let worst = 0;
        for (const k of ['Wx', 'Wh', 'b', 'Wy', 'by'])
          for (const i of [0, 3, p[k].length - 1]) {
            const o = p[k][i];
            p[k][i] = o + 1e-5;
            const a = lossOf();
            p[k][i] = o - 1e-5;
            const b = lossOf();
            p[k][i] = o;
            worst = Math.max(worst, Math.abs((a - b) / 2e-5 - gr[k][i]));
          }
        expect(worst, `${type} ${task}`).toBeLessThan(1e-6);
      }
  });

  it('글자 모델: 학습하면 손실이 줄고, 이어 쓰기와 다음 글자 확률을 준다', async () => {
    const lines = ['오늘은 학교에 간다.', '오늘은 집에 간다.', '내일은 학교에 간다.', '나는 사과를 먹었다.'];
    const d = textToSequences(lines);
    expect(d.vocab).toContain('\n');
    const m = new RecurrentModel('rnn', { hidden: 24, learningRate: 0.02 });
    const first = await m.step(d);
    let last = first;
    for (let e = 0; e < 60; e++) last = await m.step(d);
    expect(last.loss!).toBeLessThan(first.loss! * 0.5);
    const text = await m.generate!('오늘', 8, { temperature: 0.2, seed: 1 });
    // generate 는 이어 쓴 부분만 돌려준다
    expect(text).toBe('은 학교에 간다');
    const ins = await m.inspect({ statesFor: '오늘은' });
    expect(ins.states).toHaveLength(3);
    expect(ins.nextProbs!.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
  });

  it('remember_first 는 콘텐츠 정의(첫 글자 4종, 뒤 8종 전체)와 같다', () => {
    const d = generateSequenceTask('remember_first', { n: 400, length: 20, seed: 3 });
    expect(d.classNames).toEqual(['가', '나', '다', '라']);
    expect(d.sequences.every((s, i) => s.length === 20 && s[0] === d.labels![i])).toBe(true);
    expect(d.sequences.some((s) => s.slice(1).some((t) => t < 4))).toBe(true);
    expect(generateSequenceTask('remember_first', { n: 40, length: 20, easy: true }).sequences.every((s) => s.slice(1).every((t) => t >= 4))).toBe(true);
    expect(d.distances![0]).toBe(19);
    const mx = generateSequenceTask('remember_first', { n: 400, length: 20, mixed: true });
    expect(new Set(mx.distances).size).toBeGreaterThan(10);
    expect(Math.max(...mx.distances!)).toBe(19);
    expect(mx.sequences.every((q, i) => q.length - 1 === mx.distances![i])).toBe(true);
  });

  it('LSTM: 첫 글자 기억(L=12)을 배우고 게이트·시간별 기울기를 보여 준다', async () => {
    const d = generateSequenceTask('remember_first', { n: 1000, length: 12, seed: 3 });
    const { train, test } = splitAny(d, 0.8, 1);
    const m = new RecurrentModel('lstm', { hidden: 12, batchSize: 50 });
    for (let e = 0; e < 6; e++) await m.step(train);
    const ev = await m.evaluate(test);
    expect(ev.accuracy!).toBeGreaterThan(0.9);
    expect(ev.byDistance![0].distance).toBe(11);
    const ins = await m.inspect({ statesFor: d.sequences[0], labelFor: d.labels![0] } as any);
    expect(ins.gates).toHaveLength(12);
    expect(ins.gates![0].forget).toHaveLength(12);
    expect(ins.memory).toHaveLength(12);
    expect(ins.gradThroughTime).toHaveLength(12);
  });

  it('괄호 과제는 맞음·틀림이 반반이다', () => {
    const d = generateSequenceTask('brackets', { n: 100, length: 10 });
    expect(d.classNames).toEqual(['틀림', '맞음']);
    expect(d.labels!.filter((y) => y === 1)).toHaveLength(50);
  });
});

describe('v0.4 합성곱 (T1 LeNet, T3, T5, T7) — TF.js CPU, 작게', () => {
  it('CNN: 도형 분류를 배우고 층 요약·필터·특징맵·기울기를 준다', async () => {
    const d = generateShapes({ n: 180, size: 12, seed: 4 });
    const { train, test } = splitAny(d, 0.8);
    const m = new CNNModel({
      blocks: [{ kind: 'conv', filters: 4, kernel: 3 }, { kind: 'pool', size: 2 }, { kind: 'flatten' }, { kind: 'dense', units: 16 }],
      learningRate: 0.01,
    });
    for (let e = 0; e < 6; e++) await m.step(train);
    const ev = await m.evaluate(test);
    expect(ev.accuracy!).toBeGreaterThan(0.6);
    const ins = await m.inspect({ featureMapsFor: Array.from(test.rows[0].x) });
    expect(ins.layers!.map((l) => l.name)).toEqual(['conv1', 'pool1', 'flatten1', 'dense1', 'out']);
    expect(ins.layers![0].label).toBe('합성곱1');
    expect(ins.totalParams).toBe(4 * 9 + 4 + (6 * 6 * 4) * 16 + 16 + 16 * 3 + 3);
    expect(ins.filters).toHaveLength(4);
    expect(ins.featureMaps![0].maps).toHaveLength(4);
    expect(ins.featureMaps![0].maps[0]).toHaveLength(12);
    expect(ins.gradNorms!.map((g) => g.layer)).toEqual(['conv1', 'dense1', 'out']);
    expect(ins.firstGradNorms!.length).toBe(3);
    m.dispose();
  }, 120000);

  it('잔차 블록: 지름길이 있으면 맞춤·더하기 층이 생긴다', async () => {
    const d = generateShapes({ n: 12, size: 8 });
    const m = new CNNModel({ blocks: [{ kind: 'conv', filters: 2, kernel: 3 }, { kind: 'residual', filters: 3, shortcut: true, repeat: 2 }, { kind: 'flatten' }] });
    await m.step(d);
    const names = (await m.inspect()).layers!.map((l) => l.name);
    expect(names).toContain('res1_proj');
    expect(names).toContain('res1_add');
    expect(names).toContain('res2_add');
    expect(names).not.toContain('res2_proj');
    m.dispose();
  }, 60000);

  it('창 훑기: 창 수와 열지도 크기 (64×64, 창 20, 간격 4 → 12×12 = 144)', async () => {
    const d = generatePatches({ n: 40, size: 20 });
    const m = new CNNModel({ blocks: [{ kind: 'conv', filters: 2, kernel: 3 }, { kind: 'pool', size: 2 }, { kind: 'flatten' }] });
    await m.step(d);
    const scene = generateDetection({ n: 1 }).rows[0];
    const r = await scanWindows(m, scene, { window: 20, stride: 4, targetClass: 1, score: 0 });
    expect(r.checked).toBe(144);
    expect(r.heat).toHaveLength(12);
    expect(r.heat[0]).toHaveLength(12);
    m.dispose();
  }, 60000);

  it('YOLO 격자 탐지기: 손실이 줄고 칸별 예측과 상자를 낸다', async () => {
    const d = generateDetection({ n: 24, size: 32, maxObjects: 2 });
    const y = new YoloModel({ grid: 4, blocks: [{ kind: 'conv', filters: 4, kernel: 3 }, { kind: 'pool', size: 2 }, { kind: 'conv', filters: 8, kernel: 3 }, { kind: 'pool', size: 2 }], learningRate: 0.01 });
    const a = await y.step(d);
    let b = a;
    for (let e = 0; e < 4; e++) b = await y.step(d);
    expect(b.loss!).toBeLessThan(a.loss!);
    const ins = await y.inspect({ gridFor: Array.from(d.rows[0].x) });
    expect(ins.cells).toHaveLength(4);
    expect(ins.cells![0]).toHaveLength(4);
    const raw = await y.detect!(Array.from(d.rows[0].x), { score: 0, nms: false });
    expect(raw).toHaveLength(16);
    const ev = await y.evaluate(d);
    expect(ev).toHaveProperty('precision');
    expect(ev).toHaveProperty('meanIoU');
    y.dispose();
  }, 120000);
});

describe('v0.4 YOLOX-nano 사전학습 탐지 (onnxruntime-web, wasm)', () => {
  it('강아지 사진에서 개·자전거·자동차를 찾는다', async () => {
    const jpg = jpeg.decode(readFileSync(join(here, 'fixtures/images/dog.jpg')), { useTArray: true });
    const model = readFileSync(join(here, '../../public/models/yolox_nano.onnx'));
    configureYolox({ modelData: new Uint8Array(model) });
    const engine = createEngine();
    const r = await engine.detect({ width: jpg.width, height: jpg.height, data: new Uint8ClampedArray(jpg.data.buffer) }, { score: 0.5 });
    const labels = r.boxes.map((b) => b.label);
    expect(labels).toContain('개');
    expect(labels).toContain('자전거');
    expect(labels.some((l) => l === '자동차' || l === '트럭')).toBe(true);
    const dog = r.boxes.find((b) => b.label === '개')!;
    // 개는 사진 왼쪽 아래
    expect(dog.x).toBeLessThan(0.4);
    expect(dog.y + dog.h).toBeGreaterThan(0.7);
    expect(r.candidates).toBeGreaterThanOrEqual(r.boxes.length);
  }, 60000);
});

describe('v0.4 Worker 왕복', () => {
  it('새 데이터·순환 모델·상자 계산이 워커 너머로 같다', async () => {
    const ch = new MessageChannel();
    exposeEngine({}, ch.port1 as any, createEngine());
    ch.port1.start();
    ch.port2.start();
    const engine = createWorkerEngine(ch.port2 as any);
    const d = await engine.generateSequenceTask('remember_first', { n: 60, length: 6 });
    expect(d.kind).toBe('sequence');
    const m = await engine.createModel('lstm', { hidden: 6 });
    const s = await m.fit(d, { epochs: 2 });
    expect(s.epoch).toBe(2);
    const p = await m.predict(d.sequences[0]);
    expect(p.probs).toHaveLength(4);
    const t = await engine.textToSequences('가나다\n가나라');
    const g = await engine.createModel('rnn', { hidden: 4 });
    await g.fit(t, { epochs: 1 });
    expect(typeof (await g.generate!('가', 3, { seed: 1 }))).toBe('string');
    const px = await engine.generatePixels('patches', { n: 8 });
    expect(px.classNames[0]).toBe('배경');
    expect(engine.iou({ x: 0, y: 0, w: 1, h: 1, cls: 0 }, { x: 0, y: 0, w: 1, h: 1, cls: 0 })).toBe(1);
    ch.port1.close();
    ch.port2.close();
  }, 60000);
});
