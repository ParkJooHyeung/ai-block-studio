import { describe, expect, it } from 'vitest';
import { ExampleClassifier, sketchToVector, generateCards, greenAppleTest, soundFeatures, synthSound, noiseToPicture, picture, TreeModel, KNNModel, CARD_KINDS } from '../src';

const circle = (cx: number, cy: number, r: number): [number, number][] => Array.from({ length: 30 }, (_, i) => [cx + r * Math.cos((i / 29) * 2 * Math.PI), cy + r * Math.sin((i / 29) * 2 * Math.PI)]);
const tri = (cx: number, cy: number, r: number): [number, number][] => [[cx, cy - r], [cx + r, cy + r], [cx - r, cy + r], [cx, cy - r]];

describe('v0.9.7 초등: 그린 그림', () => {
  it('어디에 얼마나 크게 그려도 같은 그림이 된다', () => {
    const a = sketchToVector({ strokes: [circle(100, 100, 50)] });
    const b = sketchToVector({ strokes: [circle(400, 300, 120)] });
    const diff = a.reduce((s, v, i) => s + Math.abs(v - b[i]), 0) / a.length;
    expect(diff).toBeLessThan(0.05);
    expect(a.length).toBe(256);
  });
  it('캔버스 RGBA 를 읽는다 (흰 바탕 검은 선)', () => {
    const W = 50, d = new Uint8ClampedArray(W * W * 4).fill(255);
    for (let x = 10; x < 40; x++) for (const y of [10, 11, 38, 39]) { const i = (y * W + x) * 4; d[i] = d[i + 1] = d[i + 2] = 0; }
    const v = sketchToVector({ data: d, width: W, height: W });
    expect(Math.max(...v)).toBeGreaterThan(0.5);
  });
  it('예시 몇 개로 바로 맞히고, 예시 하나씩 빼서 스스로 채점한다', () => {
    const c = new ExampleClassifier();
    for (let i = 0; i < 4; i++) { c.add(sketchToVector({ strokes: [circle(50 + i * 7, 50, 30 + i * 5)] }), '동그라미'); c.add(sketchToVector({ strokes: [tri(50, 50 + i * 4, 30 + i * 6)] }), '세모'); }
    expect(c.predict(sketchToVector({ strokes: [circle(0, 0, 10)] })).label).toBe('동그라미');
    expect(c.predict(sketchToVector({ strokes: [tri(9, 9, 99)] })).label).toBe('세모');
    expect(c.selfCheck().correct).toBe(8);
    expect(c.counts()).toEqual({ 동그라미: 4, 세모: 4 });
  });
  it('shape_doodles: 예시가 많을수록 시험 정답 수가 는다 (E3), 시간은 1초 안', () => {
    const t0 = Date.now();
    const train = generateCards('shape_doodles', { n: 60 }), test = generateCards('shape_doodles', { n: 30, seed: 99 });
    const tests = test.dataset.rows.map((r) => ({ x: r.x, label: test.dataset.classNames![r.y as number] }));
    const acc = (m: number) => { const c = new ExampleClassifier(); train.dataset.rows.slice(0, m).forEach((r) => c.add(r.x, train.dataset.classNames![r.y as number])); return c.score(tests).correct; };
    const few = acc(3), many = acc(60);
    expect(many).toBeGreaterThanOrEqual(26);
    expect(many).toBeGreaterThan(few);
    expect(Date.now() - t0).toBeLessThan(1000);
  });
});

describe('v0.9.7 초등: 소리', () => {
  it('손뼉·휘파람 예시 3개씩으로 새 소리 10개 중 9개 이상', () => {
    const c = new ExampleClassifier({ standardize: true });
    for (let s = 1; s <= 3; s++) { c.add(soundFeatures(synthSound('clap', { seed: s })), '손뼉'); c.add(soundFeatures(synthSound('whistle', { seed: s })), '휘파람'); }
    const tests = [...Array(5)].flatMap((_, i) => [{ x: soundFeatures(synthSound('clap', { seed: 50 + i })), label: '손뼉' }, { x: soundFeatures(synthSound('whistle', { seed: 50 + i })), label: '휘파람' }]);
    expect(c.score(tests).correct).toBeGreaterThanOrEqual(9);
  });
  it('특징 17개, 같은 시드는 같은 소리', () => {
    expect(soundFeatures(synthSound('quiet'))).toHaveLength(17);
    expect(synthSound('clap', { seed: 3 })).toEqual(synthSound('clap', { seed: 3 }));
  });
});

describe('v0.9.7 초등: 노이즈 → 그림, 카드', () => {
  it('처음은 노이즈, 끝은 그림 그대로', () => {
    const { frames, noiseLeft } = noiseToPicture('heart', { steps: 10 });
    expect(frames).toHaveLength(11);
    expect(Array.from(frames[10])).toEqual(Array.from(picture('heart')));
    expect(noiseLeft[0]).toBe(1);
    expect(noiseLeft[10]).toBe(0);
    for (const p of ['star', 'smile', 'house'] as const) expect(picture(p).reduce((a, b) => a + b, 0)).toBeGreaterThan(40);
  });
  it('카드 3종: 시드 고정, fruit_cards 는 트리로 잘 나뉜다', async () => {
    for (const k of CARD_KINDS) expect(generateCards(k).dataset.rows).toEqual(generateCards(k).dataset.rows);
    const f = generateCards('fruit_grape_cards');
    const t = new TreeModel({ maxDepth: 2 }); await t.fit(f.dataset);
    expect((await t.evaluate(f.dataset)).accuracy).toBeGreaterThan(0.95);
  });
  it('E9: 빨간 사과만 배우면 초록 사과를 많이 틀리고, 초록 사과를 섞으면 고쳐진다', async () => {
    const test = greenAppleTest(10);
    const acc = async (green: number) => { const m = new KNNModel({ k: 3 }); await m.fit(generateCards('apple_cards', { n: 40, greenShare: green }).dataset); return (await m.evaluate(test.dataset)).accuracy!; };
    const biased = await acc(0), fixed = await acc(0.5);
    expect(biased).toBeLessThan(0.5);
    expect(fixed).toBeGreaterThan(0.8);
  });
});

describe('v0.9.7 초등: 그리기 판 ImageDataset 을 KNN·신경망이 그대로 받는다', () => {
  const W = 28;
  const draw = (f: (x: number, y: number) => boolean) => { const d = new Uint8ClampedArray(W * W * 4); for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) { const i = (y * W + x) * 4; const on = f(x, y); d[i] = d[i + 1] = d[i + 2] = on ? 0 : 255; d[i + 3] = 255; } return { width: W, height: W, data: d }; };
  const ring = (r: number, cx = 14, cy = 14) => draw((x, y) => Math.abs(Math.hypot(x - cx, y - cy) - r) < 1.2);
  const bar = (h: number, x0 = 6) => draw((x, y) => (y > 14 - h && y < 14 + h && Math.abs(x - 14) < 1.5) || (Math.abs(y - (14 + h)) < 1.2 && x > x0 && x < 28 - x0));
  const ds: any = { kind: 'image', name: '그린 그림', classes: [{ name: '동그라미', samples: [ring(5), ring(8), ring(10, 13, 13), ring(6, 16, 12)] }, { name: '막대', samples: [bar(6), bar(9), bar(11, 4), bar(7, 8)] }] };
  it('KNN: 학습·평가·그림으로 예측, 시험 예시별 맞힘 목록', async () => {
    const m = new KNNModel({ k: 1 });
    await m.fit(ds);
    expect((await m.predict(ring(7) as any)).label).toBe('동그라미');
    expect((await m.predict(bar(10) as any)).label).toBe('막대');
    const ev = await m.evaluate({ ...ds, classes: [{ name: '동그라미', samples: [ring(9)] }, { name: '막대', samples: [bar(8)] }] });
    expect(ev.accuracy).toBe(1);
    expect(ev.items).toEqual([{ index: 0, label: 0, predicted: 0, correct: true }, { index: 1, label: 1, predicted: 1, correct: true }].map((x) => expect.objectContaining(x)));
  });
  it('작은 신경망도 받는다 (30초 안, 실제로는 1초 안)', async () => {
    const { MLPModel } = await import('../src');
    const t0 = Date.now();
    const m = new MLPModel({ layers: [{ units: 16, activation: 'relu' }], seed: 1 });
    await m.fit(ds, { epochs: 50 });
    expect((await m.predict(ring(7) as any)).label).toBe('동그라미');
    expect(Date.now() - t0).toBeLessThan(5000);
  });
});
