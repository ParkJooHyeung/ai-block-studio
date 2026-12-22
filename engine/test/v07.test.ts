import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  audioToPixels, CaptionerModel, captionPairs, CLIPModel, DETRModel, digitCaptions, FlowModel, generateDetection, generateSequenceTask, generateShapeCaptions,
  generateVideoShapes, glossaryDocs, hungarian, melSpectrogram, motionScore, ragEval, ragIndex, ragSearch, shapeCaption, spacetimePatches, spiral, SSMModel,
  synthSpeech, VideoDiffusionModel,
} from '../src';
import type { PixelDataset } from '../src';

const T = 180000;
const here = join(__dirname, 'fixtures');

/** 숫자 데이터 대신: 숫자마다 다른 무늬 (8×8) + 노이즈 */
function fakeDigits(n: number): PixelDataset {
  let s = 1;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const tpl = Array.from({ length: 10 }, () => Array.from({ length: 64 }, () => (r() > 0.6 ? 1 : 0)));
  const rows = Array.from({ length: n }, (_, i) => ({ x: tpl[i % 10].map((v) => Math.min(1, Math.max(0, v + (r() - 0.5) * 0.3))), y: i % 10 }));
  return { kind: 'pixels', name: '가짜 숫자', width: 8, height: 8, channels: 1, classNames: Array.from({ length: 10 }, (_, i) => String(i)), rows };
}

describe('v0.7 데이터', () => {
  it('RAG: 용어 사전에서 질문의 답 용어를 위 3개 안에 찾는다', () => {
    const g = JSON.parse(readFileSync(join(here, 'glossary.json'), 'utf8'));
    const qs = JSON.parse(readFileSync(join(here, 'rag-questions.json'), 'utf8'));
    const idx = ragIndex(glossaryDocs(g));
    const hits = ragSearch(idx, qs[0].q, 3);
    expect(hits).toHaveLength(3);
    const ev = ragEval(idx, qs, [1, 3]);
    expect(ev.hitAtK[3]).toBeGreaterThanOrEqual(0.9);
  });

  it('소리: 멜 스펙트로그램 크기, 합성 말소리 → 그림 데이터', () => {
    const sr = 16000;
    const tone = Float32Array.from({ length: sr }, (_, i) => Math.sin((2 * Math.PI * 440 * i) / sr));
    const m = melSpectrogram({ samples: tone, sampleRate: sr }, { melBins: 40 });
    expect(m.melBins).toBe(40);
    expect(m.frames).toBe(98); // (16000 − 400) / 160 + 1
    // 440Hz 는 낮은 칸 쪽이 가장 세다
    const f = m.mel[10];
    expect(f.indexOf(Math.max(...f))).toBeLessThan(15);
    const clips = synthSpeech({ n: 2, seed: 1 });
    expect(clips).toHaveLength(6);
    const d = audioToPixels(clips, { classNames: ['예', '아니요', '다음'] });
    expect(d.height).toBe(40);
    expect(d.width).toBe(98);
    expect(new Set(d.rows.map((r) => r.y))).toEqual(new Set([0, 1, 2]));
  });

  it('영상: 패치 수, 데이터의 움직임 점수는 1', () => {
    expect(spacetimePatches({ width: 16, height: 16, frames: 8, patch: 4, tpatch: 2 }).patchCount).toBe(64);
    expect(spacetimePatches({ width: 16, height: 16, frames: 8, patch: 8, tpatch: 4 }).patchCount).toBe(8);
    expect(() => spacetimePatches({ width: 16, height: 16, frames: 8, patch: 3 })).toThrow();
    const v = generateVideoShapes({ n: 20, seed: 2 });
    expect(v.rows[0].x.length).toBe(8 * 16 * 16);
    expect(motionScore(v.rows.map((r) => r.x), v)).toBe(1);
    // 프레임 순서를 섞으면 움직임이 끊긴다
    const shuffled = v.rows.map((r) => {
      const x = new Float32Array(r.x.length);
      [3, 0, 6, 1, 7, 2, 5, 4].forEach((f, i) => x.set(r.x.subarray(f * 256, f * 256 + 256), i * 256));
      return x;
    });
    expect(motionScore(shuffled, v)).toBeLessThan(0.5);
  });

  it('설명 문장', () => {
    expect(digitCaptions(3)).toEqual(['셋을 쓴 그림', '숫자 삼', '숫자 3']);
    expect(digitCaptions(0)[0]).toBe('영을 쓴 그림');
    expect(shapeCaption([{ cls: 2 }, { cls: 0 }, { cls: 2 }], ['동그라미', '네모', '세모'])).toBe('동그라미 1개, 세모 2개');
    const d = generateShapeCaptions({ n: 10, seed: 1 });
    expect(d.rows[0].caption).toBe(shapeCaption(d.rows[0].boxes!, d.classNames));
  });

  it('헝가리안 매칭: 합이 가장 작은 일대일 짝', () => {
    // 정답 2개, 쿼리 3개
    const cost = [
      [5, 1],
      [1, 5],
      [0.5, 0.6],
    ];
    expect(hungarian(cost)).toEqual([2, 0]); // 0.5 + 1 = 1.5 가 가장 작다
    expect(hungarian([[3], [1], [2]])).toEqual([1]);
    expect(() => hungarian([[1, 2]])).toThrow();
  });
});

describe('v0.7 모델', () => {
  it('CLIP: 학습하면 문장으로 맞는 숫자 그림을 찾는다', async () => {
    const pairs = captionPairs(fakeDigits(300), { seed: 1 });
    expect(pairs.vocab.length).toBeGreaterThan(20);
    const m = new CLIPModel({ dim: 8, seed: 1 });
    for (let e = 0; e < 8; e++) await m.step(pairs);
    const ev = await m.evaluate(pairs);
    expect(ev.retrievalAccuracy).toBeGreaterThan(0.5);
    expect(ev.zeroShotAccuracy).toBeGreaterThan(0.5);
    const r = await m.retrieve('숫자 7', pairs, 8);
    expect(r).toHaveLength(8);
    expect((await m.predict(pairs.rows[0].x as number[])).value).toBeGreaterThanOrEqual(0);
    m.dispose();
  }, T);

  it('DETR: 손실이 줄고 쿼리마다 예측을 낸다', async () => {
    const d = generateDetection({ n: 32, size: 32, seed: 1 });
    const m = new DETRModel({ queries: 5, seed: 1 });
    const a = await m.step(d);
    let b = a;
    for (let e = 0; e < 5; e++) b = await m.step(d);
    expect(b.loss!).toBeLessThan(a.loss!);
    const q = await m.queryPredictions([d.rows[0]]);
    expect(q[0]).toHaveLength(5);
    expect(q[0][0]).toHaveProperty('noObject');
    const ev = await m.evaluate(d, { nms: true });
    expect(ev).toHaveProperty('duplicates');
    expect(ev).toHaveProperty('recall');
    m.dispose();
  }, T);

  it('영상 디퓨전: 프레임 함께/따로 모두 학습·생성', async () => {
    const d = generateVideoShapes({ n: 32, seed: 1 });
    for (const joint of [true, false]) {
      const m = new VideoDiffusionModel({ hidden: 16, timesteps: 10, joint, seed: 1 });
      const a = await m.step(d);
      let b = a;
      for (let e = 0; e < 3; e++) b = await m.step(d);
      expect(b.loss!).toBeLessThan(a.loss!);
      const s = await m.sample(2, { steps: 5 });
      expect(s.videos).toHaveLength(2);
      expect(s.videos[0]).toHaveLength(2048);
      const ev = await m.evaluate(undefined, { n: 2, steps: 5 });
      expect(ev.patchCount).toBe(64);
      m.dispose();
    }
  }, T);

  it('캡션 모델: 설명 문장을 만든다', async () => {
    const d = generateShapeCaptions({ n: 16, seed: 2 });
    const m = new CaptionerModel({ tokens: 4, seed: 1 });
    const a = await m.step(d);
    let b = a;
    for (let e = 0; e < 3; e++) b = await m.step(d);
    expect(b.loss!).toBeLessThan(a.loss!);
    const caps = await m.caption(d.rows.slice(0, 3));
    expect(caps).toHaveLength(3);
    const ev = await m.evaluate(d, { examples: 2 });
    expect(ev.examples).toHaveLength(2);
    expect(ev.captionAccuracy).toBeGreaterThanOrEqual(0);
    expect(() => new CaptionerModel({ tokens: 10 })).toThrow();
    m.dispose();
  }, T);

  it('흐름 매칭: 걸음 수대로 점을 만든다', async () => {
    const d = spiral({ n: 200, noise: 0.1 });
    const m = new FlowModel({ hidden: 16, seed: 1 });
    for (let e = 0; e < 3; e++) await m.step(d);
    const s = await m.sample(50, { steps: 4 });
    expect(s.images).toHaveLength(50);
    expect(s.coverageError).toBeGreaterThan(0);
    expect(s.sampleSteps).toBe(4);
    m.dispose();
  }, T);

  it('상태공간 모델: 첫 글자 기억 과제를 배우고 시간을 잰다', async () => {
    const d = generateSequenceTask('remember_first', { n: 300, length: 20, easy: true, seed: 1 });
    const m = new SSMModel({ state: 8, seed: 1 });
    for (let e = 0; e < 8; e++) await m.step(d);
    const ev = await m.evaluate(d);
    expect(ev.accuracy!).toBeGreaterThan(0.6);
    expect(ev).toHaveProperty('msPerSeq');
    m.dispose();
  }, T);
});
