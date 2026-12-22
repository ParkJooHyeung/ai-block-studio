import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  arithMode, arithSteps, CNNModel, ContrastiveModel, DiffusionModel, generateArithTask, generateShapes, isPolite, labelSentences, parseArithAnswer,
  provideKoGptWeights, pretrainedModel, textToSequences, TransformerModel, VAEModel,
} from '../src';
import { DATASETS, loadJSON } from './helpers';

const ko = () => loadJSON(join(DATASETS, 'history/ko_sentences.json')).sentences as string[];
const T = 120000;
const tiny = { dim: 8, depth: 1, heads: 2, context: 16, seed: 1 };

describe('v0.6 데이터', () => {
  it('덧셈 풀이 글과 답 읽기', () => {
    expect(arithSteps(47, 38)).toBe('7+8=15 4+3+1=8 답85');
    expect(arithSteps(75, 46)).toBe('5+6=11 7+4+1=12 답121');
    expect(parseArithAnswer('7+8=15 4+3+1=8 답85', 'steps')).toBe(85);
    expect(parseArithAnswer('85', 'direct')).toBe(85);
    expect(parseArithAnswer('8x', 'direct')).toBeNull();
  });

  it('덧셈 과제: 같은 문제, 방식만 바꾸기. 문제 부분은 손실에서 뺀다', () => {
    const d = generateArithTask({ n: 50, digits: 2, seed: 3 });
    const s = arithMode(d, 'steps');
    expect(s.problems).toEqual(d.problems);
    expect(s.text![0]).toContain('답');
    expect(d.lossFrom![0]).toBe(`${d.problems![0].a}+${d.problems![0].b}=`.length);
    expect(d.problems!.some((p) => p.carry)).toBe(true);
  });

  it('문장 분류(animal): 기본은 동물·아님 반반', () => {
    const d = labelSentences(ko(), 'animal');
    const pos = d.labels!.filter((y) => y === 1).length;
    expect(pos * 2).toBe(d.labels!.length);
    expect(isPolite('저는 밥을 먹었어요.')).toBe(true);
  });
});

describe('v0.6 트랜스포머 확장', () => {
  it('MoE: 활성 파라미터 비율과 라우터 선택', async () => {
    const c = textToSequences(ko().slice(0, 40));
    const m = new TransformerModel({ ...tiny, experts: 4, topK: 1 });
    await m.step(c);
    const ins = await m.inspect({ statesFor: '나는 학교' });
    expect(ins.paramCounts!.activeRatio).toBeLessThan(0.7);
    expect(ins.router![0].picks.length).toBe(5);
    expect(ins.router![0].usage.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
  }, T);

  it('LoRA: 처음엔 원래 모델과 같고, 학습하는 파라미터만 적다. 저장·불러오기', async () => {
    const c = textToSequences(ko().slice(0, 40));
    const m = new TransformerModel(tiny);
    await m.step(c);
    const before = (await m.predict('나는 ')).probs!;
    const w = await m.exportWeights('t');
    m.addLoRA(2);
    const after = (await m.predict('나는 ')).probs!;
    after.forEach((p, i) => expect(p).toBeCloseTo(before[i], 5));
    const pc = m.paramCounts();
    expect(pc.trainable).toBe(1 * 2 * (8 * 2 + 2 * 8));
    await m.step(c);
    const back = await TransformerModel.fromWeights(w);
    (await back.predict('나는 ')).probs!.forEach((p, i) => expect(p).toBeCloseTo(before[i], 5));
  }, T);

  it('빈칸 사전학습 → 빈칸 채우기, 얼리고 분류 머리만 학습', async () => {
    const s = ko().slice(0, 80);
    const c = textToSequences(s);
    const m = new TransformerModel({ ...tiny, objective: 'mask' });
    await m.step(c);
    const f = await m.fillMask('나는 _교에서', 3);
    expect(f[0].candidates.length).toBe(3);
    await expect(m.generate('나', 3)).rejects.toThrow();
    m.freeze();
    const lab = labelSentences(s, 'animal', { vocab: c.vocab });
    await m.step(lab);
    expect(m.paramCounts().trainable).toBe(8 * 2 + 2);
    const ev = await m.evaluate(lab);
    expect(ev.confusion!.length).toBe(2);
  }, T);

  it('ko_gpt 불러오기, 말투 비율, 선호 쌍, DPO 두 번', async () => {
    const c = textToSequences(['저는 밥을 먹었어요.', '저는 밥을 먹었다.', '저는 책을 읽었어요.', '저는 책을 읽었다.']);
    const base = new TransformerModel(tiny);
    await base.step(c);
    provideKoGptWeights(await base.exportWeights('ko_gpt'));
    const m = (await pretrainedModel('ko_gpt')) as unknown as TransformerModel;
    const sr = await m.styleRate({ count: 4 });
    expect(sr.samples.length).toBe(4);
    expect(sr.samples[0].startsWith('저는')).toBe(true);
    const pairs = await m.collectPreferences({ n: 3, mode: 'me' });
    pairs[0].chosen = 'a';
    const r = await m.dpo(pairs, { steps: 2 });
    expect(r.pairs).toBe(1);
    expect(r.history.length).toBe(2);
  }, T);

  it('덧셈: 답 채점(받아올림별)과 강화학습 몇 걸음', async () => {
    const d = generateArithTask({ n: 40, digits: 1, seed: 2 });
    const m = new TransformerModel(tiny);
    await m.step(d);
    const ev = await m.evaluate(d);
    expect(ev.byCarry!.length).toBe(2);
    expect(ev.examples!.length).toBeGreaterThan(0);
    const rl = await m.trainRL(d, { steps: 2, batch: 4 });
    expect(rl.history.length).toBe(2);
  }, T);
});

describe('v0.6 그림 모델', () => {
  it('양자화: 크기 = 파라미터 × 비트 ÷ 8 ÷ 1024, 32 로 되돌리기', async () => {
    const d = generateShapes({ n: 30, size: 16, seed: 1 });
    const m = new CNNModel({ blocks: [{ kind: 'conv', filters: 4, kernel: 3 }, { kind: 'pool', size: 2 }, { kind: 'flatten' }] as never });
    await m.step(d);
    const a32 = (await m.evaluate(d)).accuracy;
    const q = await m.quantize(4);
    expect(q.modelKB).toBeCloseTo((q.params * 4) / 8 / 1024, 6);
    await m.quantize(32);
    expect((await m.evaluate(d)).accuracy).toBe(a32);
  }, T);

  it('VAE 복원 오차, 조건부 디퓨전 조건 정확도, 대조 학습 선형 평가', async () => {
    const d = generateShapes({ n: 40, size: 16, seed: 1 });
    const v = new VAEModel({ hidden: 16, kl: false });
    await v.step(d);
    expect((await v.evaluate(d)).reconError).toBeGreaterThan(0);
    const df = new DiffusionModel({ timesteps: 10, hidden: 16 });
    await df.step(d);
    const ca = await df.condAccuracy(1, { n: 4 });
    expect(ca.condAccuracy).toBeGreaterThanOrEqual(0);
    expect(ca.diversity).toBeGreaterThan(0);
    const c = new ContrastiveModel({ hidden: 16, dim: 4, temperature: 0.5, augShift: 3, augNoise: 0.2 });
    await c.step(d);
    const p = await c.linearProbe(d, d, { n: 9, epochs: 20 });
    expect(p.labels).toBe(9);
  }, T);
});
