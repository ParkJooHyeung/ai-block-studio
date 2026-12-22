import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  bpe, ContrastiveModel, createEngine, DiffusionModel, GANModel, generateColorShapes, generateDateTask, generateSegmentation, generateShapes,
  proposeRegions, ring8, Seq2SeqModel, splitAny, splitPairs, textToSequences, textToWords, TransformerModel, UNetModel, VAEModel, ViTModel,
  Word2VecModel,
} from '../src';
import { DATASETS, loadJSON } from './helpers';

const ko = () => loadJSON(join(DATASETS, 'history/ko_sentences.json')).sentences as string[];
const T = 120000;

describe('v0.5 데이터', () => {
  it('BPE: 콘텐츠 기준값 (합치기 0/10/50 → 사전 83/93/133, 평균 토큰 13.540/10.572/6.535)', () => {
    const s = ko();
    const r = [0, 10, 50].map((m) => bpe(s, { merges: m }));
    expect(r.map((x) => x.vocabSize)).toEqual([83, 93, 133]);
    expect(r.map((x) => x.avgTokens.toFixed(3))).toEqual(['13.540', '10.572', '6.535']);
    expect(r[1].merges.slice(0, 2).map((m) => m.token)).toEqual(['다.', '에서']);
  });

  it('낱말 나누기: 조사·마침표가 붙은 채 한 낱말, minCount 로 드문 낱말을 ? 로', () => {
    const d = textToWords(['나는 공을 찼다.', '너는 공을 찼다.', '나는 물을 마셨다.'], { minCount: 2 });
    expect(d.vocab).toContain('찼다.');
    expect(d.vocab).toContain('공을');
    expect(d.vocab).not.toContain('마셨다.');
    expect(d.sentences.length).toBe(3);
  });

  it('날짜 바꾸기 과제: 여러 형식 → YYYY-MM-DD, 쌍 나누기', () => {
    const d = generateDateTask({ n: 200, seed: 3 });
    expect(d.pairs.length).toBe(200);
    expect(d.tgtText.every((t) => /^\d{4}-\d{2}-\d{2}$/.test(t))).toBe(true);
    const { train, test } = splitPairs(d, 0.8, 1);
    expect(train.pairs.length + test.pairs.length).toBe(200);
  });

  it('컬러 도형·분할·ring8 생성기 모양', () => {
    const c = generateColorShapes({ n: 20, seed: 1 });
    expect([c.width, c.height, c.channels, c.classNames.length]).toEqual([32, 32, 3, 5]);
    const s = generateSegmentation({ n: 4, seed: 1 });
    expect(s.rows[0].mask.length).toBe(32 * 32);
    expect(splitAny(s, 0.5).train.kind).toBe('segmentation');
    const r = ring8({ n: 80, seed: 1 });
    expect(r.rows.length).toBe(80);
    expect(r.modes!.length).toBe(8);
  });
});

describe('v0.5 모델 (작게 몇 번만 학습)', () => {
  it('Word2Vec: 같은 자리에 오는 낱말끼리 가까워진다', async () => {
    const d = textToWords(ko(), { minCount: 2 });
    const m = new Word2VecModel({ dim: 16, seed: 1 });
    for (let e = 0; e < 8; e++) await m.step(d);
    const near = (await m.similar('고양이는', 5)).map((s) => s.word);
    expect(near).toContain('강아지는');
    const ins = await m.inspect({});
    expect(ins.projection!.length).toBe(d.vocab.length);
  }, T);

  it('GPT: 손실이 줄고, 어텐션 [층][헤드][T][T] 과 다음 토큰 확률을 준다', async () => {
    const c = textToSequences(ko().slice(0, 120));
    const m = new TransformerModel({ dim: 16, depth: 1, heads: 2, context: 16 });
    const a = await m.step(c);
    const b = await m.step(c);
    expect(b.loss!).toBeLessThan(a.loss!);
    const ins = await m.inspect({ statesFor: '나는 학교' });
    expect(ins.attention!.length).toBe(1);
    expect(ins.attention![0].length).toBe(2);
    expect(ins.attention![0][0].length).toBe(5);
    expect(ins.attention![0][0][0][1]).toBe(0); // 인과 마스크: 첫 글자는 뒤를 못 본다
    expect(ins.nextProbs!.length).toBe(c.vocab.length);
    expect(typeof (await m.generate('나는', 5))).toBe('string');
  }, T);

  it('크기별 학습 (trainSizes): 크기마다 파라미터 수와 손실', async () => {
    const c = textToSequences(ko().slice(0, 60));
    const r = await createEngine().trainSizes(c, [{ dim: 8, depth: 1 }, { dim: 16, depth: 1 }], { epochs: 1 });
    expect(r.length).toBe(2);
    expect(r[1].params).toBeGreaterThan(r[0].params);
  }, T);

  it('ViT: 패치 격자와 CLS 포함 어텐션', async () => {
    const d = generateShapes({ n: 40, size: 16, seed: 1 });
    const m = new ViTModel({ patch: 4, dim: 16, depth: 1 });
    await m.step(d);
    const ins = await m.inspect({ featureMapsFor: Array.from(d.rows[0].x) });
    expect(ins.patchGrid).toEqual([4, 4]);
    expect(ins.attention![0][0].length).toBe(17);
    expect((await m.evaluate(d)).confusion!.length).toBe(d.classNames.length);
  }, T);

  it('인코더-디코더 + 어텐션: 번역 결과와 어텐션 표', async () => {
    const d = generateDateTask({ n: 60, seed: 2 });
    const m = new Seq2SeqModel({ hidden: 16 });
    await m.step(d);
    const r = await m.translate(d.srcText[0]);
    expect(typeof r.output).toBe('string');
    expect(r.attention!.length).toBeGreaterThan(0);
    const ev = await m.evaluate(d);
    expect(ev.charAccuracy).toBeGreaterThanOrEqual(0);
  }, T);

  it('U-Net: 픽셀마다 클래스, IoU, 건너 잇기 층', async () => {
    const d = generateSegmentation({ n: 8, seed: 1 });
    const m = new UNetModel({ filters: 4 });
    await m.step(d);
    const ev = await m.evaluate(d);
    expect(ev.pixelAccuracy).toBeGreaterThan(0);
    expect(ev.classIoU!.length).toBe(4);
    const names = (await m.inspect()).layers!.map((l: any) => l.label ?? l.name).join(',');
    expect(names).toContain('건너 잇기1');
    const plain = new UNetModel({ filters: 4, skip: false });
    await plain.step(d);
    expect((await plain.inspect()).layers!.map((l: any) => l.label ?? l.name).join(',')).not.toContain('건너 잇기');
  }, T);

  it('GAN·VAE·디퓨전: 점 데이터에서 한 에폭, 샘플 모양', async () => {
    const d = ring8({ n: 128, seed: 1 });
    const g = new GANModel({ dim: 2, hidden: 16 });
    const s = await g.step(d);
    expect(Number.isFinite(s.loss!)).toBe(true);
    expect((await g.sample(10)).images.length).toBe(10);
    const df = new DiffusionModel({ timesteps: 10, hidden: 16 });
    await df.step(d);
    const smp = await df.sample(5);
    expect(smp.images.length).toBe(5);
    expect(smp.images[0].length).toBe(2);
    const ev = await df.evaluate(d);
    expect(ev.modesCovered).toBeGreaterThanOrEqual(0);
    const img = generateShapes({ n: 16, size: 16, seed: 1 });
    const v = new VAEModel({ hidden: 16 });
    await v.step(img);
    expect((await v.latent(img)).length).toBe(16);
  }, T);

  it('대조 학습: 표현(embedding)과 1-NN 정확도', async () => {
    const img = generateShapes({ n: 32, size: 16, seed: 1 });
    const m = new ContrastiveModel({ hidden: 16, dim: 8 });
    await m.step(img);
    const e = await m.embeddings(img);
    expect(e.length).toBe(32);
    expect(e[0].length).toBe(8);
  }, T);

  it('R-CNN 후보 영역: 상자 개수 상한과 시간', () => {
    const d = generateShapes({ n: 3, size: 32, seed: 1 });
    const p = proposeRegions(d.rows[0] as never, { max: 30, seed: 1 });
    expect(p.boxes.length).toBeLessThanOrEqual(30);
    expect(p.ms).toBeGreaterThanOrEqual(0);
  });
});
