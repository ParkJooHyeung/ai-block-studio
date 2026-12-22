import { EngineError } from '../core/errors';
import { generatePatches } from '../data/pixels';
import type { ModelHandle } from '../types';
import { CNNModel } from './cnn';
import { TransformerModel, type TransformerWeights } from './gpt';

/** v0.6 ko_gpt (T24 LoRA, T25 DPO): ko_sentences 600 + ko_polite 앞 40 문장으로 미리 학습한 작은 GPT. 파일은 scripts/build-ko-gpt.ts 로 만든다 */
export const KO_GPT = { config: { depth: 2, heads: 2, dim: 32, context: 32, seed: 1 }, epochs: 8, politeInPretraining: 40, defaultUrl: '/models/ko_gpt.json' };
let koGptUrl = KO_GPT.defaultUrl;
let koGptCache: Promise<TransformerWeights> | undefined;

/** 앱이 ko_gpt.json 을 올린 주소 (예: `${BASE}models/ko_gpt.json`) */
export function configurePretrained(o: { koGptUrl?: string }) {
  if (o.koGptUrl && o.koGptUrl !== koGptUrl) {
    koGptUrl = o.koGptUrl;
    koGptCache = undefined;
  }
}

/** ko_gpt 가중치를 직접 넘겨 둔다 (테스트·오프라인) */
export function provideKoGptWeights(w: TransformerWeights) {
  koGptCache = Promise.resolve(w);
}

async function koGpt(): Promise<TransformerModel> {
  koGptCache ??= fetch(koGptUrl)
    .then((r) => {
      if (!r.ok) throw new EngineError('NO_DATA', `ko_gpt 가중치 파일을 불러오지 못했어요 (${r.status}).`);
      return r.json() as Promise<TransformerWeights>;
    })
    .catch((e) => {
      koGptCache = undefined;
      throw e;
    });
  // 학생마다 고쳐 쓰므로 부를 때마다 새 사본
  return TransformerModel.fromWeights(await koGptCache);
}

/**
 * v0.4 미리 학습된 모델.
 * shape_classifier (T5): 20×20 조각 → 배경·동그라미·네모·세모. 가중치 파일을 따로 싣지 않고,
 * 처음 부를 때 합성 조각(고정 seed)으로 학습해 기억해 둔다. 같은 엔진 안에서는 한 번만 학습한다.
 */
export const SHAPE_CLASSIFIER = {
  size: 20,
  samples: 1200,
  epochs: 5,
  blocks: [
    { kind: 'conv', filters: 8, kernel: 3 },
    { kind: 'pool', size: 2 },
    { kind: 'conv', filters: 16, kernel: 3 },
    { kind: 'pool', size: 2 },
    { kind: 'flatten' },
    { kind: 'dense', units: 32 },
  ] as const,
};

let cache: Promise<CNNModel> | undefined;

async function trainShapeClassifier(): Promise<CNNModel> {
  const data = generatePatches({ n: SHAPE_CLASSIFIER.samples, size: SHAPE_CLASSIFIER.size, seed: 2001 });
  const m = new CNNModel({ blocks: SHAPE_CLASSIFIER.blocks.map((b) => ({ ...b })) as any, learningRate: 0.005, seed: 7 });
  for (let e = 0; e < SHAPE_CLASSIFIER.epochs; e++) await m.step(data);
  return m;
}

export async function pretrainedModel(name: string): Promise<ModelHandle> {
  if (name === 'ko_gpt') return koGpt() as unknown as ModelHandle;
  if (name !== 'shape_classifier') throw new EngineError('BAD_CONFIG', `'${name}' 미리 학습된 모델은 없어요. (shape_classifier, ko_gpt)`);
  if (cache && (await cache.catch(() => undefined))?.['disposed']) cache = undefined;
  cache ??= trainShapeClassifier().catch((e) => {
    cache = undefined;
    throw e;
  });
  return cache;
}
