import { EngineError } from '../core/errors';
import { generatePatches } from '../data/pixels';
import type { ModelHandle } from '../types';
import { CNNModel } from './cnn';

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
  if (name !== 'shape_classifier') throw new EngineError('BAD_CONFIG', `'${name}' 미리 학습된 모델은 없어요. (shape_classifier)`);
  if (cache && (await cache.catch(() => undefined))?.['disposed']) cache = undefined;
  cache ??= trainShapeClassifier().catch((e) => {
    cache = undefined;
    throw e;
  });
  return cache;
}
