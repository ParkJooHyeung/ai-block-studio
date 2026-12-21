import { EngineError } from '../core/errors';
import { isImageDataset } from '../core/util';
import { buildEval } from '../eval/metrics';
import type { Dataset, EvalResult, ImageDataset, ImageInput, InspectRequest, Inspection, ModelConfig, Prediction, StepInfo, TabularDataset } from '../types';
import { BaseModel } from './base';
import { checkImage, getFeatureExtractor, type FeatureExtractor } from './features';
import { validateLayers, validateTraining } from './mlp';
import { Network } from './network';

export const TRANSFER_DEFAULTS = { learningRate: 0.001, batchSize: 16, optimizer: 'adam' as const, l2: 0, seed: 42 };

/**
 * N9 이미지 전이학습: 사전학습 특징 추출(기본 MobileNet) + 작은 분류 머리(소프트맥스).
 * 특징 벡터는 사진 객체마다 한 번만 계산해 기억하므로, 반복 학습은 분류 머리만 빠르게 돈다.
 */
export class TransferModel extends BaseModel {
  readonly type = 'transfer' as const;
  readonly task = 'classification' as const;
  private head?: Network;
  private classNames: string[] = [];
  private cache = new WeakMap<ImageInput, ArrayLike<number>>();
  private extractor?: FeatureExtractor;
  private embedded?: { X: ArrayLike<number>[]; Y: number[]; source: ImageDataset; counts: number[] };

  protected validate(c: ModelConfig) {
    validateLayers(c.headLayers, '분류 머리 층');
    validateTraining(c);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return (
      JSON.stringify(a.headLayers ?? null) !== JSON.stringify(b.headLayers ?? null) ||
      a.featureExtractor !== b.featureExtractor ||
      a.seed !== b.seed
    );
  }

  reset() {
    this.head = undefined;
    this.embedded = undefined;
    this.epoch = 0;
    if (this.extractor && this.extractor.name !== (this.config.featureExtractor ?? 'mobilenet')) {
      this.extractor = undefined;
      this.cache = new WeakMap();
    }
  }

  private async ext() {
    this.extractor ??= await getFeatureExtractor(this.config.featureExtractor ?? 'mobilenet');
    return this.extractor;
  }

  private async embed(img: ImageInput) {
    checkImage(img);
    let v = this.cache.get(img);
    if (!v) {
      v = await (await this.ext()).embed(img);
      this.cache.set(img, v);
    }
    return v;
  }

  private async prepare(data: Dataset) {
    if (!data || !isImageDataset(data)) throw new EngineError('BAD_INPUT', '전이학습 모델은 사진 데이터가 필요해요. ("사진 모으기" 블록)');
    const classes = data.classes ?? [];
    if (classes.length < 2) throw new EngineError('NO_DATA', '클래스를 2개 이상 만들어야 해요.');
    const empty = classes.find((c) => !c.samples?.length);
    if (empty) throw new EngineError('NO_DATA', `'${empty.name}' 클래스에 사진이 없어요. 사진을 모아 주세요.`);
    const e = this.embedded;
    if (e && e.source === data && e.counts.length === classes.length && e.counts.every((n, i) => n === classes[i].samples.length))
      return e;
    const X: ArrayLike<number>[] = [];
    const Y: number[] = [];
    for (let c = 0; c < classes.length; c++) for (const s of classes[c].samples) {
      X.push(await this.embed(s));
      Y.push(c);
    }
    const names = classes.map((c) => c.name);
    if (this.head && (names.length !== this.classNames.length || names.some((n, i) => n !== this.classNames[i]))) this.head = undefined;
    this.classNames = names;
    this.embedded = { X, Y, source: data, counts: classes.map((c) => c.samples.length) };
    return this.embedded;
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    const { X, Y } = await this.prepare(data);
    if (!this.head) {
      const hidden = this.config.headLayers ?? [];
      this.head = new Network(
        [X[0].length, ...hidden.map((l) => l.units), this.classNames.length],
        hidden.map((l) => l.activation),
        'softmax',
        this.config.seed ?? TRANSFER_DEFAULTS.seed,
      );
      this.epoch = 0;
    }
    this.head.trainEpoch(X, Y, {
      learningRate: this.config.learningRate ?? TRANSFER_DEFAULTS.learningRate,
      batchSize: this.config.batchSize ?? TRANSFER_DEFAULTS.batchSize,
      optimizer: this.config.optimizer ?? TRANSFER_DEFAULTS.optimizer,
      l2: this.config.l2 ?? TRANSFER_DEFAULTS.l2,
    });
    this.epoch++;
    const tr = this.head.loss(X, Y);
    const info: StepInfo = { epoch: this.epoch, loss: tr.loss, accuracy: tr.accuracy };
    if (opts.validation) {
      const v = await this.toTable(opts.validation);
      const vl = this.head.loss(v.rows.map((r) => r.x), v.rows.map((r) => r.y));
      info.valLoss = vl.loss;
      info.valAccuracy = vl.accuracy;
    }
    return info;
  }

  private async toTable(data: Dataset): Promise<TabularDataset> {
    if (!isImageDataset(data)) throw new EngineError('BAD_INPUT', '전이학습 모델은 사진 데이터로 평가해요.');
    const rows: TabularDataset['rows'] = [];
    for (const cls of data.classes) {
      const y = this.classNames.indexOf(cls.name);
      if (y < 0) throw new EngineError('BAD_INPUT', `'${cls.name}' 클래스는 학습할 때 없던 클래스예요.`);
      for (const s of cls.samples) rows.push({ x: Array.from(await this.embed(s)), y });
    }
    return { kind: 'table', name: data.name, features: [], label: '클래스', task: 'classification', classNames: this.classNames, rows };
  }

  private trained() {
    if (!this.head) throw new EngineError('NOT_TRAINED', '전이학습 모델을 먼저 학습시키세요.');
    return this.head;
  }

  private predictVec(v: ArrayLike<number>): Prediction {
    const head = this.trained();
    const probs = Array.from(head.forward(v)[head.layers]);
    let b = 0;
    for (let k = 1; k < probs.length; k++) if (probs[k] > probs[b]) b = k;
    return { value: b, probs, label: this.classNames[b] };
  }

  async predict(x: number[] | ImageInput): Promise<Prediction> {
    this.trained();
    if (Array.isArray(x)) throw new EngineError('BAD_INPUT', '전이학습 모델은 사진을 넣어야 예측할 수 있어요.');
    return this.predictVec(await this.embed(x));
  }

  async evaluate(data: Dataset): Promise<EvalResult> {
    this.trained();
    const t = await this.toTable(data);
    const res = buildEval(t, t.rows.map((r) => this.predictVec(r.x)), 'classification');
    // 오답 사례의 x 는 긴 특징 벡터라 화면에 쓸모없으므로 비우고 index 로 찾게 한다
    res.mistakes = res.mistakes?.map((m) => ({ ...m, x: [] }));
    return res;
  }

  async inspect(_req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'transfer', epoch: this.epoch, classNames: this.classNames.slice() };
    if (this.head) {
      out.architecture = this.head.sizes.slice();
      // 1280×클래스 가중치는 그림에 쓰기엔 커서 보내지 않는다. 필요하면 확장
    }
    return out;
  }

  dispose() {
    super.dispose();
    this.cache = new WeakMap();
  }
}
