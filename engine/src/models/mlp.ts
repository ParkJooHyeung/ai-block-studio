import { EngineError } from '../core/errors';
import { checkDim, classNamesOf, gridPoints, imageToVector, isImageInput, numClasses, requireTable, toGrid } from '../core/util';
import { buildEval } from '../eval/metrics';
import type { Dataset, EvalResult, ImageInput, InspectRequest, Inspection, LayerSpec, ModelConfig, Prediction, StepInfo, TabularDataset } from '../types';
import { BaseModel, needNumber } from './base';
import { Network } from './network';
import { fgsmAttack, fgsmCurve, fgsmDataset, saliency, type GradSource } from '../eval/trust';

const ACTS = ['relu', 'tanh', 'sigmoid', 'linear'];
export const MLP_DEFAULTS = { learningRate: 0.03, batchSize: 32, optimizer: 'adam' as const, l2: 0, seed: 42 };

export function validateLayers(layers: LayerSpec[] | undefined, who = '층', max = 8) {
  if (layers === undefined) return;
  if (!Array.isArray(layers) || layers.length > max)
    throw new EngineError('BAD_CONFIG', `${who}은 최대 ${max}개까지 쌓을 수 있어요.`);
  layers.forEach((l, i) => {
    needNumber(l?.units, `${i + 1}번째 층의 뉴런 수`, 1, 128, true);
    if (l?.units === undefined) throw new EngineError('BAD_CONFIG', `${i + 1}번째 층의 뉴런 수를 정하세요.`);
    if (!ACTS.includes(l.activation)) throw new EngineError('BAD_CONFIG', `활성화 함수 '${l.activation}'은(는) 지원하지 않아요.`);
  });
}

export function validateTraining(c: ModelConfig) {
  needNumber(c.learningRate, '학습률', 0, 10);
  needNumber(c.l2, '정규화 세기(L2)', 0, 10);
  needNumber(c.batchSize, '배치 크기', 1, 100000, true);
  if (c.optimizer && c.optimizer !== 'adam' && c.optimizer !== 'sgd')
    throw new EngineError('BAD_CONFIG', `최적화기 '${c.optimizer}'은(는) 지원하지 않아요. (adam, sgd)`);
}

/**
 * N7 소형 MLP ("신경망 만들기" + "층 추가").
 * 기본: Adam, 학습률 0.03, 배치 32, step() 한 번 = 1에폭 (콘텐츠 H6 기준).
 * StepInfo.loss 는 L2 항을 뺀 데이터 손실이라 훈련/검증 곡선을 같은 눈금으로 비교할 수 있다 (H7).
 */
export class MLPModel extends BaseModel {
  readonly type = 'mlp' as const;
  private net?: Network;
  private data?: TabularDataset;
  private gradHistory: number[][] = [];

  protected validate(c: ModelConfig) {
    validateLayers(c.layers, '층', 24);
    validateTraining(c);
    needNumber(c.adversarial, '적대적 학습 세기', 0, 1);
    if (c.loss === 'mse') throw new EngineError('BAD_CONFIG', '지금 신경망은 분류는 교차 엔트로피, 회귀는 mse 를 자동으로 써요. loss 는 비워 두세요.');
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return JSON.stringify(a.layers ?? null) !== JSON.stringify(b.layers ?? null) || a.seed !== b.seed || !!a.shortcut !== !!b.shortcut;
  }

  get task() {
    return this.data?.task ?? 'classification';
  }

  reset() {
    this.net = undefined;
    this.epoch = 0;
    this.gradHistory = [];
  }

  private build(d: TabularDataset): Network {
    if (this.net) {
      if (this.net.sizes[0] !== d.features.length)
        throw new EngineError('DIM_MISMATCH', `이 신경망은 특징 ${this.net.sizes[0]}개로 학습 중이에요. 처음부터 다시 실행하세요.`);
      if (d.task !== this.data?.task || (d.task === 'classification' && numClasses(d) > this.net.sizes[this.net.sizes.length - 1]))
        throw new EngineError('DIM_MISMATCH', '학습 중에 데이터의 정답 종류가 바뀌었어요. 처음부터 다시 실행하세요.');
      return this.net;
    }
    const hidden = this.config.layers ?? [];
    const out = d.task === 'classification' ? numClasses(d) : 1;
    this.net = new Network(
      [d.features.length, ...hidden.map((l) => l.units), out],
      hidden.map((l) => l.activation),
      d.task === 'classification' ? 'softmax' : 'linear',
      this.config.seed ?? MLP_DEFAULTS.seed,
      !!this.config.shortcut,
    );
    return this.net;
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    let d = requireTable(data, '신경망');
    // v0.9 H23 적대적 학습 (cnn 과 같음)
    if (this.config.adversarial && this.net && d.task === 'classification') d = await this.attackData(d, { eps: this.config.adversarial, include: true, seed: this.epoch + 1 });
    const net = this.build(d);
    this.data = d;
    const X = d.rows.map((r) => r.x);
    const Y = d.rows.map((r) => r.y);
    net.trainEpoch(X, Y, {
      learningRate: this.config.learningRate ?? MLP_DEFAULTS.learningRate,
      batchSize: this.config.batchSize ?? MLP_DEFAULTS.batchSize,
      optimizer: this.config.optimizer ?? MLP_DEFAULTS.optimizer,
      l2: this.config.l2 ?? MLP_DEFAULTS.l2,
    });
    this.epoch++;
    this.gradHistory.push(net.epochGradNorms.slice());
    const tr = net.loss(X, Y);
    const info: StepInfo = { epoch: this.epoch, loss: tr.loss };
    if (tr.accuracy !== undefined) info.accuracy = tr.accuracy;
    if (!net.isFinite() || !Number.isFinite(tr.loss)) info.diverged = true;
    if (opts.validation) {
      const v = requireTable(opts.validation, '검증');
      const vl = net.loss(v.rows.map((r) => r.x), v.rows.map((r) => r.y));
      info.valLoss = vl.loss;
      if (vl.accuracy !== undefined) info.valAccuracy = vl.accuracy;
    }
    return info;
  }

  private trained() {
    if (!this.net || !this.data) throw new EngineError('NOT_TRAINED', '신경망을 먼저 학습시키세요. ("반복 학습" 블록)');
    return { net: this.net, d: this.data };
  }

  private predictRow(x: ArrayLike<number>): Prediction {
    const { net, d } = this.trained();
    const o = net.forward(x)[net.layers];
    if (d.task === 'regression') return { value: o[0] };
    const probs = Array.from(o);
    let b = 0;
    for (let k = 1; k < probs.length; k++) if (probs[k] > probs[b]) b = k;
    return { value: b, probs, label: classNamesOf(d)[b] };
  }

  async predict(x: number[] | ImageInput): Promise<Prediction> {
    const { d } = this.trained();
    if (isImageInput(x)) {
      // v0.9.7 그림으로 배운 모델이면 그림을 같은 방법으로 바꿔 받는다
      if (!d.imageSize) throw new EngineError('BAD_INPUT', '이 신경망은 사진을 직접 받을 수 없어요. 사진은 전이학습 모델을 쓰세요.');
      x = imageToVector(x, d.imageSize);
    }
    checkDim(x, d.features.length, '예측');
    return this.predictRow(x);
  }

  async evaluate(data: Dataset): Promise<EvalResult> {
    const { d } = this.trained();
    const t = requireTable(data, '평가');
    if (t.features.length !== d.features.length) throw new EngineError('DIM_MISMATCH', '평가 데이터의 특징 수가 학습 데이터와 달라요.');
    return buildEval(t, t.rows.map((r) => this.predictRow(r.x)), d.task);
  }

  // ----- v0.9 4단원: 공격과 설명 (N33, N15) -----
  private gradSource(): GradSource {
    const { net, d } = this.trained();
    if (d.task !== 'classification') throw new EngineError('BAD_CONFIG', '공격·강조 지도는 분류 신경망에서만 쓸 수 있어요.');
    return {
      classNames: classNamesOf(d),
      features: d.features.slice(),
      probs: async (xs) => xs.map((x) => Array.from(net.forward(x)[net.layers])),
      grads: async (xs, ys) => xs.map((x, i) => net.inputGradient(x, ys[i])),
    };
  }

  private checkRow(x: number[]) {
    checkDim(x, this.trained().d.features.length, '공격');
  }

  /** N33 FGSM 한 행 (eps 는 특징 눈금 그대로. 표준화했다면 표준편차 단위) */
  async attack(x: number[], opts?: { eps?: number; label?: number }) {
    this.checkRow(x);
    return fgsmAttack(this.gradSource(), x, opts);
  }

  async attackCurve(data: Dataset, opts?: { eps?: number[]; n?: number; seed?: number }) {
    return fgsmCurve(this.gradSource(), requireTable(data, '공격 곡선'), opts);
  }

  async attackData(data: Dataset, opts?: { eps?: number; include?: boolean; n?: number; seed?: number }) {
    return fgsmDataset(this.gradSource(), requireTable(data, '공격 데이터'), opts);
  }

  /** N15 특징별 기울기 크기 (이 한 행에서) */
  async saliency(x: number[], opts?: { label?: number }) {
    this.checkRow(x);
    return saliency(this.gradSource(), x, opts);
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'mlp', epoch: this.epoch };
    const hidden = this.config.layers ?? [];
    if (!this.net) {
      // 학습 전에도 그림을 그릴 수 있게 알 수 있는 만큼 (입력·출력 크기는 0)
      out.architecture = [0, ...hidden.map((l) => l.units), 0];
      return out;
    }
    const net = this.net;
    out.architecture = net.sizes.slice();
    out.weights = net.weights();
    out.biases = net.biases();
    out.classNames = this.data?.classNames;
    // 층 이름: 은닉1..N, 출력. 지름길이 붙은 층은 '(+지름길)'
    const names = net.W.map((_, l) => (l === net.layers - 1 ? '출력' : `은닉${l + 1}${net.skips(l) ? '(+지름길)' : ''}`));
    if (this.gradHistory.length) {
      out.gradNorms = net.epochGradNorms.map((norm, l) => ({ layer: names[l], norm }));
      out.gradHistory = this.gradHistory.map((g) => g.slice());
    }
    if (net.firstGradNorms) out.firstGradNorms = net.firstGradNorms.map((norm, l) => ({ layer: names[l], norm }));
    if (req.activationsFor) {
      checkDim(req.activationsFor, net.sizes[0], '뉴런 출력 보기');
      out.activations = net.forward(req.activationsFor).map((a) => Array.from(a));
    }
    if (req.grid && this.task === 'classification') {
      if (net.sizes[0] !== 2) throw new EngineError('DIM_MISMATCH', `결정 경계는 특징이 2개일 때만 그릴 수 있어요. 지금은 ${net.sizes[0]}개예요.`);
      const { n, pts } = gridPoints(req.grid);
      Object.assign(out, toGrid(n, pts.map((p) => Array.from(net.forward(p)[net.layers]))));
    }
    return out;
  }
}
