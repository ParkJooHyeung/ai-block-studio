import type * as TF from '@tensorflow/tfjs';
import { nms } from '../detect/boxes';
import { matchDetections } from '../detect/boxes';
import { EngineError } from '../core/errors';
import type { Box, Dataset, EvalResult, InspectRequest, Inspection, ModelConfig, PixelDataset, Prediction, StepInfo } from '../types';
import { needNumber } from './base';
import { requirePixels } from './cnn';
import { layerNorm, makeBlockParams, TfModel, transformerBlock } from './tfbase';

/** 쿼리 하나의 예측 (vis_queries) */
export interface QueryPrediction {
  query: number;
  box: Box;
  /** 가장 높은 물체 클래스 (−1 = 물체 없음이 가장 높음) */
  cls: number;
  label: string;
  score: number;
  noObject: number;
}

/**
 * 헝가리안 매칭 (작은 크기용 완전 탐색): cost[q][t] 에서 정답 t 마다 서로 다른 쿼리를 하나씩, 합이 가장 작게.
 * 정답은 많아야 몇 개라 (쿼리 8 × 정답 3 → 336 가지) 바로 다 따져 본다. 돌려주는 값: 정답 t 의 짝 쿼리 번호.
 */
export function hungarian(cost: number[][]): number[] {
  const Q = cost.length;
  const T = cost[0]?.length ?? 0;
  if (T > Q) throw new EngineError('BAD_CONFIG', `물체(${T}개)가 쿼리(${Q}개)보다 많아요. 쿼리 수를 늘리세요.`);
  let best = Infinity;
  let bestPick: number[] = [];
  const pick: number[] = [];
  const used = new Array(Q).fill(false);
  const go = (t: number, sum: number) => {
    if (sum >= best) return;
    if (t === T) {
      best = sum;
      bestPick = pick.slice();
      return;
    }
    for (let q = 0; q < Q; q++) {
      if (used[q]) continue;
      used[q] = true;
      pick.push(q);
      go(t + 1, sum + cost[q][t]);
      pick.pop();
      used[q] = false;
    }
  };
  go(0, 0);
  return bestPick;
}

/**
 * v0.7 T33 DETR 원리판: 작은 CNN 이 그림을 8×8 = 64 조각 특징으로 만들고, 트랜스포머 인코더 1층이 조각끼리 보게 한 뒤,
 * 배우는 쿼리 queries 개가 (서로 셀프 어텐션 + 그림 조각에 크로스 어텐션) 해서 쿼리마다 [클래스 또는 '물체 없음', 상자] 를 하나씩 낸다.
 * 학습 때는 헝가리안 매칭으로 쿼리와 정답을 일대일로 짝지어, 짝이 없는 쿼리는 '물체 없음' 을 배우게 한다. 그래서 NMS 가 필요 없다.
 */
export interface DetrCheckpoint {
  kind: 'detr';
  queries: number;
  dim: number;
  size: number;
  epochs: number;
  classNames: string[];
  vars: Record<string, { shape: number[]; b64: string }>;
}

export class DETRModel extends TfModel {
  readonly type = 'detr' as const;
  readonly task = 'classification' as const;
  private shape?: [number, number];
  private classNames: string[] = [];
  private C = 0;
  private D = 32;
  private grid = 8;

  protected defaultLr() {
    return 0.002;
  }

  protected validate(c: ModelConfig) {
    needNumber(c.queries, '쿼리 수', 1, 20, true);
    needNumber(c.dim, '차원', 8, 128, true);
    needNumber(c.learningRate, '학습률', 0, 1);
  }

  protected structuralChange(a: ModelConfig, b: ModelConfig) {
    return a.queries !== b.queries || a.seed !== b.seed || a.dim !== b.dim || a.checkpoint !== b.checkpoint;
  }

  protected resetState() {
    this.shape = undefined;
  }

  private get Q() {
    return this.config.queries ?? 8;
  }

  private bind(data: Dataset | undefined, who: string) {
    const d = requirePixels(data, who);
    if (!d.rows.some((r) => r.boxes)) throw new EngineError('BAD_INPUT', `${who}: 상자 정답이 있는 탐지 데이터가 필요해요. ("도형 장면" 데이터)`);
    if (d.channels !== 1) throw new EngineError('BAD_INPUT', `${who}: 흑백 그림만 돼요.`);
    if (this.shape) {
      if (this.shape[0] !== d.height || this.shape[1] !== d.width) throw new EngineError('DIM_MISMATCH', '그림 크기가 바뀌었어요. 처음부터 다시 실행하세요.');
      return d;
    }
    if (d.width % 8 || d.height % 8) throw new EngineError('BAD_INPUT', '그림 가로·세로가 8의 배수여야 해요.');
    this.shape = [d.height, d.width];
    this.classNames = d.classNames.slice();
    this.C = d.classNames.length;
    const D = (this.D = this.config.dim ?? 32);
    this.grid = (d.height / 8) * (d.width / 8);
    this.param('K1', [3, 3, 1, 8], Math.sqrt(2 / 9));
    this.param('k1', [8], 0);
    this.param('K2', [3, 3, 8, 16], Math.sqrt(2 / 72));
    this.param('k2', [16], 0);
    this.param('K3', [3, 3, 16, D], Math.sqrt(2 / 144));
    this.param('k3', [D], 0);
    this.param('pos', [this.grid, D], 0.1);
    makeBlockParams(this, 0, D); // 인코더
    this.param('query', [this.Q, D], 1);
    // 쿼리마다 기준점 (격자처럼 고르게 퍼뜨려 시작, 학습으로 움직임). 상자 = 기준점 + 고침 (Anchor/Deformable DETR 식으로 빨리 배운다)
    const Q = this.Q;
    const cols = Math.ceil(Math.sqrt(Q));
    const rowsN = Math.ceil(Q / cols);
    const ref = Array.from({ length: Q }, (_, q) => {
      const cx = ((q % cols) + 0.5) / cols;
      const cy = (Math.floor(q / cols) + 0.5) / rowsN;
      return [Math.log(cx / (1 - cx)), Math.log(cy / (1 - cy))];
    });
    this.param('ref', [Q, 2], 0);
    this.vars.ref.assign(this.tf!.tensor2d(ref));
    this.param('Wr', [2, D], 1);
    makeBlockParams(this, 1, D); // 쿼리끼리
    for (let l = 0; l < 2; l++) {
      this.param(`lncg${l}`, [D], 'ones');
      this.param(`lncb${l}`, [D], 0);
      for (const k of ['Cq', 'Ck', 'Cv', 'Co']) this.param(`${k}${l}`, [D, D], Math.sqrt(1 / D));
      this.param(`lnfg${l}`, [D], 'ones');
      this.param(`lnfb${l}`, [D], 0);
      this.param(`F1${l}`, [D, 2 * D], Math.sqrt(2 / D));
      this.param(`f1${l}`, [2 * D], 0);
      this.param(`F2${l}`, [2 * D, D], Math.sqrt(1 / (2 * D)));
      this.param(`f2${l}`, [D], 0);
    }
    this.param('lnog', [D], 'ones');
    this.param('lnob', [D], 0);
    this.param('Wcls', [D, this.C + 1], Math.sqrt(1 / D));
    this.param('bcls', [this.C + 1], 0);
    this.param('Wb1', [D, D], Math.sqrt(2 / D));
    this.param('bb1', [D], 0);
    this.param('Wb2', [D, 4], 0.01);
    this.param('bb2', [4], 0);
    this.vars.bb2.assign(this.tf!.tensor1d([0, 0, -1.5, -1.5]));
    // 미리 학습한 체크포인트에서 이어 학습 (GPU 없는 기기에서 30에폭 처음부터는 3~4분 걸려서)
    const ck = this.config.checkpoint as DetrCheckpoint | undefined;
    if (ck) {
      if (ck.queries !== Q || ck.dim !== D || ck.size !== d.height) throw new EngineError('BAD_CONFIG', `미리 학습한 DETR 은 쿼리 ${ck.queries}개·${ck.size}×${ck.size} 그림용이에요.`);
      this.loadVars(ck.vars);
      this.epoch = ck.epochs;
    }
    return d;
  }

  /** 체크포인트 만들기 (scripts/build-detr.ts) */
  async exportCheckpoint(): Promise<DetrCheckpoint> {
    return { kind: 'detr', queries: this.Q, dim: this.D, size: this.shape![0], epochs: this.epoch, classNames: this.classNames.slice(), vars: await this.exportVars() };
  }

  private images(rows: PixelDataset['rows']) {
    const [h, w] = this.shape!;
    const buf = new Float32Array(rows.length * h * w);
    rows.forEach((r, i) => buf.set(r.x, i * h * w));
    return this.tf!.tensor4d(buf, [rows.length, h, w, 1]);
  }

  /** 앞으로 계산: 클래스 로짓 [B,Q,C+1], 상자 [B,Q,4] (cx,cy,w,h 0~1), 크로스 어텐션 [B,Q,64] */
  private forward(x: TF.Tensor4D) {
    const tf = this.tf!;
    const v = this.vars;
    const B = x.shape[0];
    const D = this.D;
    const Q = this.Q;
    const conv = (z: TF.Tensor4D, K: TF.Tensor, b: TF.Tensor) => tf.maxPool(tf.relu(tf.add(tf.conv2d(z, K as TF.Tensor4D, 1, 'same'), b)) as TF.Tensor4D, 2, 2, 'valid');
    // 맨 앞에서 2배로 줄이고(64 → 32) 마지막 풀링을 빼서 격자는 그대로 8×8. 몸통 계산이 약 4분의 1
    let f = conv(tf.avgPool(x, 2, 2, 'valid') as TF.Tensor4D, v.K1, v.k1);
    f = conv(f, v.K2, v.k2);
    f = tf.relu(tf.add(tf.conv2d(f, v.K3 as TF.Tensor4D, 1, 'same'), v.k3)) as TF.Tensor4D;
    let mem = tf.add(tf.reshape(f, [B, this.grid, D]), v.pos) as TF.Tensor3D;
    mem = transformerBlock(tf, mem, v, 0, 2, false).x;
    // 쿼리 = 배우는 벡터 + 기준점 위치 정보
    const qpos = tf.sin(tf.matMul(tf.sigmoid(v.ref) as TF.Tensor2D, v.Wr as TF.Tensor2D));
    let q = tf.tile(tf.expandDims(tf.add(v.query, qpos), 0), [B, 1, 1]) as TF.Tensor3D;
    q = transformerBlock(tf, q, v, 1, 2, false).x;
    // 크로스 어텐션 2번: 쿼리가 그림 조각을 보고, 본 것을 바탕으로 한 번 더 본다 (첫 번은 모든 그림에서 쿼리가 같아서 한 번으로는 부족)
    const proj = (z: TF.Tensor, W: TF.Tensor, T: number) => tf.reshape(tf.matMul(tf.reshape(z, [B * T, D]), W as TF.Tensor2D), [B, T, D]);
    let att = undefined as unknown as TF.Tensor3D;
    for (let l = 0; l < 2; l++) {
      const qn = layerNorm(tf, q, v[`lncg${l}`], v[`lncb${l}`]);
      att = tf.softmax(tf.div(tf.matMul(proj(qn, v[`Cq${l}`], Q), proj(mem, v[`Ck${l}`], this.grid), false, true), Math.sqrt(D)), -1) as TF.Tensor3D;
      q = tf.add(q, proj(tf.matMul(att, proj(mem, v[`Cv${l}`], this.grid)), v[`Co${l}`], Q)) as TF.Tensor3D;
      const hn = tf.reshape(layerNorm(tf, q, v[`lnfg${l}`], v[`lnfb${l}`]), [B * Q, D]) as TF.Tensor2D;
      q = tf.add(q, tf.reshape(tf.add(tf.matMul(tf.relu(tf.add(tf.matMul(hn, v[`F1${l}`] as TF.Tensor2D), v[`f1${l}`])), v[`F2${l}`] as TF.Tensor2D), v[`f2${l}`]), [B, Q, D])) as TF.Tensor3D;
    }
    const h = tf.reshape(layerNorm(tf, q, v.lnog, v.lnob), [B * Q, D]) as TF.Tensor2D;
    const logits = tf.reshape(tf.add(tf.matMul(h, v.Wcls as TF.Tensor2D), v.bcls), [B, Q, this.C + 1]) as TF.Tensor3D;
    const delta = tf.reshape(tf.add(tf.matMul(tf.relu(tf.add(tf.matMul(h, v.Wb1 as TF.Tensor2D), v.bb1)), v.Wb2 as TF.Tensor2D), v.bb2), [B, Q, 4]);
    const refFull = tf.concat([v.ref, tf.zeros([Q, 2])], 1);
    const box = tf.sigmoid(tf.add(delta, refFull)) as TF.Tensor3D;
    return { logits, box, att };
  }

  private flip(r: PixelDataset['rows'][number]): PixelDataset['rows'][number] {
    const fx = this.rng.next() < 0.5;
    const fy = this.rng.next() < 0.5;
    if (!fx && !fy) return r;
    const [h, w] = this.shape!;
    const x = new Float32Array(h * w);
    for (let yy = 0; yy < h; yy++) for (let xx = 0; xx < w; xx++) x[yy * w + xx] = r.x[(fy ? h - 1 - yy : yy) * w + (fx ? w - 1 - xx : xx)];
    return { x, y: r.y, boxes: r.boxes?.map((b) => ({ ...b, x: fx ? 1 - b.x - b.w : b.x, y: fy ? 1 - b.y - b.h : b.y })) };
  }

  private static cxcy(b: Box) {
    return [b.x + b.w / 2, b.y + b.h / 2, b.w, b.h];
  }

  async step(data: Dataset, opts: { validation?: Dataset } = {}): Promise<StepInfo> {
    this.alive();
    await this.ensureTf();
    const d = this.bind(data, 'DETR');
    const tf = this.tf!;
    const t0 = performance.now();
    const Q = this.Q;
    const K = this.C + 1;
    const order = this.rng.shuffle(d.rows.map((_, i) => i));
    const bs = this.config.batchSize ?? 32; // 16 → 32: 매칭용 읽어 오기가 반으로 줄어 에폭 7초 → 5.7초, 정밀도도 올랐다
    let sum = 0;
    let n = 0;
    for (let s = 0; s < order.length; s += bs) {
      // 좌우·위아래 뒤집기로 데이터 불리기 (상자도 같이 뒤집는다). augment: false 로 끈다
      const rows = order.slice(s, s + bs).map((i) => (this.config.augment === false ? d.rows[i] : this.flip(d.rows[i])));
      const B = rows.length;
      const x = this.images(rows);
      // 1) 지금 예측으로 헝가리안 매칭
      const { probs, boxes } = tf.tidy(() => {
        const o = this.forward(x);
        return { probs: tf.softmax(o.logits, -1), boxes: o.box };
      });
      const P = (await probs.array()) as number[][][];
      const Bx = (await boxes.array()) as number[][][];
      tf.dispose([probs, boxes]);
      const tgtCls = new Int32Array(B * Q).fill(this.C);
      const wCls = new Float32Array(B * Q).fill(0.1);
      const tgtBox = new Float32Array(B * Q * 4);
      const mBox = new Float32Array(B * Q);
      let matched = 0;
      rows.forEach((r, b) => {
        const ts = (r.boxes ?? []).slice(0, Q);
        if (!ts.length) return;
        const cost = P[b].map((p, q) => ts.map((t) => -p[t.cls] + 5 * DETRModel.cxcy(t).reduce((a, v, j) => a + Math.abs(v - Bx[b][q][j]), 0)));
        hungarian(cost).forEach((q, t) => {
          const i = b * Q + q;
          tgtCls[i] = ts[t].cls;
          wCls[i] = 1;
          tgtBox.set(DETRModel.cxcy(ts[t]), i * 4);
          mBox[i] = 1;
          matched++;
        });
      });
      const yC = tf.oneHot(tf.tensor1d(tgtCls, 'int32'), K);
      const wC = tf.tensor1d(wCls);
      const yB = tf.tensor2d(tgtBox, [B * Q, 4]);
      const mB = tf.tensor2d(mBox, [B * Q, 1]);
      // 2) 짝 정해진 대로 손실: 클래스 (물체 없음은 무게 0.1) + 상자 L1 ×5
      const loss = await this.trainOn(() => {
        const o = this.forward(x);
        const lp = tf.logSoftmax(tf.reshape(o.logits, [B * Q, K]));
        const ce = tf.div(tf.sum(tf.mul(tf.neg(tf.sum(tf.mul(yC, lp), 1)), wC)), tf.sum(wC));
        const l1 = tf.div(tf.sum(tf.mul(tf.abs(tf.sub(tf.reshape(o.box, [B * Q, 4]), yB)), mB)), Math.max(1, matched));
        // GIoU 손실 (상자가 겹치는 정도를 직접 키운다)
        const pb = tf.reshape(o.box, [B * Q, 4]);
        const [pcx, pcy, pw, ph] = tf.split(pb, 4, 1);
        const [tcx, tcy, tw, th] = tf.split(yB, 4, 1);
        const px1 = tf.sub(pcx, tf.div(pw, 2)), px2 = tf.add(pcx, tf.div(pw, 2)), py1 = tf.sub(pcy, tf.div(ph, 2)), py2 = tf.add(pcy, tf.div(ph, 2));
        const tx1 = tf.sub(tcx, tf.div(tw, 2)), tx2 = tf.add(tcx, tf.div(tw, 2)), ty1 = tf.sub(tcy, tf.div(th, 2)), ty2 = tf.add(tcy, tf.div(th, 2));
        const inter = tf.mul(tf.relu(tf.sub(tf.minimum(px2, tx2), tf.maximum(px1, tx1))), tf.relu(tf.sub(tf.minimum(py2, ty2), tf.maximum(py1, ty1))));
        const uni = tf.sub(tf.add(tf.mul(pw, ph), tf.mul(tw, th)), inter);
        const encl = tf.mul(tf.sub(tf.maximum(px2, tx2), tf.minimum(px1, tx1)), tf.sub(tf.maximum(py2, ty2), tf.minimum(py1, ty1)));
        const giou = tf.sub(tf.div(inter, tf.add(uni, 1e-6)), tf.div(tf.sub(encl, uni), tf.add(encl, 1e-6)));
        const lg = tf.div(tf.sum(tf.mul(tf.sub(1, giou), mB)), Math.max(1, matched));
        return tf.add(tf.add(ce, tf.mul(l1, 5)), tf.mul(lg, 2)) as TF.Scalar;
      });
      tf.dispose([x, yC, wC, yB, mB]);
      sum += loss * B;
      n += B;
      await new Promise((r) => setTimeout(r, 0));
    }
    this.epoch++;
    const info: StepInfo = { epoch: this.epoch, loss: sum / Math.max(1, n), ...this.timeInfo(t0) };
    if (opts.validation) info.valAccuracy = (await this.evaluate(opts.validation)).recall;
    return info;
  }

  private ready() {
    if (!this.shape) throw new EngineError('NOT_TRAINED', 'DETR 을 먼저 학습시키세요.');
  }

  private pixelsOf(image: unknown): Float32Array {
    const [h, w] = this.shape!;
    const x = (image as { x?: ArrayLike<number> }).x ?? (image as ArrayLike<number>);
    if (!x || x.length !== h * w) throw new EngineError('DIM_MISMATCH', `그림 크기가 학습 때(${w}×${h})와 달라요.`);
    return Float32Array.from(x as ArrayLike<number>);
  }

  /** 쿼리마다 예측 전부 (vis_queries): 물체 없음 확률 포함 */
  async queryPredictions(rows: { x: ArrayLike<number> }[]): Promise<QueryPrediction[][]> {
    this.ready();
    const tf = this.tf!;
    const out: QueryPrediction[][] = [];
    for (let s = 0; s < rows.length; s += 64) {
      const part = rows.slice(s, s + 64).map((r) => ({ x: this.pixelsOf(r), y: 0 }));
      const x = this.images(part);
      const { probs, boxes } = tf.tidy(() => {
        const o = this.forward(x);
        return { probs: tf.softmax(o.logits, -1), boxes: o.box };
      });
      const P = (await probs.array()) as number[][][];
      const Bx = (await boxes.array()) as number[][][];
      tf.dispose([x, probs, boxes]);
      P.forEach((pb, b) =>
        out.push(
          pb.map((p, q) => {
            const real = p.slice(0, this.C);
            const best = real.indexOf(Math.max(...real));
            const [cx, cy, w, h] = Bx[b][q];
            const isObj = real[best] >= p[this.C];
            return {
              query: q,
              box: { x: cx - w / 2, y: cy - h / 2, w, h, cls: best, score: real[best], label: this.classNames[best] },
              cls: isObj ? best : -1,
              label: isObj ? this.classNames[best] : '물체 없음',
              score: real[best],
              noObject: p[this.C],
            };
          }),
        ),
      );
    }
    return out;
  }

  private async detectRows(rows: { x: ArrayLike<number> }[], { score = 0.5, nms: useNms = false, iou = 0.5 }: { score?: number; nms?: boolean; iou?: number }) {
    const qp = await this.queryPredictions(rows);
    return qp.map((qs) => {
      const b = qs.filter((q) => q.score >= score).map((q) => q.box);
      return useNms ? nms(b, { iou }) : b;
    });
  }

  async detect(image: unknown, opts: { score?: number; nms?: boolean; iou?: number } = {}): Promise<Box[]> {
    this.ready();
    return (await this.detectRows([{ x: this.pixelsOf(image) }], opts))[0];
  }

  async predict(x: unknown): Promise<Prediction> {
    const boxes = await this.detect(x);
    const best = boxes.sort((a, b) => (b.score ?? 0) - (a.score ?? 0))[0];
    return best ? { value: best.cls, label: best.label } : { value: -1, label: '없음' };
  }

  /** 정밀도·재현율·meanIoU (IoU 0.5). 기본은 NMS 없이 (DETR 은 필요 없음), nms: true 로 비교 */
  async evaluate(data: Dataset, { score = 0.5, nms: useNms = false }: { score?: number; nms?: boolean } = {}): Promise<EvalResult & { meanIoU: number; precision: number; recall: number; duplicates: number }> {
    this.ready();
    const d = requirePixels(data, '평가');
    const preds = await this.detectRows(d.rows, { score, nms: useNms });
    const m = matchDetections(preds, d.rows.map((r) => r.boxes ?? []));
    // 같은 물체를 두 쿼리가 잡은 경우 (같은 클래스, IoU ≥ 0.5)
    let dup = 0;
    preds.forEach((ps) => ps.forEach((a, i) => ps.slice(i + 1).forEach((b) => a.cls === b.cls && iouOf(a, b) >= 0.5 && dup++)));
    return { count: d.rows.length, precision: m.precision, recall: m.recall, meanIoU: m.meanIoU, accuracy: m.recall, duplicates: dup, classNames: this.classNames.slice() };
  }

  async inspect(req: InspectRequest = {}): Promise<Inspection> {
    const out: Inspection = { type: 'detr', epoch: this.epoch };
    if (!this.shape) return out;
    out.totalParams = this.totalParams();
    if (req.gridFor) (out as Inspection & { queries?: QueryPrediction[] }).queries = (await this.queryPredictions([{ x: req.gridFor as number[] }]))[0];
    return out;
  }
}

function iouOf(a: Box, b: Box) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return i / (a.w * a.h + b.w * b.h - i || 1);
}
