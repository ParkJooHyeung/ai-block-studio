import { EngineError } from '../core/errors';
import { sleep0 } from '../core/util';
import type { Dataset, EvalResult, FitOptions, ImageInput, InspectRequest, Inspection, ModelConfig, ModelHandle, ModelType, Prediction, StepInfo } from '../types';

/** 모든 모델의 공통 부분: 설정, 반복 학습 루프, 중단 처리 */
export abstract class BaseModel implements ModelHandle {
  abstract readonly type: ModelType;
  config: ModelConfig;
  protected disposed = false;
  protected epoch = 0;

  constructor(config: ModelConfig = {}) {
    this.config = { ...config };
    this.validate(this.config);
  }

  /** 설정 값 검사. 잘못되면 EngineError('BAD_CONFIG') */
  protected validate(_c: ModelConfig): void {}

  configure(patch: Partial<ModelConfig>): void {
    const next = { ...this.config, ...patch };
    this.validate(next);
    const structural = this.structuralChange(this.config, next);
    this.config = next;
    if (structural) this.reset();
  }

  /** 이 변경이 모델을 처음부터 다시 만들어야 하는지 (예: 층 구성 변경) */
  protected structuralChange(_a: ModelConfig, _b: ModelConfig): boolean {
    return false;
  }

  abstract reset(): void;
  abstract step(data: Dataset, opts?: { validation?: Dataset }): Promise<StepInfo>;
  abstract predict(x: number[] | ImageInput): Promise<Prediction>;
  abstract evaluate(data: Dataset): Promise<EvalResult>;
  abstract inspect(req?: InspectRequest): Promise<Inspection>;

  /** 기본 fit: epochs 번 step 반복. 매 걸음 onStep, 일정 시간마다 화면에 양보 */
  async fit(data: Dataset, opts: FitOptions = {}): Promise<StepInfo> {
    this.alive();
    const epochs = Math.max(1, Math.round(opts.epochs ?? 1));
    let last: StepInfo | undefined;
    let t = Date.now();
    for (let e = 0; e < epochs; e++) {
      if (opts.signal?.aborted) break;
      last = await this.step(data, { validation: opts.validation });
      opts.onStep?.(last);
      if (last.diverged || last.converged) break;
      // 메인 스레드에서 돌아도 화면이 멈추지 않게 약 30ms마다 양보
      if (Date.now() - t > 30) {
        await sleep0();
        t = Date.now();
      }
    }
    return last ?? { epoch: this.epoch };
  }

  dispose(): void {
    this.disposed = true;
  }

  protected alive() {
    if (this.disposed) throw new EngineError('BAD_CONFIG', '이미 지운 모델이에요. 모델 블록을 다시 실행하세요.');
  }
}

export function needNumber(v: unknown, name: string, min: number, max: number, integer = false) {
  if (v === undefined) return;
  if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max || (integer && !Number.isInteger(v)))
    throw new EngineError('BAD_CONFIG', `${name} 값은 ${min}~${max} 사이${integer ? '의 정수' : ''}여야 해요. (지금: ${v})`);
}
