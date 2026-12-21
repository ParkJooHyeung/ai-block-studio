/**
 * 엔진 오류. code는 프로그램이 분기할 때, message는 학생에게 보여줄 한국어 문장.
 * 블록 실행기(F9)는 message를 해당 블록 옆 말풍선에 그대로 띄우면 된다.
 */
export class EngineError extends Error {
  constructor(public code: EngineErrorCode, message: string, public detail?: unknown) {
    super(message);
    this.name = 'EngineError';
  }
}

export type EngineErrorCode =
  | 'NO_DATA'
  | 'NOT_TRAINED'
  | 'BAD_CONFIG'
  | 'BAD_INPUT'
  | 'DIM_MISMATCH'
  | 'CSV_PARSE'
  | 'UNKNOWN_MODEL'
  | 'UNKNOWN_STEP'
  | 'NO_FEATURE_EXTRACTOR'
  | 'ABORTED'
  | 'NO_VARIABLE';
