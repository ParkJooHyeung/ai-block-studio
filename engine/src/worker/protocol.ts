/** 메인 스레드 ↔ Worker 메시지 형식 (내부용) */
export type Req =
  | { id: number; op: 'engine'; method: string; args: unknown[] }
  | { id: number; op: 'model'; handle: number; method: string; args: unknown[] }
  | { id: number; op: 'putData'; dataId: number; data: unknown }
  | { id: number; op: 'abort'; target: number };

export type Res =
  | { id: number; ok: true; value: unknown }
  | { id: number; ok: false; error: { code?: string; message: string; detail?: unknown } }
  | { id: number; event: 'step'; value: unknown };

/** 데이터셋 참조 (이미 Worker 에 보낸 데이터는 번호로만 보낸다) */
export interface DataRef {
  __dataRef: number;
}

export const isDataRef = (v: unknown): v is DataRef => !!v && typeof v === 'object' && '__dataRef' in (v as object);
