import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';

/** 순서 데이터 (T9, T10). 토큰은 vocab 의 번호 */
export interface SequenceDataset {
  kind: 'sequence';
  name: string;
  vocab: string[];
  /** 'next' = 다음 토큰 맞히기(글자 생성), 'classify' = 순서 전체 → 클래스 하나 */
  task: 'next' | 'classify';
  sequences: number[][];
  labels?: number[];
  classNames?: string[];
  /** classify: 순서마다 "기억해야 할 거리" (remember_first = 길이−1, brackets = 길이) */
  distances?: number[];
  /** next: 원문 문장 */
  text?: string[];
  /** v0.6 next: 순서마다 손실을 셀 첫 자리 (그 앞 = 문제 부분이라 맞히지 않음). 덧셈 과제 */
  lossFrom?: number[];
  /** v0.6 덧셈 과제: 순서마다 문제 */
  problems?: ArithProblem[];
  /** v0.6 덧셈 과제: 'direct' = 답만, 'steps' = 자릿수별 풀이 뒤 답 */
  arithMode?: 'direct' | 'steps';
}

export interface ArithProblem {
  a: number;
  b: number;
  answer: number;
  /** 받아올림이 한 번이라도 있는지 */
  carry: boolean;
}

export const END = '\n';

/**
 * 문장 → 글자 단위 순서 데이터 ('next' 과제). 문장마다 끝에 줄바꿈(END)을 붙여 "문장이 끝난다"도 배우게 한다.
 * window 보다 긴 문장은 window+1 글자씩 겹치지 않게 자른다 (기본 window 40).
 */
export function textToSequences(text: string | string[], opts: { window?: number; name?: string; vocab?: string[] } = {}): SequenceDataset {
  const lines = (Array.isArray(text) ? text : text.split(/\r?\n/)).map((s) => s.trim()).filter(Boolean);
  if (!lines.length) throw new EngineError('NO_DATA', '문장이 하나도 없어요.');
  const win = Math.max(2, Math.min(200, Math.round(opts.window ?? 40)));
  const chars = new Set<string>([END]);
  for (const l of lines) for (const c of Array.from(l)) chars.add(c);
  const vocab = opts.vocab ?? [END, ...[...chars].filter((c) => c !== END).sort()];
  const idx = new Map(vocab.map((c, i) => [c, i]));
  const sequences: number[][] = [];
  for (const l of lines) {
    const ids = [...Array.from(l), END].map((c) => {
      const i = idx.get(c);
      if (i === undefined) throw new EngineError('BAD_INPUT', `'${c}' 글자는 글자 사전에 없어요.`);
      return i;
    });
    if (ids.length <= win + 1) sequences.push(ids);
    else for (let s = 0; s < ids.length - 1; s += win) sequences.push(ids.slice(s, s + win + 1));
  }
  return { kind: 'sequence', name: opts.name ?? '문장 데이터', vocab, task: 'next', sequences: sequences.filter((s) => s.length >= 2), text: lines };
}

export function encode(d: { vocab: string[] }, text: string): number[] {
  const idx = new Map(d.vocab.map((c, i) => [c, i]));
  return Array.from(text).map((c) => {
    const i = idx.get(c);
    if (i === undefined) throw new EngineError('BAD_INPUT', `'${c}' 글자는 배운 적 없는 글자예요.`);
    return i;
  });
}

export function decode(d: { vocab: string[] }, ids: number[]): string {
  return ids.map((i) => d.vocab[i] ?? '').join('');
}

/**
 * T10 합성 과제.
 * - remember_first: 첫 글자(가·나·다·라 중 하나)를 length−1 개의 글자 뒤까지 기억해 맞히기. 우연이면 25%.
 *   뒤 글자는 8종(가~아) 전체에서 무작위라 목표 글자가 또 나올 수 있다 ("처음" 것만 기억). 콘텐츠 T10 시뮬과 같은 정의.
 *   easy: true 면 뒤 글자에서 가~라를 빼서 더 쉽게.
 *   mixed: true 면 길이를 2~length 에서 고르게 섞는다 (거리별 정확도 막대를 여러 개 그릴 때).
 * - brackets: '(' ')' 로 된 순서가 짝이 맞는지. 맞는 것과 하나만 어긋난 것이 반반.
 */
export function generateSequenceTask(
  kind: 'remember_first' | 'brackets',
  { n, length, seed = 1, easy = false, mixed = false }: { n: number; length: number; seed?: number; easy?: boolean; mixed?: boolean },
): SequenceDataset {
  const rng = new Rng(seed);
  const L = Math.max(2, Math.min(200, Math.round(length)));
  if (!(n >= 2 && n <= 20000)) throw new EngineError('BAD_CONFIG', '순서 개수는 2~20000 사이여야 해요.');
  if (kind === 'remember_first') {
    const vocab = ['가', '나', '다', '라', '마', '바', '사', '아'];
    const sequences: number[][] = [];
    const labels: number[] = [];
    for (let i = 0; i < n; i++) {
      const y = i % 4;
      const s = [y];
      const len = mixed ? 2 + rng.int(L - 1) : L;
      for (let t = 1; t < len; t++) s.push(easy ? 4 + rng.int(4) : rng.int(8));
      sequences.push(s);
      labels.push(y);
    }
    return { kind: 'sequence', name: `첫 글자 기억하기 (길이 ${L})`, vocab, task: 'classify', sequences, labels, classNames: vocab.slice(0, 4), distances: sequences.map((q) => q.length - 1) };
  }
  if (kind === 'brackets') {
    const half = Math.max(1, Math.floor(L / 2));
    const vocab = ['(', ')'];
    const sequences: number[][] = [];
    const labels: number[] = [];
    for (let i = 0; i < n; i++) {
      // 무작위 균형 괄호 (Dyck 경로)
      const s: number[] = [];
      let open = 0;
      let left = half;
      while (s.length < 2 * half) {
        const canOpen = left > 0;
        const canClose = open > 0;
        if (canOpen && (!canClose || rng.next() < 0.5)) {
          s.push(0);
          open++;
          left--;
        } else {
          s.push(1);
          open--;
        }
      }
      let valid = 1;
      if (i % 2 === 1) {
        // 한 군데를 뒤집어 짝이 틀리게
        const j = rng.int(s.length);
        s[j] = 1 - s[j];
        valid = 0;
      }
      sequences.push(s);
      labels.push(valid);
    }
    return { kind: 'sequence', name: `괄호 짝 맞추기 (길이 ${2 * half})`, vocab, task: 'classify', sequences, labels, classNames: ['틀림', '맞음'], distances: labels.map(() => 2 * half) };
  }
  throw new EngineError('BAD_CONFIG', `'${kind}' 과제는 없어요.`);
}

/** 여러 순서 데이터 합치기 (거리별 비교용: 길이 5·10·20 데이터를 한 평가로). vocab 이 같아야 한다 */
export function concatSequences(ds: SequenceDataset[], name?: string): SequenceDataset {
  if (!ds.length) throw new EngineError('NO_DATA', '합칠 데이터가 없어요.');
  const v = ds[0].vocab.join('\u0000');
  if (ds.some((d) => d.vocab.join('\u0000') !== v || d.task !== ds[0].task)) throw new EngineError('BAD_INPUT', '글자 사전이나 과제가 다른 데이터는 합칠 수 없어요.');
  return {
    ...ds[0],
    name: name ?? ds.map((d) => d.name).join(' + '),
    sequences: ds.flatMap((d) => d.sequences),
    labels: ds[0].labels ? ds.flatMap((d) => d.labels ?? []) : undefined,
    distances: ds[0].distances ? ds.flatMap((d) => d.distances ?? d.sequences.map((s) => s.length)) : undefined,
  };
}
