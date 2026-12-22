import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { END, type ArithProblem, type SequenceDataset } from './sequence';

/** 덧셈 과제의 글자 사전 (자리 수와 방식이 달라도 같다) */
export const ARITH_VOCAB = [END, '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', '=', ' ', '답'];

/**
 * 풀이 글: 일의 자리부터 "7+8=15", 받아올림이 있으면 다음 자리에 "+1" 을 더 쓴다. 끝에 " 답85".
 * 47+38 → "7+8=15 4+3+1=8 답85"
 */
export function arithSteps(a: number, b: number) {
  const da = String(a).split('').reverse().map(Number);
  const db = String(b).split('').reverse().map(Number);
  const parts: string[] = [];
  let c = 0;
  for (let i = 0; i < Math.max(da.length, db.length); i++) {
    const x = da[i] ?? 0;
    const y = db[i] ?? 0;
    const s = x + y + c;
    parts.push(`${x}+${y}${c ? '+1' : ''}=${s}`);
    c = s >= 10 ? 1 : 0;
  }
  return `${parts.join(' ')} 답${a + b}`;
}

function hasCarry(a: number, b: number) {
  let c = 0;
  for (let x = a, y = b; x > 0 || y > 0; x = Math.floor(x / 10), y = Math.floor(y / 10)) {
    c = (x % 10) + (y % 10) + (c ? 1 : 0) >= 10 ? 1 : 0;
    if (c) return true;
  }
  return false;
}

/** 문제 목록 → 학습용 순서 데이터 ("47+38=" 뒤만 손실을 센다) */
export function arithDataset(problems: ArithProblem[], mode: 'direct' | 'steps', name?: string): SequenceDataset {
  const idx = new Map(ARITH_VOCAB.map((c, i) => [c, i]));
  const text: string[] = [];
  const sequences: number[][] = [];
  const lossFrom: number[] = [];
  for (const p of problems) {
    const prompt = `${p.a}+${p.b}=`;
    const body = mode === 'steps' ? arithSteps(p.a, p.b) : String(p.answer);
    text.push(prompt + body);
    sequences.push([...Array.from(prompt + body).map((c) => idx.get(c)!), 0]);
    lossFrom.push(prompt.length);
  }
  return { kind: 'sequence', name: name ?? `덧셈 (${mode === 'steps' ? '풀이' : '바로'})`, vocab: ARITH_VOCAB.slice(), task: 'next', sequences, text, lossFrom, problems, arithMode: mode };
}

/**
 * v0.6 T27 덧셈 과제: digits 자리 두 수의 덧셈. mode 'direct' = 답만, 'steps' = 자릿수별 풀이 뒤 답.
 * 같은 seed 면 같은 문제 (방식만 바꿔 비교할 수 있다).
 */
export function generateArithTask({ n = 1000, digits = 2, mode = 'direct', seed = 1, op = 'add' }: { n?: number; digits?: number; mode?: 'direct' | 'steps'; seed?: number; op?: 'add' } = {}): SequenceDataset {
  if (op !== 'add') throw new EngineError('BAD_CONFIG', `'${op}' 과제는 아직 없어요. (add)`);
  if (!(digits >= 1 && digits <= 4)) throw new EngineError('BAD_CONFIG', '자리 수는 1~4 사이여야 해요.');
  if (!(n >= 2 && n <= 20000)) throw new EngineError('BAD_CONFIG', '문제 개수는 2~20000 사이여야 해요.');
  const rng = new Rng(seed);
  const lo = digits === 1 ? 0 : 10 ** (digits - 1);
  const hi = 10 ** digits - 1;
  const problems: ArithProblem[] = [];
  for (let i = 0; i < n; i++) {
    const a = lo + Math.floor(rng.next() * (hi - lo + 1));
    const b = lo + Math.floor(rng.next() * (hi - lo + 1));
    problems.push({ a, b, answer: a + b, carry: hasCarry(a, b) });
  }
  return arithDataset(problems, mode, `${digits}자리 덧셈 (${mode === 'steps' ? '풀이' : '바로'})`);
}

/** 같은 문제를 다른 방식으로 (train_mode 블록) */
export function arithMode(d: SequenceDataset, mode: 'direct' | 'steps'): SequenceDataset {
  if (!d.problems) throw new EngineError('BAD_INPUT', '덧셈 과제 데이터에만 학습 방식을 바꿀 수 있어요.');
  return arithDataset(d.problems, mode);
}

/** 모델이 쓴 글에서 답 꺼내기: 풀이 방식은 마지막 '답' 뒤, 바로 방식은 전체 */
export function parseArithAnswer(out: string, mode: 'direct' | 'steps'): number | null {
  const s = mode === 'steps' ? out.slice(out.lastIndexOf('답') + 1) : out;
  if (mode === 'steps' && out.lastIndexOf('답') < 0) return null;
  return /^\d+$/.test(s.trim()) ? Number(s.trim()) : null;
}

/**
 * v0.6 T14 문장 분류 과제. animal: 주어(첫 낱말)가 "강아지는"·"고양이는"이면 1, 아니면 0.
 * vocab 을 주면 그 글자 사전으로 번호를 매긴다 (사전학습한 모델과 맞추려면 사전학습 데이터의 vocab).
 */
export function labelSentences(text: string[], task: 'animal', { vocab, balance = true, seed = 1 }: { vocab?: string[]; balance?: boolean; seed?: number } = {}): SequenceDataset {
  if (task !== 'animal') throw new EngineError('BAD_CONFIG', `'${task}' 분류 과제는 없어요. (animal)`);
  const all = text.map((s) => s.trim()).filter(Boolean);
  const isPos = (l: string) => /^(강아지는|고양이는)\s/.test(l);
  let lines = all;
  if (balance) {
    // 동물 문장은 15% 쯤이라, 아닌 문장을 같은 수만큼만 골라 반반으로 맞춘다 (늘 "아님"만 말해도 85% 가 되는 것을 막는다)
    const pos = all.filter(isPos);
    const neg = new Rng(seed).shuffle(all.filter((l) => !isPos(l))).slice(0, pos.length);
    const keep = new Set([...pos, ...neg]);
    lines = all.filter((l) => keep.has(l));
  }
  const chars = new Set<string>([END]);
  for (const l of lines) for (const c of Array.from(l)) chars.add(c);
  const V = vocab ?? [END, ...[...chars].filter((c) => c !== END).sort()];
  const idx = new Map(V.map((c, i) => [c, i]));
  const sequences = lines.map((l) =>
    [...Array.from(l), END].map((c) => {
      const i = idx.get(c);
      if (i === undefined) throw new EngineError('BAD_INPUT', `'${c}' 글자는 글자 사전에 없어요.`);
      return i;
    }),
  );
  const labels = lines.map((l) => (isPos(l) ? 1 : 0));
  return { kind: 'sequence', name: '주어가 동물인가', vocab: V, task: 'classify', sequences, labels, classNames: ['동물 아님', '동물'], text: lines };
}

/**
 * v0.6 data_take: 앞에서 n 개만. stratified(기본 true) 면 클래스 비율을 지키며 고른다 (순서 분류·그림 데이터).
 */
export function takeSome<T extends SequenceDataset | { kind: 'pixels'; rows: { y: number }[] }>(d: T, n: number, { stratified = true }: { stratified?: boolean } = {}): T {
  const N = Math.max(0, Math.round(n));
  if (Array.isArray((d as { rows?: unknown }).rows)) {
    const rows = (d as { rows: { y: number }[] }).rows;
    return { ...d, rows: pickIdx(rows.map((r) => r.y), N, stratified).map((i) => rows[i]) } as T;
  }
  const s = d as SequenceDataset;
  if (!s.labels || !stratified) {
    const ix = Array.from({ length: Math.min(N, s.sequences.length) }, (_, i) => i);
    return subsetSeq(s, ix) as T;
  }
  return subsetSeq(s, pickIdx(s.labels, N, true)) as T;
}

function pickIdx(labels: number[], n: number, stratified: boolean) {
  if (!stratified) return labels.slice(0, n).map((_, i) => i);
  const groups = new Map<number, number[]>();
  labels.forEach((y, i) => (groups.get(y) ?? groups.set(y, []).get(y)!).push(i));
  const total = labels.length;
  const out: number[] = [];
  // 클래스마다 비율대로, 남는 자리는 앞 클래스부터
  const keys = [...groups.keys()].sort((a, b) => a - b);
  const quota = keys.map((k) => Math.floor((groups.get(k)!.length / total) * n));
  let rest = n - quota.reduce((a, b) => a + b, 0);
  keys.forEach((k, j) => {
    const extra = rest > 0 && groups.get(k)!.length > quota[j] ? 1 : 0;
    rest -= extra;
    out.push(...groups.get(k)!.slice(0, quota[j] + extra));
  });
  return out.sort((a, b) => a - b);
}

function subsetSeq(s: SequenceDataset, ix: number[]): SequenceDataset {
  const pick = <V>(a?: V[]) => (a ? ix.map((i) => a[i]) : undefined);
  return { ...s, sequences: ix.map((i) => s.sequences[i]), labels: pick(s.labels), distances: pick(s.distances), lossFrom: pick(s.lossFrom), problems: pick(s.problems), text: s.task === 'classify' ? pick(s.text) : s.text };
}
