import { EngineError } from '../core/errors';
import { END, type SequenceDataset } from './sequence';

export interface BPEResult {
  /** 다음 토큰 맞히기용 순서 데이터 (토큰 = 글자 또는 합쳐진 조각). 문장 끝에 END('\n') */
  data: SequenceDataset;
  /** 합친 순서대로 [왼쪽, 오른쪽, 새 조각, 그때 빈도] */
  merges: { a: string; b: string; token: string; count: number }[];
  /** 사전 크기 = 처음 글자 종류(띄어쓰기 제외) + 합친 횟수 (합쳐서 안 쓰이게 된 글자도 사전에 남는다) */
  vocabSize: number;
  /** 문장당 평균 토큰 수 (띄어쓰기·END 제외) */
  avgTokens: number;
  /** 글자 단위일 때 문장당 평균 토큰 수 (띄어쓰기 제외, 비교용) */
  avgChars: number;
}

/**
 * N23 BPE 토큰화 (T22). 글자 단위에서 시작해, 가장 자주 붙어 나오는 두 조각을 하나로 합치기를 merges 번 한다.
 * 띄어쓰기는 경계: 공백 토큰은 다른 조각과 합치지 않는다. 빈도가 같으면 문장 순서대로 먼저 나온 쌍.
 */
export function bpe(text: string | string[], { merges = 50, name = 'BPE 문장' }: { merges?: number; name?: string } = {}): BPEResult {
  const lines = (Array.isArray(text) ? text : text.split(/\n/)).map((l) => l.trim()).filter(Boolean);
  if (!lines.length) throw new EngineError('NO_DATA', '문장이 하나도 없어요.');
  if (!(merges >= 0 && merges <= 5000)) throw new EngineError('BAD_CONFIG', '합치기 횟수는 0~5000 사이여야 해요.');
  let seqs = lines.map((l) => [...l]);
  const nonSpace = (q: string[]) => q.filter((t) => t !== ' ').length;
  const avgChars = seqs.reduce((s, q) => s + nonSpace(q), 0) / seqs.length;
  const baseVocab = new Set(seqs.flat().filter((t) => t !== ' ')).size;
  const done: BPEResult['merges'] = [];
  for (let m = 0; m < merges; m++) {
    const cnt = new Map<string, { n: number; first: number }>();
    let order = 0;
    for (const q of seqs)
      for (let i = 0; i + 1 < q.length; i++) {
        if (q[i] === ' ' || q[i + 1] === ' ') continue;
        const k = q[i] + '\u0000' + q[i + 1];
        const e = cnt.get(k);
        if (e) e.n++;
        else cnt.set(k, { n: 1, first: order++ });
      }
    let best: string | undefined;
    let bn = 1;
    let bf = Infinity;
    for (const [k, e] of cnt) if (e.n > bn || (e.n === bn && e.n > 1 && e.first < bf)) (best = k), (bn = e.n), (bf = e.first);
    if (!best || bn < 2) break;
    const [a, b] = best.split('\u0000');
    const tok = a + b;
    done.push({ a, b, token: tok, count: bn });
    seqs = seqs.map((q) => {
      const out: string[] = [];
      for (let i = 0; i < q.length; i++) {
        if (i + 1 < q.length && q[i] === a && q[i + 1] === b) {
          out.push(tok);
          i++;
        } else out.push(q[i]);
      }
      return out;
    });
  }
  const vocab = [END, ...[...new Set(seqs.flat())].sort()];
  const id = new Map(vocab.map((t, i) => [t, i]));
  const data: SequenceDataset = { kind: 'sequence', name, vocab, task: 'next', sequences: seqs.map((q) => [...q.map((t) => id.get(t)!), 0]), text: lines };
  return { data, merges: done, vocabSize: baseVocab + done.length, avgTokens: seqs.reduce((s, q) => s + nonSpace(q), 0) / seqs.length, avgChars };
}
