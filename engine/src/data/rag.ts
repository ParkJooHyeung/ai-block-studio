import { EngineError } from '../core/errors';

/**
 * v0.7 T28 검색 증강 생성(RAG)의 "검색" 부분: 문단을 글자 2-그램 TF-IDF 벡터로 바꾸고 코사인으로 찾는다.
 * 띄어쓰기를 지우고 두 글자씩 자른다. idf = ln((N+1)/(df+1)), L2 정규화. 점수가 같으면 id 순.
 * 콘텐츠 기준 스크립트(tools/rag_baseline.py)와 같은 정의.
 */
export interface RagDoc {
  id: string;
  text: string;
  title?: string;
}

export interface RagIndex {
  kind: 'rag_index';
  embedding: 'tfidf_char2';
  docs: RagDoc[];
  idf: Record<string, number>;
  vectors: Record<string, number>[];
  /** 서로 다른 2-그램 수 (벡터 차원) */
  dims: number;
}

export interface RagHit {
  id: string;
  title?: string;
  text: string;
  score: number;
}

function grams(s: string) {
  const c = Array.from(s).filter((ch) => !/\s/.test(ch));
  const out: string[] = [];
  for (let i = 0; i + 1 < c.length; i++) out.push(c[i] + c[i + 1]);
  return out;
}

function vectorize(s: string, idf: Record<string, number>, N: number) {
  const cnt = new Map<string, number>();
  for (const g of grams(s)) cnt.set(g, (cnt.get(g) ?? 0) + 1);
  const v: Record<string, number> = {};
  let z = 0;
  for (const [g, n] of cnt) {
    const x = n * (idf[g] ?? Math.log((N + 1) / 1));
    v[g] = x;
    z += x * x;
  }
  z = Math.sqrt(z) || 1;
  for (const g of Object.keys(v)) v[g] /= z;
  return v;
}

/** 문단 목록 → 검색 색인 */
export function ragIndex(docs: RagDoc[], { embedding = 'tfidf_char2' }: { embedding?: 'tfidf_char2' } = {}): RagIndex {
  if (embedding !== 'tfidf_char2') throw new EngineError('BAD_CONFIG', `'${embedding}' 임베딩은 아직 없어요. (tfidf_char2)`);
  if (!docs.length) throw new EngineError('NO_DATA', '색인할 문단이 하나도 없어요.');
  const N = docs.length;
  const df = new Map<string, number>();
  for (const d of docs) for (const g of new Set(grams(d.text))) df.set(g, (df.get(g) ?? 0) + 1);
  const idf: Record<string, number> = {};
  for (const [g, n] of df) idf[g] = Math.log((N + 1) / (n + 1));
  return { kind: 'rag_index', embedding, docs: docs.slice(), idf, vectors: docs.map((d) => vectorize(d.text, idf, N)), dims: df.size };
}

/** 용어집(glossary.json) → 문단 (한국어 이름 + 영어 + 정의) */
export function glossaryDocs(g: { terms: { id: string; ko: string; en: string; definition: string }[] }): RagDoc[] {
  return g.terms.map((t) => ({ id: t.id, title: t.ko, text: `${t.ko} ${t.en} ${t.definition}` }));
}

/** 질문과 가장 비슷한 문단 k 개 */
export function ragSearch(index: RagIndex, question: string, k = 3): RagHit[] {
  const q = vectorize(question, index.idf, index.docs.length);
  return index.vectors
    .map((v, i) => {
      let s = 0;
      for (const [g, x] of Object.entries(q)) if (v[g]) s += x * v[g];
      return { i, s };
    })
    .sort((a, b) => b.s - a.s || (index.docs[a.i].id < index.docs[b.i].id ? -1 : index.docs[a.i].id > index.docs[b.i].id ? 1 : 0))
    .slice(0, Math.max(1, Math.round(k)))
    .map(({ i, s }) => ({ id: index.docs[i].id, title: index.docs[i].title, text: index.docs[i].text, score: s }));
}

/** 정답 문단이 상위 k 안에 든 비율 (hitAtK), 놓친 질문 */
export function ragEval(index: RagIndex, questions: { q: string; answer: string }[], ks: number[] = [1, 3, 5]) {
  const maxK = Math.max(...ks);
  const ranks = questions.map((x) => ({ ...x, top: ragSearch(index, x.q, maxK).map((h) => h.id) }));
  const hitAtK: Record<string, number> = {};
  for (const k of ks) hitAtK[k] = ranks.filter((r) => r.top.slice(0, k).includes(r.answer)).length / Math.max(1, ranks.length);
  return { hitAtK, missed: ranks.filter((r) => !r.top.slice(0, 3).includes(r.answer)).map((r) => ({ q: r.q, answer: r.answer, top: r.top.slice(0, 3) })), ranks };
}

/** "생성" 부분 흉내: 찾은 문단을 근거로 붙인 답 틀 (언어 모델 없이 근거를 보여 준다) */
export function ragAnswer(index: RagIndex, question: string, k = 3) {
  const hits = ragSearch(index, question, k);
  return { question, context: hits, prompt: `다음 자료를 보고 질문에 답하세요.\n${hits.map((h, i) => `[${i + 1}] ${h.text}`).join('\n')}\n질문: ${question}` };
}
