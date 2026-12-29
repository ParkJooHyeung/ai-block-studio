import { useEffect, useMemo, useState } from 'react';
import { getActivity } from '../activities';
import { levelOfProblem, parseNumber, problemsFor, solvedKey, type Problem } from '../problems';
import { HOME, PROBLEMS_HASH, type Level } from '../level';
import { ReadButton } from './GuidePanel';
import { setLevel } from '../level';
import { emptyRecord, getStore, type ProgressRecord } from '../storage/store';

const KIND_NAME: Record<Problem['kind'], string> = { build: '🧩 조립', choice: '✅ 객관식', number: '🔢 계산' };
const DIFF = ['', '★', '★★', '★★★'];

function useRecord() {
  const store = getStore();
  const [record, setRecord] = useState<ProgressRecord>(emptyRecord);
  useEffect(() => { store.getRecord().then(setRecord); }, [store]);
  async function markSolved(id: string, values: Record<string, number>) {
    const rec = { ...record, challenges: { ...record.challenges, [solvedKey(id)]: { passedAt: new Date().toISOString(), values } } };
    setRecord(rec); await store.saveRecord(rec);
  }
  return { record, markSolved };
}

/** #problems: 문제 은행 목록 */
export function ProblemBank({ level = 'high' }: { level?: Level }) {
  setLevel(level);
  const PROBLEMS = useMemo(() => problemsFor(level), [level]);
  const { record } = useRecord();
  const [kind, setKind] = useState<'all' | Problem['kind']>('all');
  const [diff, setDiff] = useState(0);
  const [act, setAct] = useState('all');
  const acts = useMemo(() => [...new Set(PROBLEMS.map((p) => p.activity))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })), [PROBLEMS]);
  const list = PROBLEMS.filter((p) => (kind === 'all' || p.kind === kind) && (!diff || p.difficulty === diff) && (act === 'all' || p.activity === act));
  const solved = PROBLEMS.filter((p) => record.challenges[solvedKey(p.id)]).length;
  return (
    <div className="home problems">
      <header className="home-head">
        <div>
          <a href={HOME[level]} className="back" aria-label="단계 지도로">←</a>
          <h1>📝 문제 은행</h1>
          <p>활동에서 배운 것을 문제로 다시 풀어 봐요. 조립 문제는 블록을 직접 맞춰 실행하면 자동으로 채점돼요.</p>
          <p className="muted small">{PROBLEMS.length}문제 중 {solved}개 풀었어요 · 기록은 이 기기에만 저장돼요</p>
        </div>
      </header>
      <div className="pb-filters">
        <label>종류 <select value={kind} onChange={(e) => setKind(e.target.value as typeof kind)}>
          <option value="all">전체</option>{Object.entries(KIND_NAME).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select></label>
        <label>난이도 <select value={diff} onChange={(e) => setDiff(Number(e.target.value))}>
          <option value={0}>전체</option>{[1, 2, 3].map((d) => <option key={d} value={d}>{DIFF[d]}</option>)}
        </select></label>
        <label>활동 <select value={act} onChange={(e) => setAct(e.target.value)}>
          <option value="all">전체</option>{acts.map((a) => <option key={a} value={a}>{a} {getActivity(a)?.title ?? ''}</option>)}
        </select></label>
        <span className="muted small">{list.length}문제</span>
      </div>
      <ul className="pb-list">
        {list.map((p) => (
          <li key={p.id}>
            <a href={`#${p.id}`} className={record.challenges[solvedKey(p.id)] ? 'solved' : ''}>
              <span className="aid">{p.id}</span>
              <span className="pb-kind">{KIND_NAME[p.kind]}</span>
              <b>{p.title}</b>
              <span className="muted small">{p.activity} · {DIFF[p.difficulty]}</span>
              {record.challenges[solvedKey(p.id)] && <span className="pb-ok">✔</span>}
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** #P057 같은 객관식·계산 문제 화면 */
export function QuizProblem({ problem: p }: { problem: Problem }) {
  const lv = levelOfProblem(p);
  setLevel(lv);
  const PROBLEMS = problemsFor(lv);
  const bank = PROBLEMS_HASH[lv];
  const { record, markSolved } = useRecord();
  const [chosen, setChosen] = useState<number | undefined>();
  const [input, setInput] = useState('');
  const [checked, setChecked] = useState<boolean | null>(null);
  const [wrong, setWrong] = useState(0);
  const idx = PROBLEMS.findIndex((x) => x.id === p.id);
  const next = PROBLEMS[idx + 1];
  const done = !!record.challenges[solvedKey(p.id)];

  function check(v: number) {
    const ok = p.kind === 'choice' ? v === p.answer : Math.abs(v - (p.answer ?? NaN)) <= (p.tolerance ?? 0);
    setChecked(ok);
    if (!ok) setWrong((w) => w + 1);
    if (ok && !done) markSolved(p.id, { answer: v });
  }
  return (
    <div className="home problems">
      <header className="home-head">
        <div>
          <a href={bank} className="back" aria-label="문제 은행으로">←</a>
          <h1><span className="aid">{p.id}</span> {p.title}</h1>
          <p className="muted small">{KIND_NAME[p.kind]} · {DIFF[p.difficulty]} · <a href={`#${p.activity}`}>{p.activity} {getActivity(p.activity)?.title ?? ''}</a>{done && ' · ✔ 푼 문제'}</p>
        </div>
      </header>
      <section className="pb-card">
        {p.picture && <div className="step-picture" aria-hidden>{p.picture}</div>}
        <p className="pb-text">{p.text}{lv === 'elementary' && <ReadButton text={p.read ?? p.text} />}</p>
        {p.kind === 'choice' && (
          <div className="choices">
            {p.choices?.map((c, k) => (
              <button key={k} className={`choice ${chosen === k ? (k === p.answer ? 'right' : 'wrong') : ''}`} onClick={() => { setChosen(k); check(k); }}>{k + 1}. {c}</button>
            ))}
          </div>
        )}
        {p.kind === 'number' && (
          <form className="pb-num" onSubmit={(e) => { e.preventDefault(); const v = parseNumber(input); if (!Number.isNaN(v)) check(v); else setChecked(false); }}>
            <input inputMode="decimal" value={input} onChange={(e) => { setInput(e.target.value); setChecked(null); }} placeholder="답 입력" aria-label="답" />
            {p.unitLabel && <span>{p.unitLabel}</span>}
            <button className="btn primary" type="submit">확인</button>
          </form>
        )}
        {checked !== null && (
          <p className={checked ? 'right-text' : 'wrong-text'}>
            {checked ? '정답이에요! ' : p.kind === 'number' && Number.isNaN(parseNumber(input)) ? '숫자로 입력해 주세요.' : '다시 생각해 보세요. '}
            {(checked || wrong >= 2) && p.explain}
            {!checked && wrong === 1 && p.explain && <span className="muted"> 한 번 더 틀리면 해설이 나와요.</span>}
          </p>
        )}
        {checked === false && p.hint && <details><summary>힌트</summary><p>{p.hint}</p></details>}
        <div className="pb-nav">
          <a className="btn" href={bank}>목록</a>
          {next && <a className="btn primary" href={`#${next.id}`}>다음 문제 {next.id} →</a>}
        </div>
      </section>
    </div>
  );
}
