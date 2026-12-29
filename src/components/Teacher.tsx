import { useEffect, useState } from 'react';
import { getActivity, MIDDLE_UNIT_NAMES, UNIT_NAMES } from '../activities';
import { setLevel } from '../level';

/** 교사용 지도안 (content/high/teacher/teacher-guide.json) */
type Plan = { kind: string; minutes: number; what: string };
type Q = { question: string; expected: string; open: boolean };
type GuideActivity = {
  id: string; title: string; unit: number; minutes: number; periods: number; goals: string[]; standards: string[];
  plan: Plan[]; planMinutes: number; trimTip?: string; questions: Q[];
  blockMistakes: { pattern: string; say: string }[];
  quizCheck: { question: string; answer: string; explain: string }[];
  ethics?: string; ethicsNote?: string; challenges: { title: string; text: string }[];
};
type Guide = {
  version: string; standards: Record<string, string>;
  units: Record<string, { name: string; order: string[]; misconceptions: { idea: string; fix: string }[] }>;
  historyOrder: string[]; gaps: string[]; activities: Record<string, GuideActivity>;
};

const baseFor = (middle: boolean) => `${import.meta.env.BASE_URL}content/${middle ? 'middle' : 'high'}/teacher/`;
const cache: Record<string, Promise<Guide> | undefined> = {};
function loadGuide(middle: boolean): Promise<Guide> {
  const k = middle ? 'middle' : 'high';
  const p = cache[k] ??= fetch(`${baseFor(middle)}teacher-guide.json`).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); });
  p.catch(() => { cache[k] = undefined; });
  return p;
}
function useGuide(middle: boolean) {
  const [g, setG] = useState<Guide | null>(null);
  const [err, setErr] = useState('');
  useEffect(() => { loadGuide(middle).then(setG).catch(() => setErr('지도안을 불러오지 못했어요. 인터넷 연결을 확인해 주세요.')); }, [middle]);
  return { g, err };
}

type Tab = 'plan' | 'ask' | 'care';

/** 활동 화면 옆에 여는 지도안 패널 */
export function TeacherPanel({ id, onClose }: { id: string; onClose: () => void }) {
  const middle = id.startsWith('M');
  const { g, err } = useGuide(middle);
  const [tab, setTab] = useState<Tab>('plan');
  const raw = g?.activities[id];
  const a = raw ? { ...({ goals: [], standards: [], plan: [], questions: [], blockMistakes: [], quizCheck: [], challenges: [], periods: 1, planMinutes: raw.minutes } as Partial<GuideActivity>), ...(raw as Partial<GuideActivity>) } as GuideActivity : undefined;
  const unit = a && g ? g.units[String(a.unit)] : undefined;
  return (
    <aside className="teacher-panel" aria-label="교사용 지도안">
      <div className="tp-head">
        <b>📋 지도안 · {id}</b>
        <a className="small" href={middle ? '#middle-teacher' : '#teacher'}>단원 지도안 →</a>
        <button className="btn ghost" onClick={onClose} aria-label="지도안 닫기">✕</button>
      </div>
      {err && <p className="muted">{err}</p>}
      {!g && !err && <p className="muted">불러오는 중…</p>}
      {g && !a && <p className="muted">이 활동의 지도안은 아직 없어요.</p>}
      {a && (
        <>
          <div className="tp-tabs" role="tablist">
            {([['plan', '시간 배분'], ['ask', '발문과 예상 답'], ['care', '오개념·윤리']] as [Tab, string][]).map(([k, n]) => (
              <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{n}</button>
            ))}
          </div>
          <div className="tp-body">
            {tab === 'plan' && (
              <>
                <p className="small muted">{a.minutes}분 · {a.periods}차시 · 단계 합 {a.planMinutes}분</p>
                <h4>학습 목표</h4>
                <ul>{a.goals.map((x) => <li key={x}>{x}</li>)}</ul>
                <p className="small">{a.standards.map((c) => <span key={c} className="tp-std" title={g!.standards[c] ?? ''}>{c}</span>)}</p>
                <h4>흐름</h4>
                <ol className="tp-plan">{a.plan.map((p, i) => <li key={i}><span className="tp-kind">{p.kind}</span><span className="tp-min">{p.minutes}분</span> {p.what}</li>)}</ol>
                {a.trimTip && <p className="small tp-tip">⏱ {a.trimTip}</p>}
                {a.challenges.length > 0 && <><h4>도전 카드</h4><ul>{a.challenges.map((c) => <li key={c.title}><b>{c.title}</b> {c.text}</li>)}</ul></>}
              </>
            )}
            {tab === 'ask' && (
              <>
                {a.questions.map((q, i) => (
                  <div key={i} className="tp-q"><p><b>Q.</b> {q.question}</p>
                    {q.expected ? <p className="tp-a"><b>예상 답</b> {q.expected}</p> : <p className="small muted">{q.open ? '정답이 정해지지 않은 열린 발문이에요.' : '도입 이야기예요.'}</p>}
                  </div>
                ))}
                {a.quizCheck.length > 0 && <><h4>퀴즈 정답</h4><ol>{a.quizCheck.map((q, i) => <li key={i}>{q.question} <b>→ {q.answer}</b><br /><span className="small muted">{q.explain}</span></li>)}</ol></>}
              </>
            )}
            {tab === 'care' && (
              <>
                {a.blockMistakes.length > 0 && <><h4>자주 하는 조립 실수</h4><ul>{a.blockMistakes.map((m) => <li key={m.pattern}><b>{m.pattern}</b> — “{m.say}”</li>)}</ul></>}
                {unit && unit.misconceptions.length > 0 && <><h4>단원 오개념</h4><ul>{unit.misconceptions.map((m) => <li key={m.idea}><b>“{m.idea}”</b> {m.fix}</li>)}</ul></>}
                {a.ethics && <><h4>윤리 발문</h4><p>{a.ethics}</p>{a.ethicsNote && <p className="small muted">{a.ethicsNote}</p>}</>}
              </>
            )}
          </div>
        </>
      )}
    </aside>
  );
}

/** #teacher : 단원별 차시 순서, 오개념, 인쇄용 지도안 */
export function TeacherHome({ middle = false }: { middle?: boolean }) {
  setLevel(middle ? 'middle' : 'high');
  const BASE = baseFor(middle);
  const { g, err } = useGuide(middle);
  return (
    <div className="home notices teacher-home">
      <a href={middle ? '#middle' : '#high'} className="back">← 처음으로</a>
      <h1>교사용 지도안{middle ? ' (중학교)' : ''}</h1>
      <p className="muted">단원마다 차시 순서와 오개념을 정리했어요. 활동 화면에서는 교사 모드일 때 [📋 지도안] 버튼으로 시간 배분, 발문과 예상 답, 오개념과 윤리 발문을 볼 수 있어요.</p>
      <p><a className="btn" href={`${BASE}README.md`} download>전체 안내 내려받기</a> {!middle && <a className="btn ghost" href={`${BASE}history.md`} download>모델 역사 트랙 지도안</a>}</p>
      {err && <p className="muted">{err}</p>}
      {g && Object.entries(g.units).map(([n, u]) => (
        <section key={n} className="th-unit">
          <h2>단원 {n}. {u.name || (middle ? MIDDLE_UNIT_NAMES : UNIT_NAMES)[Number(n)]} <a className="small" href={`${BASE}unit-${n}.md`} download>지도안 내려받기(.md)</a></h2>
          <ol className="th-order">{u.order.map((id) => { const a = g.activities[id]; return <li key={id}><a href={`#${id}`}><span className="aid">{id}</span> {a?.title ?? getActivity(id)?.title}</a> <span className="muted small">{a ? `${a.minutes}분` : ''}</span></li>; })}</ol>
          {u.misconceptions.length > 0 && <details><summary>오개념 {u.misconceptions.length}개</summary><ul>{u.misconceptions.map((m) => <li key={m.idea}><b>“{m.idea}”</b> {m.fix}</li>)}</ul></details>}
        </section>
      ))}
      {g && g.gaps.length > 0 && (
        <section className="th-unit"><h2>이 도구가 다루지 않는 성취기준</h2>
          <ul>{g.gaps.map((c) => <li key={c}><b>{c}</b> {g.standards[c]}</li>)}</ul></section>
      )}
    </div>
  );
}
