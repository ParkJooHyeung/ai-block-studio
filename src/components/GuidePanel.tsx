import { useState } from 'react';
import type { ActivityDef } from '../activities/schema';
import type { ProgressRecord, SavedProject } from '../storage/store';
import { goalText, type GradeResult } from '../challenges/grade';
import type { BlockNode } from '../activities/schema';
import { BLOCK_MAP } from '../blocks/catalog';
import { autoSpeak, canSpeak, setAutoSpeak, speak } from './speak';
import { useEffect } from 'react';

/** 조립 힌트: 완성 구조를 들여쓰기한 블록 이름 목록으로 */
function guideLines(nodes: BlockNode[], depth = 0, out: { d: number; t: string }[] = []) {
  nodes.forEach((n) => {
    if (n.type !== 'flow_start') {
      const msg = BLOCK_MAP[n.type]?.message ?? n.type;
      const vals = Object.values(n.fields ?? {}).map(String);
      let k = 0;
      out.push({ d: depth, t: msg.replace(/%\d/g, () => vals[k++] ?? '…').replace(/\s+/g, ' ').trim() });
    }
    Object.values(n.inputs ?? {}).forEach((c) => guideLines(c, n.type === 'flow_start' ? depth : depth + 1, out));
  });
  return out;
}

const KIND: Record<string, string> = { intro: '생각 열기', task: '해 보기', observe: '관찰하기', quiz: '정리 퀴즈' };

interface Props {
  activity: ActivityDef;
  progress: SavedProject['progress'];
  canNext: boolean;
  onStep(i: number): void;
  onQuiz(step: number, choice: number): void;
  onAssembleHint?(): string;
  grades: Record<string, GradeResult>;
  record: ProgressRecord | null;
  onComplete(): void;
  /** 초등: 읽어 주기 버튼, 큰 그림 */
  elem?: boolean;
  /** 교사 진행 모드: 교사가 넘길 때까지 다음 단계 잠금 */
  pace?: boolean;
  /** 이 단계에서 실행을 한 번이라도 했는지 (lock: 'run') */
  ranThisStep?: boolean;
}

/** 🔊 읽어 주기 버튼 */
export function ReadButton({ text, label = '읽어 주기' }: { text: string; label?: string }) {
  if (!canSpeak()) return null;
  return <button className="read-btn" onClick={(e) => { e.stopPropagation(); speak(text); }} aria-label={label} title={label}>🔊</button>;
}

/** 활동 플레이어(F2)의 안내 단계 */
export function GuidePanel({ activity, progress, canNext: canNext0, onStep, onQuiz, onAssembleHint, grades, record, onComplete, elem, pace, ranThisStep }: Props) {
  const [open, setOpen] = useState(true);
  const [auto, setAuto] = useState(autoSpeak());
  const cur = activity.steps[Math.min(progress.step, activity.steps.length - 1)];
  const runLocked = !!pace && cur?.lock === 'run' && !ranThisStep;
  const canNext = canNext0 && !runLocked;
  // 초등: 자동 읽기를 켰으면 단계가 바뀔 때마다 읽는다
  useEffect(() => { if (elem && auto && cur) speak(cur.read ?? cur.text); }, [progress.step, elem, auto]); // eslint-disable-line react-hooks/exhaustive-deps
  const [showExp, setShowExp] = useState(false);
  const [hintMsg, setHintMsg] = useState('');
  const i = Math.min(progress.step, activity.steps.length - 1);
  const s = activity.steps[i];
  if (!open) return <button className="guide-tab" onClick={() => setOpen(true)} aria-label="안내 열기">안내 ›</button>;
  const chosen = progress.quiz[i];
  const last = i === activity.steps.length - 1;
  // 이미 지나온 단계와 바로 다음 단계(조건을 채웠을 때)까지만 누를 수 있다
  const reachable = (k: number) => k <= i || progress.completed.includes(k) || progress.completed.includes(k - 1) && k - 1 !== i || (k === i + 1 && canNext);
  const done = !!record?.activities[activity.id];
  const quizOk = s?.kind !== 'quiz' || chosen === s.answer;
  return (
    <nav className="guide" aria-label="활동 안내">
      <div className="guide-head">
        <b>{activity.minutes}분 활동</b>
        {elem && canSpeak() && <label className="small auto-read"><input type="checkbox" checked={auto} onChange={(e) => { setAuto(e.target.checked); setAutoSpeak(e.target.checked); }} /> 자동으로 읽기</label>}
        <button className="link" onClick={() => setOpen(false)} aria-label="안내 접기">‹ 접기</button>
      </div>
      <ol className="steps-dots">
        {activity.steps.map((st, k) => (
          <li key={k}>
            <button className={`${k === i ? 'cur' : ''} ${progress.completed.includes(k) ? 'done' : ''}`} disabled={!reachable(k)} onClick={() => onStep(k)} aria-label={`${k + 1}단계 ${KIND[st.kind]}`}>{k + 1}</button>
          </li>
        ))}
      </ol>
      {s && (
        <section className={`step k-${s.kind}`}>
          <div className="kind">{KIND[s.kind] ?? s.kind}{s.minutes ? ` · ${s.minutes}분` : ''}</div>
          {elem && s.picture && <div className="step-picture" aria-hidden>{s.picture}</div>}
          <p>{s.text}{elem && <ReadButton text={s.read ?? s.text} />}</p>
          {s.hint && <details><summary>힌트</summary><p>{s.hint}</p></details>}
          {s.assemble && onAssembleHint && (
            <div className="assemble-next"><button className="btn small" onClick={() => setHintMsg(onAssembleHint!())}>💡 다음 블록 하나만 알려 줘</button>{hintMsg && <p className="small">{hintMsg}</p>}</div>
          )}
          {s.assemble && activity.assembleGuide && (
            <details className="assemble-guide"><summary>막히면: 완성 순서 보기</summary>
              <ol>{guideLines(activity.assembleGuide).map((l, k) => <li key={k} style={{ marginLeft: l.d * 14 }}>{l.t}</li>)}</ol>
            </details>
          )}
          {s.kind === 'quiz' && s.choices && (
            <div className="choices">
              {s.choices.map((c, k) => (
                <button key={k} className={`choice ${chosen === k ? (k === s.answer ? 'right' : 'wrong') : ''}`} onClick={() => onQuiz(i, k)}>{c}</button>
              ))}
              {chosen !== undefined && (
                <p className={chosen === s.answer ? 'right-text' : 'wrong-text'}>
                  {chosen === s.answer ? '정답이에요! ' : '다시 생각해 보세요. '}{s.explain ?? ''}
                </p>
              )}
            </div>
          )}
          <div className="step-nav">
            <button className="btn ghost" disabled={i === 0} onClick={() => onStep(i - 1)}>이전</button>
            {!last && <button className={`btn ${pace ? 'pace-next' : ''}`} disabled={!canNext} onClick={() => onStep(i + 1)} title={canNext ? '' : '이 단계를 마치면 넘어갈 수 있어요'}>{pace ? '선생님: 다음 단계 ▶' : '다음'}</button>}
            {last && (done
              ? <span className="right-text small">✔ 완료한 활동</span>
              : <button className="btn run" disabled={!canNext || !quizOk} onClick={onComplete}>활동 완료</button>)}
          </div>
          {runLocked && canNext0 && <p className="muted small">🔒 ▶ 실행을 한 번 해 보면 선생님이 다음 단계를 열 수 있어요.</p>}
          {!canNext0 && <p className="muted small">이 단계의 블록을 완성하면 '다음'이 열려요.</p>}
        </section>
      )}
      {(s?.assemble || (i <= 1 && !activity.steps.some((x) => x.assemble))) && <p className="assemble-tip small">🧩 가운데 작업대에 흩어진 블록을 <b>▶ 실행하면</b> 아래로 끌어다 순서대로 이어 붙여요. 필요한 블록이 더 있으면 왼쪽 묶음에서 꺼내요. 붙지 않으면 순서가 맞지 않는다는 뜻이에요.</p>}
      {activity.history && (
        <details className="history-card" open={i === 0}>
          <summary>🕰 {activity.model ?? '모델'}{activity.year ? ` (${activity.year})` : ''} 이야기</summary>
          {activity.history.before && <p><b>그 전에는</b> {activity.history.before}</p>}
          {activity.history.idea && <p><b>새 아이디어</b> {activity.history.idea}</p>}
          {activity.history.after && <p><b>그 뒤로</b> {activity.history.after}</p>}
          {activity.history.people && <p className="muted small">{activity.history.people}</p>}
        </details>
      )}
      {activity.explanation && (
        <section className="explain">
          <button className="link" onClick={() => setShowExp(!showExp)}>{showExp ? '▾' : '▸'} 개념 정리: {activity.explanation.title}</button>
          {showExp && activity.explanation.body.map((p, k) => <p key={k}>{p}</p>)}
          {showExp && activity.explanation.formula && <pre className="formula">{activity.explanation.formula}</pre>}
        </section>
      )}
      {!!activity.challenges?.length && (
        <section className="challenges">
          <b>도전 카드</b>
          <p className="muted small">▶ 실행이 끝날 때마다 자동으로 채점해요.</p>
          {activity.challenges.map((c) => {
            const g = grades[c.id];
            const passedBefore = !!record?.challenges[`${activity.id}/${c.id}`];
            return (
              <div key={c.id} className={`card-ch ${g?.passed || passedBefore ? 'pass' : ''}`}>
                <div className="ch-head"><b>{c.title}</b>{(g?.passed || passedBefore) && <span className="badge">통과</span>}</div>
                <p className="small">{c.text}{elem && <ReadButton text={`${c.title}. ${c.text}`} />}</p>
                {c.hint && <details className="small"><summary>힌트</summary>{c.hint}</details>}
                <ul className="small goals">
                  {g ? g.results.map((r, k) => <li key={k} className={r.passed ? 'right-text' : 'wrong-text'}>{r.passed ? '✔' : '✘'} {r.message}</li>)
                    : c.goals.map((gl, k) => <li key={k} className="muted">○ {goalText(gl)}</li>)}
                </ul>
              </div>
            );
          })}
        </section>
      )}
      {activity.ethics && last && <section className="ethics"><b>함께 생각해 보기</b><p>{activity.ethics}</p></section>}
    </nav>
  );
}
