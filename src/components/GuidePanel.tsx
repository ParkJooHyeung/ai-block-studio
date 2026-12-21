import { useState } from 'react';
import type { ActivityDef } from '../activities/schema';
import type { SavedProject } from '../storage/store';

const KIND: Record<string, string> = { intro: '생각 열기', task: '해 보기', observe: '관찰하기', quiz: '정리 퀴즈' };

interface Props {
  activity: ActivityDef;
  progress: SavedProject['progress'];
  canNext: boolean;
  onStep(i: number): void;
  onQuiz(step: number, choice: number): void;
}

/** 활동 플레이어(F2)의 안내 단계 */
export function GuidePanel({ activity, progress, canNext, onStep, onQuiz }: Props) {
  const [open, setOpen] = useState(true);
  const [showExp, setShowExp] = useState(false);
  const i = Math.min(progress.step, activity.steps.length - 1);
  const s = activity.steps[i];
  if (!open) return <button className="guide-tab" onClick={() => setOpen(true)} aria-label="안내 열기">안내 ›</button>;
  const chosen = progress.quiz[i];
  const last = i === activity.steps.length - 1;
  return (
    <nav className="guide" aria-label="활동 안내">
      <div className="guide-head">
        <b>{activity.minutes}분 활동</b>
        <button className="link" onClick={() => setOpen(false)} aria-label="안내 접기">‹ 접기</button>
      </div>
      <ol className="steps-dots">
        {activity.steps.map((st, k) => (
          <li key={k}>
            <button className={`${k === i ? 'cur' : ''} ${progress.completed.includes(k) ? 'done' : ''}`} onClick={() => onStep(k)} aria-label={`${k + 1}단계 ${KIND[st.kind]}`}>{k + 1}</button>
          </li>
        ))}
      </ol>
      {s && (
        <section className={`step k-${s.kind}`}>
          <div className="kind">{KIND[s.kind] ?? s.kind}{s.minutes ? ` · ${s.minutes}분` : ''}</div>
          <p>{s.text}</p>
          {s.hint && <details><summary>힌트</summary><p>{s.hint}</p></details>}
          {s.kind === 'quiz' && s.choices && (
            <div className="choices">
              {s.choices.map((c, k) => (
                <button key={k} className={`choice ${chosen === k ? (k === s.answer ? 'right' : 'wrong') : ''}`} onClick={() => onQuiz(i, k)}>{c}</button>
              ))}
              {chosen !== undefined && (
                <p className={chosen === s.answer ? 'right-text' : 'wrong-text'}>
                  {chosen === s.answer ? '정답이에요! ' : '다시 생각해 보세요. '}{chosen === s.answer ? s.explain ?? '' : ''}
                </p>
              )}
            </div>
          )}
          <div className="step-nav">
            <button className="btn ghost" disabled={i === 0} onClick={() => onStep(i - 1)}>이전</button>
            {!last && <button className="btn" disabled={!canNext} onClick={() => onStep(i + 1)} title={canNext ? '' : '이 단계를 마치면 넘어갈 수 있어요'}>다음</button>}
          </div>
          {!canNext && <p className="muted small">이 단계의 블록을 완성하면 '다음'이 열려요.</p>}
        </section>
      )}
      {activity.explanation && (
        <section className="explain">
          <button className="link" onClick={() => setShowExp(!showExp)}>{showExp ? '▾' : '▸'} 개념 정리: {activity.explanation.title}</button>
          {showExp && activity.explanation.body.map((p, k) => <p key={k}>{p}</p>)}
          {showExp && activity.explanation.formula && <pre className="formula">{activity.explanation.formula}</pre>}
        </section>
      )}
      {activity.ethics && last && <section className="ethics"><b>함께 생각해 보기</b><p>{activity.ethics}</p></section>}
    </nav>
  );
}
