import { useEffect, useState } from 'react';
import { getActivity, HISTORY_TRACK, isUnlocked, TRACK_PREREQ, type TrackItem } from '../activities';
import { emptyRecord, getStore, type ProgressRecord } from '../storage/store';

/** 기획서의 "문제와 해결" 짝 */
const PAIRS = [
  { from: '완전연결 신경망', to: 'LeNet', text: '그림이 조금만 밀려도 못 알아본다 → 합성곱과 풀링' },
  { from: '평범한 깊은 망', to: 'ResNet', text: '깊이 쌓을수록 오히려 나빠진다 → 지름길 연결' },
  { from: '창 훑기', to: 'YOLO', text: '창마다 분류기를 불러 느리다 → 격자로 한 번에' },
  { from: 'RNN', to: 'LSTM', text: '먼 앞내용을 잊는다 → 기억을 지키는 게이트' },
];

const LANES: { id: TrackItem['lane']; name: string; icon: string }[] = [
  { id: 'vision', name: '비전 (그림)', icon: '🖼' },
  { id: 'language', name: '자연어 (글)', icon: '✎' },
];
const MODERN_LANES: { id: TrackItem['lane']; name: string; icon: string }[] = [
  { id: 'generation', name: '생성', icon: '🎨' },
  { id: 'llm', name: '언어 모델', icon: '💬' },
  { id: 'mvision', name: '최신 비전', icon: '👁' },
  { id: 'speech', name: '음성', icon: '🎙' },
];

function Timeline({ items, lanes, card, label }: { items: TrackItem[]; lanes: typeof LANES; card: (t: TrackItem) => React.ReactNode; label: string }) {
  const years = [...new Set(items.map((t) => t.year))].sort((a, b) => a - b);
  const style = { gridTemplateColumns: `110px repeat(${years.length}, minmax(140px, 1fr))`, minWidth: 110 + years.length * 140 };
  return (
    <div className="timeline" role="table" aria-label={label}>
      <div className="tl-row tl-head" role="row" style={style}>
        <div role="columnheader" />
        {years.map((y) => <div key={y} role="columnheader" className="tl-year">{y}</div>)}
      </div>
      {lanes.map((lane) => (
        <div key={lane.id} className="tl-row" role="row" style={style}>
          <div className="tl-lane" role="rowheader">{lane.icon} {lane.name}</div>
          {years.map((y) => (
            <div key={y} className="tl-cell" role="cell">
              {items.filter((t) => t.year === y && (t.lane === lane.id || (t.lane === 'both' && lane.id === 'vision'))).map(card)}
            </div>
          ))}
        </div>
      ))}
    </div>
  );
}

/** 모델 역사 트랙 연표 */
export function HistoryTrack() {
  const store = getStore();
  const [record, setRecord] = useState<ProgressRecord>(emptyRecord);
  const [teacher, setTeacher] = useState(false);
  useEffect(() => { store.getRecord().then(setRecord); store.getSettings().then((s) => setTeacher(s.teacherMode)); }, [store]);
  const completed = new Set(Object.keys(record.activities));
  // 활동 JSON 에 연도가 있으면 그것을 쓴다
  const items = HISTORY_TRACK.map((t) => ({ ...t, year: getActivity(t.id)?.year ?? t.year }));
  const passed = (id: string) => Object.keys(record.challenges).filter((k) => k.startsWith(`${id}/`)).length;

  const card = (t: TrackItem) => {
    const a = getActivity(t.id);
    const open = !!a && isUnlocked(t.id, completed, teacher);
    const done = completed.has(t.id);
    const body = (
      <>
        <span className="tl-model"><span className="aid">{t.id}</span> {t.model} <span className="muted small">{t.year}</span>{t.demo && <span className="demo-tag">교사 시연</span>}</span>
        <span className="small">{t.idea}</span>
        <span className="small card-foot">
          {!a && <span className="muted">{t.priority === 2 ? '다음 차례로 준비 중' : '나중에 준비'}</span>}
          {a && !open && <span className="muted">🔒 {TRACK_PREREQ.join('·')}를 마치면 열려요</span>}
          {done && <span className="saved">✔ 완료</span>}
          {a && !!a.challenges?.length && <span className="muted">🏅 {passed(t.id)}/{a.challenges.length}</span>}
        </span>
      </>
    );
    return open
      ? <a key={t.id} className={`tl-card ${done ? 'done' : ''}`} href={`#${t.id}`} aria-label={`${t.year} ${t.model}`}>{body}</a>
      : <div key={t.id} className={`tl-card ${a ? 'locked' : 'soon'}`} aria-disabled="true">{body}</div>;
  };

  return (
    <div className="home history">
      <header className="home-head">
        <div>
          <a href="#" className="back" aria-label="단계 지도로">←</a>
          <h1>🕰 모델 역사 트랙</h1>
          <p>신경망이 발전해 온 순서를 따라가요. 활동마다 <b>앞 모델이 막힌 문제 → 새 아이디어 하나 → 블록 하나를 바꿔 차이를 직접 확인</b>하는 흐름이에요.</p>
        </div>
      </header>
      <div className="pairs">
        {PAIRS.map((p) => <div key={p.to} className="pair"><b>{p.from} → {p.to}</b><span className="small muted">{p.text}</span></div>)}
      </div>
      <h2 className="tl-h">지금 할 수 있는 활동</h2>
      <div className="tl-ready">{items.filter((t) => getActivity(t.id)).map(card)}</div>
      <h2 className="tl-h">고전 연표: 신경망이 자라 온 길 <span className="muted small">(옆으로 밀어서 보기)</span></h2>
      <Timeline items={items.filter((t) => !t.era)} lanes={LANES} card={card} label="고전 모델 연표" />
      <h2 className="tl-h">현대 모델 트랙: 지금 쓰이는 AI <span className="muted small">(생성, 언어 모델, 최신 비전, 음성)</span></h2>
      <Timeline items={items.filter((t) => t.era === 'modern')} lanes={MODERN_LANES} card={card} label="현대 모델 연표" />
      <p className="muted small">트랜스포머(2017)를 마치면, 이미지를 패치 "단어"로 다루는 ViT(2020)로 다시 이어져요. 모든 학습은 이 기기의 브라우저 안에서 돌아가요.</p>
    </div>
  );
}
