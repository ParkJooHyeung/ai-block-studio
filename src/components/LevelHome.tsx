import { useEffect, useState } from 'react';
import { ELEM_TITLES, ELEM_UNIT_NAMES, getActivity, MIDDLE_TITLES, MIDDLE_UNIT_NAMES } from '../activities';
import { HOME, LEVEL_NAMES, PROBLEMS_HASH, setLevel, TEACHER_HASH, type Level } from '../level';
import { emptyRecord, getStore, type ProgressRecord } from '../storage/store';
import { problemsFor, solvedKey } from '../problems';

/** 첫 화면: 학교급 고르기 */
export function LevelChooser() {
  const store = getStore();
  const [last, setLast] = useState<Level | undefined>();
  useEffect(() => { setLevel('high'); store.getSettings().then((s) => setLast(s.level)); }, [store]);
  const pick = async (l: Level) => { await store.saveSettings({ level: l }); window.location.hash = HOME[l]; };
  return (
    <div className="home level-choose">
      <h1><span className="logo">◆▦↻</span> ML 블록 실험실</h1>
      <p>블록을 쌓아 머신러닝을 직접 해 보는 실험실이에요. 어느 학교 과정으로 시작할까요?</p>
      <div className="level-cards">
        <button className={`level-card lc-elem ${last === 'elementary' ? 'last' : ''}`} onClick={() => pick('elementary')}>
          <span className="lc-emoji">🐣</span><b>초등학교</b>
          <span>5~6학년 · 3단원 12개 활동 · 40분 수업</span>
          <span className="muted small">그림 블록, 읽어 주기, 그리기 판, 블록이와 함께</span>
        </button>
        <button className={`level-card lc-middle ${last === 'middle' ? 'last' : ''}`} onClick={() => pick('middle')}>
          <span className="lc-emoji">🧩</span><b>중학교</b>
          <span>4단원 16개 활동 · 45분 수업</span>
          <span className="muted small">큰 글씨, 쉬운 말, '작게·보통·크게'로 고르는 블록</span>
        </button>
        <button className={`level-card lc-high ${last === 'high' ? 'last' : ''}`} onClick={() => pick('high')}>
          <span className="lc-emoji">🧪</span><b>고등학교</b>
          <span>9단원 활동 · 모델 역사 트랙 · 문제 은행</span>
          <span className="muted small">숫자를 직접 바꾸고 코드와 수식도 함께 봐요</span>
        </button>
      </div>
      {last && <p className="muted small">지난번에는 {LEVEL_NAMES[last]} 과정을 골랐어요.</p>}
      <footer className="home-foot muted small"><a href="#notices">오픈소스 고지</a></footer>
    </div>
  );
}

/** 중학교·초등 단원 지도 */
export function MiddleHome({ level = 'middle' }: { level?: Level }) {
  const elem = level === 'elementary';
  const TITLES: { id: string; unit: number; title: string; emoji?: string }[] = elem ? ELEM_TITLES : MIDDLE_TITLES;
  const UNIT_NAMES = elem ? ELEM_UNIT_NAMES : MIDDLE_UNIT_NAMES;
  const store = getStore();
  const [record, setRecord] = useState<ProgressRecord>(emptyRecord);
  const [saved, setSaved] = useState<Record<string, string>>({});
  const [teacher, setTeacher] = useState(false);
  const probs = problemsFor(level);
  useEffect(() => {
    setLevel(level);
    store.getSettings().then((s) => setTeacher(!!s.teacherMode));
    store.getRecord().then(setRecord);
    store.listSaved().then((l) => setSaved(Object.fromEntries(l.map((x) => [x.activityId, x.updatedAt]))));
  }, [store]);
  const completed = new Set(Object.keys(record.activities));
  const ready = TITLES.filter((t) => getActivity(t.id)).length;
  return (
    <div className={`home middle-home ${elem ? 'elem-home' : ''}`}>
      <header className="home-head">
        <div>
          <h1><span className="logo">◆▦↻</span> ML 블록 실험실 <span className="level-tag">{LEVEL_NAMES[level]}</span></h1>
          <p>{elem ? '블록을 이어 붙여서 로봇 블록이를 가르쳐 봐요. 그림과 소리는 이 기기 밖으로 나가지 않아요.' : '블록을 순서대로 이어 붙이면 AI가 배우는 순서가 돼요. 모든 학습은 이 기기 안에서만 해요.'}</p>
        </div>
        <div className="head-actions">
          <a className="btn ghost" href="#level">학교급 바꾸기</a>
          <label className="teacher"><input type="checkbox" checked={teacher} onChange={async () => { const v = !teacher; setTeacher(v); await store.saveSettings({ teacherMode: v }); }} /> 교사 모드</label>
        </div>
      </header>
      <p className="muted">마친 활동 {TITLES.filter((t) => completed.has(t.id)).length}개 / {TITLES.length}개{ready < TITLES.length ? ` · 지금 열린 활동 ${ready}개 (나머지는 준비 중)` : ''}</p>
      <div className="m-banners">
        <a className="track-banner pb-banner" href={PROBLEMS_HASH[level]}><b>📝 문제 풀기</b><span className="small">블록 맞추기·고르기·숫자 문제 {probs.length}개</span><span className="small muted">{probs.filter((p) => record.challenges[solvedKey(p.id)]).length}개 풀었어요 →</span></a>
        {teacher && <a className="track-banner teacher-banner" href={TEACHER_HASH[level]}><b>📋 교사용 지도안</b><span className="small">단원별 차시 순서, 활동별 시간 배분·발문·오개념. 활동 화면의 [📋 지도안] 버튼으로도 열려요.</span></a>}
      </div>
      <div className="m-units">
        {(elem ? [1, 2, 3] : [1, 2, 3, 4]).map((u) => (
          <section key={u} className={`m-unit mu-${u}`}>
            <h2><span className="m-unum">{u}</span> {UNIT_NAMES[u]}</h2>
            <div className="m-cards">
              {TITLES.filter((t) => t.unit === u).map((t) => {
                const a = getActivity(t.id);
                const done = completed.has(t.id);
                if (!a) return <div key={t.id} className="m-card locked" aria-disabled="true"><span className="aid">{t.id}</span>{t.emoji && <span className="m-emoji" aria-hidden>{t.emoji}</span>}<b>{t.title}</b><span className="muted small">준비 중</span></div>;
                return (
                  <a key={t.id} className={`m-card ${done ? 'done' : ''}`} href={`#${t.id}`}>
                    <span className="aid">{t.id}</span>{t.emoji && <span className="m-emoji" aria-hidden>{t.emoji}</span>}<b>{a.title}</b>
                    <span className="small">{a.summary}</span>
                    <span className="small card-foot">{done ? <span className="saved">✔ 다 했어요</span> : saved[t.id] ? <span className="saved">이어서 하기</span> : <span className="muted">{a.minutes}분</span>}</span>
                  </a>
                );
              })}
            </div>
          </section>
        ))}
      </div>
      <footer className="home-foot muted small"><a href="#notices">오픈소스 고지</a></footer>
    </div>
  );
}
