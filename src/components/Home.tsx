import { useEffect, useState } from 'react';
import { ALL_TITLES, getActivity, isUnlocked, TIER_NAMES, trackUnlocked, UNIT_NAMES, UNIT_ORDER, type Tier } from '../activities';
import { problemsFor, solvedKey } from '../problems';
const PROBLEMS = problemsFor('high');
import { setLevel } from '../level';
import { emptyRecord, getStore, type ProgressRecord } from '../storage/store';

const TIERS: Tier[] = ['basic', 'advanced', 'challenge'];
const TIER_HELP: Record<Tier, string> = {
  basic: '시작 블록을 채워 실행하고 관찰해요',
  advanced: '블록 안을 열어 보고, 값을 바꿔 비교해요',
  challenge: '목표만 받고 흐름을 스스로 설계해요',
};

/** 단계 지도 (F10): 단원 × 기초·심화·도전 */
export function Home() {
  const store = getStore();
  const [saved, setSaved] = useState<Record<string, string>>({});
  const [record, setRecord] = useState<ProgressRecord>(emptyRecord);
  const [teacher, setTeacher] = useState(false);
  useEffect(() => {
    setLevel('high');
    store.listSaved().then((l) => setSaved(Object.fromEntries(l.map((x) => [x.activityId, x.updatedAt]))));
    store.getRecord().then(setRecord);
    store.getSettings().then((s) => setTeacher(s.teacherMode));
  }, [store]);

  const completed = new Set(Object.keys(record.activities));
  const passed = (id: string) => Object.keys(record.challenges).filter((k) => k.startsWith(`${id}/`)).length;
  const toggleTeacher = async () => { const v = !teacher; setTeacher(v); await store.saveSettings({ teacherMode: v }); };

  return (
    <div className="home">
      <header className="home-head">
        <div>
          <h1><span className="logo">◆▦↻</span> ML 블록 실험실</h1>
          <p>블록을 쌓으면 그 순서가 곧 머신러닝의 작업 순서가 돼요. 모든 학습은 이 기기의 브라우저 안에서만 돌아가요.</p>
        </div>
        <a className="btn ghost" href="#level">학교급 바꾸기</a>
        <label className="teacher">
          <input type="checkbox" checked={teacher} onChange={toggleTeacher} /> 교사 모드 (모든 단계 열기)
        </label>
      </header>
      <p className="muted small">완료 {completed.size}개 활동 · 도전 카드 {Object.keys(record.challenges).length}개 통과 · 기록은 이 기기에만 저장돼요</p>
      <a className="track-banner" href="#history">
        <b>🕰 모델 역사 트랙</b>
        <span className="small">LeNet · ResNet · YOLO · RNN · LSTM … 신경망이 발전해 온 순서대로, 앞 모델이 막힌 문제를 새 아이디어 하나로 풀어 봐요.</span>
        <span className="small muted">{trackUnlocked(completed) || teacher ? '연표 열기 →' : '🔒 H5 퍼셉트론과 H6 신경망 놀이터를 마치면 열려요 (연표는 볼 수 있어요) →'}</span>
      </a>
      {teacher && (
        <a className="track-banner teacher-banner" href="#teacher">
          <b>📋 교사용 지도안</b>
          <span className="small">단원별 차시 순서·오개념, 활동별 시간 배분·발문과 예상 답·윤리 발문. 활동 화면의 [📋 지도안] 버튼으로도 열 수 있어요.</span>
        </a>
      )}
      <a className="track-banner pb-banner" href="#problems">
        <b>📝 문제 은행</b>
        <span className="small">조립·객관식·계산 문제 {PROBLEMS.length}개. 활동에서 배운 것을 다시 풀며 확인해요.</span>
        <span className="small muted">{PROBLEMS.filter((p) => record.challenges[solvedKey(p.id)]).length}개 풀었어요 · 문제 열기 →</span>
      </a>
      <div className="stage-map" role="table" aria-label="단원별 단계 지도">
        <div className="sm-row sm-head" role="row">
          <div role="columnheader" />
          {TIERS.map((t) => <div key={t} role="columnheader"><b>{TIER_NAMES[t]}</b><span className="muted small">{TIER_HELP[t]}</span></div>)}
        </div>
        {UNIT_ORDER.map((u) => (
          <div key={u} className="sm-row" role="row">
            <div className="sm-unit" role="rowheader"><span className="muted small">단원 {u}</span><b>{UNIT_NAMES[u]}</b></div>
            {TIERS.map((tier) => {
              const items = ALL_TITLES.filter((t) => t.unit === u && t.tier === tier);
              return (
                <div key={tier} className={`sm-cell t-${tier}`} role="cell">
                  {!items.length && <span className="muted small">—</span>}
                  {items.map((t) => {
                    const a = getActivity(t.id);
                    const open = !!a && isUnlocked(t.id, completed, teacher);
                    const done = completed.has(t.id);
                    const n = passed(t.id);
                    if (!a) return <div key={t.id} className="card locked" aria-disabled="true"><span className="aid">{t.id}</span><b>{t.title}</b><span className="muted small">준비 중</span></div>;
                    if (!open) return <div key={t.id} className="card locked" aria-disabled="true"><span className="aid">{t.id}</span><b>{a.title}</b><span className="muted small">🔒 {TIER_NAMES[tier === 'challenge' ? 'advanced' : 'basic']}을 모두 마치면 열려요</span></div>;
                    return (
                      <a key={t.id} className={`card ${done ? 'done' : ''}`} href={`#${t.id}`}>
                        <span className="aid">{t.id}</span>
                        <b>{a.title}</b>
                        <span className="muted small">{a.summary}</span>
                        <span className="small card-foot">
                          {done && <span className="saved">✔ 완료</span>}
                          {!done && saved[t.id] && <span className="saved">이어서 하기</span>}
                          {!!a.challenges?.length && <span className="muted">🏅 도전 {n}/{a.challenges.length}</span>}
                        </span>
                      </a>
                    );
                  })}
                </div>
              );
            })}
          </div>
        ))}
      </div>
      <footer className="home-foot muted small"><a href="#notices">오픈소스 고지</a></footer>
    </div>
  );
}
