import { useEffect, useState } from 'react';
import { ACTIVITIES, ALL_TITLES, MVP_IDS, UNIT_NAMES } from '../activities';
import { getStore } from '../storage/store';

export function Home() {
  const [saved, setSaved] = useState<Record<string, string>>({});
  useEffect(() => { getStore().listSaved().then((l) => setSaved(Object.fromEntries(l.map((x) => [x.activityId, x.updatedAt])))); }, []);
  return (
    <div className="home">
      <header className="home-head">
        <h1><span className="logo">◆▦↻</span> ML 블록 실험실</h1>
        <p>블록을 쌓으면 그 순서가 곧 머신러닝의 작업 순서가 돼요. 모든 학습은 이 기기의 브라우저 안에서만 돌아가요.</p>
      </header>
      {[1, 2, 3, 4].map((u) => (
        <section key={u} className="unit">
          <h2>단원 {u}. {UNIT_NAMES[u]}</h2>
          <div className="cards">
            {ALL_TITLES.filter((t) => t.unit === u).map((t) => {
              const a = ACTIVITIES.find((x) => x.id === t.id);
              const ready = !!a && MVP_IDS.includes(t.id);
              return ready ? (
                <a key={t.id} className="card" href={`#${t.id}`}>
                  <span className="aid">{t.id}</span>
                  <b>{a!.title}</b>
                  <span className="muted small">{a!.summary}</span>
                  {saved[t.id] && <span className="saved small">이어서 하기 · {new Date(saved[t.id]).toLocaleDateString('ko-KR')}</span>}
                </a>
              ) : (
                <div key={t.id} className="card locked" aria-disabled="true">
                  <span className="aid">{t.id}</span><b>{t.title}</b><span className="muted small">준비 중</span>
                </div>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}
