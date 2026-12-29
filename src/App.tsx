import { useEffect, useState } from 'react';
import { getActivity } from './activities';
import { ActivityPage } from './components/ActivityPage';
import { Home } from './components/Home';
import { LevelChooser, MiddleHome } from './components/LevelHome';
import { CharacterGallery } from './character/Gallery';
import { getStore } from './storage/store';
import { HistoryTrack } from './components/HistoryTrack';
import { Notices } from './components/Notices';
import { TeacherHome } from './components/Teacher';
import { ProblemBank, QuizProblem } from './components/ProblemBank';
import { getProblem, problemToActivity } from './problems';

function useHash() {
  const [h, setH] = useState(window.location.hash);
  useEffect(() => { const f = () => setH(window.location.hash); window.addEventListener('hashchange', f); return () => window.removeEventListener('hashchange', f); }, []);
  return h;
}

export function App() {
  const hash = useHash();
  // 주소: #H2 (활동), #H2-solution (모범 답안). 예전 형식 #/a/H2 도 받는다
  const m = hash.match(/^#(?:\/a\/)?([HTME]\d+)(\?solution|-solution)?$/i);
  if (m) {
    const a = getActivity(m[1].toUpperCase());
    if (a) return <ActivityPage key={hash} activity={a} useSolution={!!m[2]} />;
  }
  if (/^#level$/i.test(hash)) return <LevelChooser />;
  if (/^#character$/i.test(hash)) return <CharacterGallery />;
  if (/^#middle$/i.test(hash)) return <MiddleHome key="m" />;
  if (/^#elementary$/i.test(hash)) return <MiddleHome key="e" level="elementary" />;
  if (/^#high$/i.test(hash)) return <Home />;
  if (/^#history$/i.test(hash)) return <HistoryTrack />;
  if (/^#problems$/i.test(hash)) return <ProblemBank />;
  if (/^#middle-problems$/i.test(hash)) return <ProblemBank key="m" level="middle" />;
  if (/^#elementary-problems$/i.test(hash)) return <ProblemBank key="e" level="elementary" />;
  if (/^#notices$/i.test(hash)) return <Notices />;
  if (/^#teacher$/i.test(hash)) return <TeacherHome />;
  if (/^#middle-teacher$/i.test(hash)) return <TeacherHome key="m" level="middle" />;
  if (/^#elementary-teacher$/i.test(hash)) return <TeacherHome key="e" level="elementary" />;
  const pm = hash.match(/^#([ME]?P\d+)(-solution)?$/i);
  if (pm) {
    const p = getProblem(pm[1].toUpperCase());
    if (p?.kind === 'build') return <ActivityPage key={hash} activity={problemToActivity(p)} useSolution={!!pm[2]} />;
    if (p) return <QuizProblem key={hash} problem={p} />;
  }
  return <Root />;
}

/** 첫 화면: 고른 학교급이 있으면 그 지도, 없으면 학교급 고르기 */
function Root() {
  const [level, setLevelState] = useState<string | null | undefined>(undefined);
  useEffect(() => { getStore().getSettings().then((s) => setLevelState(s.level ?? null)); }, []);
  if (level === undefined) return null;
  if (level === 'middle') return <MiddleHome />;
  if (level === 'elementary') return <MiddleHome level="elementary" />;
  if (level === 'high') return <Home />;
  return <LevelChooser />;
}
