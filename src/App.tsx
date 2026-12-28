import { useEffect, useState } from 'react';
import { getActivity } from './activities';
import { ActivityPage } from './components/ActivityPage';
import { Home } from './components/Home';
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
  const m = hash.match(/^#(?:\/a\/)?([HT]\d+)(\?solution|-solution)?$/i);
  if (m) {
    const a = getActivity(m[1].toUpperCase());
    if (a) return <ActivityPage key={hash} activity={a} useSolution={!!m[2]} />;
  }
  if (/^#history$/i.test(hash)) return <HistoryTrack />;
  if (/^#problems$/i.test(hash)) return <ProblemBank />;
  if (/^#notices$/i.test(hash)) return <Notices />;
  if (/^#teacher$/i.test(hash)) return <TeacherHome />;
  const pm = hash.match(/^#(P\d+)(-solution)?$/i);
  if (pm) {
    const p = getProblem(pm[1].toUpperCase());
    if (p?.kind === 'build') return <ActivityPage key={hash} activity={problemToActivity(p)} useSolution={!!pm[2]} />;
    if (p) return <QuizProblem key={hash} problem={p} />;
  }
  return <Home />;
}
