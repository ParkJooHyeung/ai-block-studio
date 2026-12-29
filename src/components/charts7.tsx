import { EMPTY_SHAPE, Robot } from '../character/Robot';
/** 5단원 강화학습 결과: 환경 무대, 다시 보기, Q-값 지도, 보상 곡선, 사람과 틱택토 */
import { useEffect, useMemo, useState } from 'react';
import type { RLView } from '../runner/units5';
import { rawEngine } from '../engine';

const ARROW = ['↑', '↓', '←', '→'];
const LR = ['왼쪽', '오른쪽'];

/** 재생 손잡이: 번호, 재생 여부 */
function useReplay(n: number, fps = 6) {
  // 처음에는 마지막 장면(결과)을 보이고, 재생하면 처음부터
  const [i, setI] = useState(Math.max(0, n - 1));
  const [on, setOn] = useState(false);
  useEffect(() => {
    setI(Math.max(0, n - 1));
    setOn(false);
  }, [n]);
  useEffect(() => {
    if (!on) return;
    const id = setInterval(() => setI((k) => {
      if (k >= n - 1) {
        setOn(false);
        return k;
      }
      return k + 1;
    }), 1000 / fps);
    return () => clearInterval(id);
  }, [on, n, fps]);
  const bar = (
    <div className="replay-bar">
      <button className="btn small" onClick={() => { if (i >= n - 1) setI(0); setOn(!on); }}>{on ? '⏸ 멈춤' : '▶ 재생'}</button>
      <input type="range" min={0} max={Math.max(0, n - 1)} value={i} onChange={(e) => { setOn(false); setI(Number(e.target.value)); }} />
      <span className="small">{n ? `${i + 1} / ${n}` : ''}</span>
    </div>
  );
  return { i, bar };
}

/** 여러 선 그래프 */
function Lines({ series, ymin, ymax, xlabel, height = 150, hline }: { series: { name: string; color: string; ys: number[]; bold?: boolean }[]; ymin?: number; ymax?: number; xlabel: string; height?: number; hline?: { y: number; label: string } }) {
  const W = 360;
  const H = height;
  const all = series.flatMap((s) => s.ys).concat(hline ? [hline.y] : []);
  const lo = ymin ?? Math.min(...all);
  const hi = ymax ?? Math.max(...all);
  const n = Math.max(...series.map((s) => s.ys.length));
  const x = (i: number) => 34 + (n <= 1 ? 0 : (i / (n - 1)) * (W - 44));
  const y = (v: number) => H - 18 - ((v - lo) / (hi - lo || 1)) * (H - 28);
  const fmt = (v: number) => (Math.abs(hi - lo) < 5 ? v.toFixed(2) : v.toFixed(0));
  return (
    <figure className="line-chart">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%">
        {[lo, (lo + hi) / 2, hi].map((v) => (
          <g key={v}><line x1={34} x2={W - 10} y1={y(v)} y2={y(v)} stroke="#eee" /><text x={2} y={y(v) + 3} fontSize={9} fill="#888">{fmt(v)}</text></g>
        ))}
        {hline && <g><line x1={34} x2={W - 10} y1={y(hline.y)} y2={y(hline.y)} stroke="#999" strokeDasharray="4 3" /><text x={W - 12} y={y(hline.y) - 3} fontSize={9} fill="#777" textAnchor="end">{hline.label}</text></g>}
        {series.map((s) => (
          <polyline key={s.name} fill="none" stroke={s.color} strokeWidth={s.bold ? 2.2 : 1.2} points={s.ys.map((v, i) => `${x(i)},${y(v)}`).join(' ')} />
        ))}
        <text x={W / 2} y={H - 3} fontSize={9} fill="#888" textAnchor="middle">{xlabel}</text>
      </svg>
      <figcaption className="small">{series.map((s) => <span key={s.name} style={{ color: s.color, marginRight: 10 }}>● {s.name}</span>)}</figcaption>
    </figure>
  );
}

const movingAvg = (ys: number[], k: number) => ys.map((_, i) => { const a = ys.slice(Math.max(0, i - k + 1), i + 1); return a.reduce((p, c) => p + c, 0) / a.length; });
const COLORS = ['#2563eb', '#dc2626', '#16a34a', '#d97706', '#7c3aed', '#0891b2', '#db2777', '#65a30d', '#475569', '#ea580c'];

// ================= 밴딧 =================
function BanditView({ v }: { v: RLView }) {
  const b = v.bandit;
  const n = b?.frames.length ?? 0;
  const { i, bar } = useReplay(n, 20);
  if (!b) return <p className="small">에이전트와 '해 보기' 블록을 이어 붙이면 슬롯머신을 당겨 봐요. 어느 머신이 좋은지는 아직 몰라요.</p>;
  const f = b.frames[i];
  const counts = new Array(b.values.length).fill(0);
  const sums = new Array(b.values.length).fill(0);
  for (let k = 0; k <= i; k++) { counts[b.frames[k].action]++; sums[b.frames[k].action] += b.frames[k].reward; }
  const best = Math.max(...(v.arms ?? []));
  const step = Math.max(1, Math.floor(n / 200));
  const avg = b.frames.map((x, k) => [x, k] as const).filter(([, k]) => k % step === 0 || k === n - 1).map(([x, k]) => x.total / (k + 1));
  return (
    <div className="rl-stage">
      <h4>슬롯머신 무대 <span className="small">(탐험 {v.eps})</span></h4>
      <div className="bandit-row">
        {b.values.map((_, a) => {
          const est = counts[a] ? sums[a] / counts[a] : 0;
          return (
            <div key={a} className={`slot ${f?.action === a ? 'pull' : ''}`}>
              <div className="slot-icon">🎰</div>
              <b>{a + 1}번</b>
              <div className="slot-bar"><div style={{ height: `${est * 100}%` }} /></div>
              <span className="small">기대 {est.toFixed(2)}</span>
              <span className="small">{counts[a]}번</span>
              {i === n - 1 && <span className={`small ${v.arms?.[a] === best ? 'ok' : ''}`}>진짜 {v.arms?.[a]}</span>}
            </div>
          );
        })}
      </div>
      {bar}
      {f && <p className="small">{i + 1}번째: {f.action + 1}번 머신을 {f.explore ? '탐험으로 아무거나' : '가장 좋아 보여서'} 골라 {f.reward ? '1점 받았어요 🎉' : '0점이에요'} · 지금까지 {f.total}점</p>}
      {i < n - 1 && <p className="small">끝까지 재생하면 머신의 진짜 확률이 보여요.</p>}
      <p className="small">총 보상 <b>{b.totalReward}</b> · 가장 좋은 머신을 고른 비율 <b>{(b.bestArmRate * 100).toFixed(1)}%</b> · 놓친 보상 {b.regret.toFixed(1)}</p>
      {v.show.rewards && <><h4>보상 곡선</h4><Lines xlabel="당긴 횟수" ymin={0} ymax={1} series={[{ name: '한 번 당길 때 평균 보상', color: '#2563eb', ys: avg, bold: true }]} hline={{ y: best, label: `가장 좋은 머신 ${best}` }} /></>}
      {v.show.values && b.valueHistory.length > 0 && (
        <><h4>에이전트의 기대값 변화</h4>
          <Lines xlabel="당긴 횟수 (50번마다)" ymin={0} ymax={1} series={b.values.map((_, a) => ({ name: `${a + 1}번`, color: COLORS[a % COLORS.length], ys: b.valueHistory.map((x) => x.values[a]) }))} /></>
      )}
    </div>
  );
}

// ================= 격자 =================
function GridView({ v }: { v: RLView }) {
  const map = v.map ?? [];
  const ev = v.gridEval;
  const path = ev?.path ?? [];
  const { i, bar } = useReplay(path.length, 5);
  const Q = v.Q;
  const showQ = v.show.q && Q;
  const { lo, hi } = useMemo(() => {
    let lo = Infinity, hi = -Infinity;
    if (Q) map.forEach((row, r) => [...row].forEach((c, k) => { if (c === '#' || c === 'G') return; const m = Math.max(...Q[r][k]); lo = Math.min(lo, m); hi = Math.max(hi, m); }));
    return { lo, hi };
  }, [Q, map]);
  const at = v.show.episode && path.length ? path[i] : undefined;
  const visited = new Set(v.show.episode ? path.slice(0, i + 1).map(([r, c]) => `${r},${c}`) : []);
  const cell = map.length > 5 ? 40 : 52;
  const hist = v.gridHistory;
  const fr = ev?.frames[Math.min(i, (ev?.frames.length ?? 1) - 1)];
  return (
    <div className="rl-stage">
      <h4>미로 무대 <span className="small">(한 걸음 {v.reward?.step} · 출구 {v.reward?.goal} · 동전 {v.reward?.coin})</span></h4>
      <div className="grid-stage" style={{ gridTemplateColumns: `repeat(${map[0]?.length ?? 1}, ${cell}px)` }}>
        {map.flatMap((row, r) => [...row].map((c, k) => {
          let bg = c === '#' ? '#334155' : '#f8fafc';
          let label = '';
          if (showQ && c !== '#' && c !== 'G') {
            const q = Q![r][k];
            const m = Math.max(...q);
            const s = (m - lo) / (hi - lo || 1);
            bg = `rgba(22,163,74,${0.08 + 0.8 * s})`;
            label = q.every((x) => x === 0) ? '' : ARROW[q.indexOf(m)];
          }
          const here = at && at[0] === r && at[1] === k;
          return (
            <div key={`${r},${k}`} className={`gcell ${visited.has(`${r},${k}`) ? 'seen' : ''}`} style={{ width: cell, height: cell, background: bg }} title={showQ && c !== '#' ? `Q 위 ${Q![r][k][0].toFixed(2)} 아래 ${Q![r][k][1].toFixed(2)} 왼 ${Q![r][k][2].toFixed(2)} 오 ${Q![r][k][3].toFixed(2)}` : undefined}>
              {c === 'G' ? '🏁' : c === 'C' ? '🪙' : c === 'S' && !here ? 'S' : ''}
              {label && !here && <span className="qarrow">{label}</span>}
              {here && <span className="agent" aria-label="블록이"><Robot state={c === 'G' ? 'celebrate' : 'think'} shape={{ ...EMPTY_SHAPE, growth: 2 }} size={Math.max(18, cell * 0.8)} /></span>}
            </div>
          );
        }))}
      </div>
      {showQ && <p className="small">칸 색이 진할수록 그 칸에서 앞으로 받을 보상(가장 큰 Q-값)이 커요. 화살표는 그 칸에서 고를 방향이에요. 칸에 마우스를 올리면 네 방향 Q-값이 보여요.</p>}
      {v.show.episode && ev && (
        <>
          {bar}
          <p className="small">{fr && i > 0 ? `${i}걸음: ${ARROW[fr.action]} 이동, 보상 ${fr.reward}` : '출발'} · 이번 판 {ev.successRate ? `출구 도착 (${ev.avgSteps}걸음, 동전 ${ev.coinsPerRun}개)` : '출구에 못 갔어요'}</p>
        </>
      )}
      {hist && hist.length > 1 && (
        <><h4>판별 걸음 수</h4>
          <Lines xlabel="학습한 판" ymin={0} series={[{ name: '한 판 걸음 수', color: '#94a3b8', ys: hist.map((x) => x.steps) }, { name: '10판 평균', color: '#2563eb', ys: movingAvg(hist.map((x) => x.steps), 10), bold: true }]} /></>
      )}
    </div>
  );
}

// ================= 막대 세우기 =================
function CartPoleView({ v }: { v: RLView }) {
  const ev = v.poleEval;
  const frames = ev?.frames ?? [];
  const { i, bar } = useReplay(frames.length, 30);
  const h = v.poleHistory;
  const f = frames[i];
  const W = 360, Hh = 150;
  const cx = f ? W / 2 + (f.state[0] / 2.4) * (W / 2 - 30) : W / 2;
  const th = f ? f.state[2] : 0;
  const L = 80;
  return (
    <div className="rl-stage">
      <h4>막대 세우기 무대</h4>
      {v.show.episode && ev ? (
        <>
          <svg viewBox={`0 0 ${W} ${Hh}`} width="100%" className="pole-stage">
            <line x1={10} x2={W - 10} y1={120} y2={120} stroke="#94a3b8" strokeWidth={2} />
            <line x1={30} x2={30} y1={112} y2={128} stroke="#dc2626" /><line x1={W - 30} x2={W - 30} y1={112} y2={128} stroke="#dc2626" />
            <rect x={cx - 24} y={106} width={48} height={16} rx={3} fill="#2563eb" />
            <line x1={cx} y1={108} x2={cx + L * Math.sin(th)} y2={108 - L * Math.cos(th)} stroke={Math.abs(th) > 0.17 ? '#dc2626' : '#d97706'} strokeWidth={6} strokeLinecap="round" />
            {f && <text x={cx + (f.action ? 34 : -34)} y={118} fontSize={14} textAnchor="middle">{f.action ? '➡' : '⬅'}</text>}
          </svg>
          {bar}
          {f && <p className="small">{i + 1}걸음 · 기울기 {(th * 57.3).toFixed(1)}° · {LR[f.action]}으로 밀기 (오른쪽 확률 {((f.probs?.[1] ?? 0) * 100).toFixed(0)}%)</p>}
          <p className="small">시험 10판 평균 <b>{ev.avgReturn.toFixed(0)}점</b> (200점이면 끝까지 버텼어요) · 판별: {ev.returns.join(', ')}</p>
        </>
      ) : ev ? <p className="small">시험 10판 평균 <b>{ev.avgReturn.toFixed(0)}점</b></p> : !h && <p className="small">수레를 좌우로 밀어 막대를 세워요. 정책 신경망과 학습 블록을 이어 붙여 봐요.</p>}
      {h && (v.show.returns || !v.show.episode) && (
        <><h4>판별 점수 <span className="small">(마지막 20판 평균 {v.recentReturn?.toFixed(0)}점)</span></h4>
          <Lines xlabel="학습한 판" ymin={0} ymax={200} series={[{ name: '판 점수', color: '#94a3b8', ys: h.map((x) => x.return) }, { name: '20판 평균', color: '#2563eb', ys: movingAvg(h.map((x) => x.return), 20), bold: true }]} hline={{ y: 195, label: '195점' }} /></>
      )}
    </div>
  );
}

// ================= 틱택토 =================
const MARK = ['', '✕', '◯'];
function Board({ b, scores, onClick, last }: { b: number[]; scores?: (number | null)[]; onClick?: (k: number) => void; last?: number }) {
  return (
    <div className="ttt">
      {b.map((c, k) => (
        <button key={k} className={`ttt-cell p${c} ${last === k ? 'last' : ''}`} disabled={!onClick || !!c} onClick={() => onClick?.(k)}>
          {MARK[c]}
          {!c && scores?.[k] != null && <span className="ttt-score">{(scores[k]! * 100).toFixed(0)}</span>}
        </button>
      ))}
    </div>
  );
}
const winnerOf = (b: number[]) => {
  const L = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];
  for (const [a, c, d] of L) if (b[a] && b[a] === b[c] && b[c] === b[d]) return b[a];
  return b.includes(0) ? 0 : 3;
};

function PlayTtt({ V }: { V: Record<string, number> }) {
  const [human, setHuman] = useState<1 | 2>(1);
  const [b, setB] = useState<number[]>(new Array(9).fill(0));
  const [scores, setScores] = useState<(number | null)[]>();
  const [last, setLast] = useState<number>();
  const ai = (3 - human) as 1 | 2;
  const w = winnerOf(b);
  const aiMove = async (board: number[]) => {
    const e = rawEngine() as unknown as { rlTicTacToeMove: (o: object) => Promise<{ move: number; scores: (number | null)[] }> };
    const r = await e.rlTicTacToeMove({ V, board, player: ai });
    if (r.move < 0) return;
    const nb = board.slice();
    nb[r.move] = ai;
    setScores(r.scores);
    setLast(r.move);
    setB(nb);
  };
  const reset = (hu: 1 | 2) => {
    setHuman(hu);
    const nb = new Array(9).fill(0);
    setB(nb);
    setScores(undefined);
    setLast(undefined);
    if (hu === 2) {
      const e = rawEngine() as unknown as { rlTicTacToeMove: (o: object) => Promise<{ move: number; scores: (number | null)[] }> };
      void e.rlTicTacToeMove({ V, board: nb, player: 1 }).then((r) => { const x = nb.slice(); x[r.move] = 1; setScores(r.scores); setLast(r.move); setB(x); });
    }
  };
  const click = (k: number) => {
    if (w) return;
    const nb = b.slice();
    nb[k] = human;
    setB(nb);
    setLast(k);
    setScores(undefined);
    if (!winnerOf(nb)) void aiMove(nb);
  };
  return (
    <div className="ttt-play">
      <h4>나와 한 판 두기</h4>
      <div className="row-gap">
        <button className={`btn small ${human === 1 ? 'primary' : ''}`} onClick={() => reset(1)}>내가 먼저 ✕</button>
        <button className={`btn small ${human === 2 ? 'primary' : ''}`} onClick={() => reset(2)}>AI가 먼저 (나는 ◯)</button>
      </div>
      <Board b={b} scores={scores} onClick={w ? undefined : click} last={last} />
      <p className="small">{w === human ? '내가 이겼어요! 🎉 AI가 아직 못 배운 판이 있나 봐요.' : w === ai ? 'AI가 이겼어요.' : w === 3 ? '비겼어요.' : '빈칸을 눌러 두세요.'}{scores && ' 작은 숫자 = AI가 방금 본 칸별 이길 가능성(%)'}</p>
    </div>
  );
}

function TttView({ v }: { v: RLView }) {
  const ev = v.tttEval;
  const frames = ev?.frames ?? [];
  const { i, bar } = useReplay(frames.length, 2);
  const h = v.tttHistory;
  return (
    <div className="rl-stage">
      {!h && <p className="small">상태 가치 에이전트와 '자기 자신과 두기' 블록을 붙이면 학습해요.</p>}
      {h && (
        <><h4>자기 대전 결과 <span className="small">(기억한 판 모양 {v.states?.toLocaleString()}개)</span></h4>
          <Lines xlabel="둔 판 수" ymin={0} ymax={1} series={[{ name: '선공 ✕ 승', color: '#2563eb', ys: h.map((x) => x.xWin) }, { name: '후공 ◯ 승', color: '#dc2626', ys: h.map((x) => x.oWin) }, { name: '비김', color: '#16a34a', ys: h.map((x) => x.draw), bold: true }]} />
          <p className="small">둘 다 잘 두게 되면 비기는 판이 늘어나요.</p></>
      )}
      {ev && (
        <><h4>무작위 상대와 {ev.games}판 ({ev.side === 'first' ? '선공 ✕' : '후공 ◯'})</h4>
          <div className="rate-bars">
            {([['이김', ev.winRate, '#16a34a'], ['비김', ev.drawRate, '#94a3b8'], ['짐', ev.lossRate, '#dc2626']] as const).map(([k, r, c]) => (
              <div key={k} className="rate-row"><span>{k}</span><div className="rate-track"><div style={{ width: `${r * 100}%`, background: c }} /></div><b>{(r * 100).toFixed(1)}%</b></div>
            ))}
          </div>
          {frames.length > 0 && <><p className="small">첫 판 다시 보기</p><Board b={frames[i].board} last={frames[i].move} />{bar}</>}</>
      )}
      {v.show.play && v.V && <PlayTtt V={v.V} />}
    </div>
  );
}

export function RLStageView({ v }: { v: RLView }) {
  if (v.kind === 'bandit') return <BanditView v={v} />;
  if (v.kind === 'grid') return <GridView v={v} />;
  if (v.kind === 'cartpole') return <CartPoleView v={v} />;
  return <TttView v={v} />;
}
