/** 1순위 확장 활동의 결과 그림: 트리, 진리표, 군집, 시그모이드, 특징 범위 */
import { useState } from 'react';
import type { TreeNode } from '../engine/types';
import type { ResultState } from '../runner/runner';
import { CLASS_COLORS, Legend } from './charts';

const fmt = (v: number) => fmtRaw(Math.abs(v) < 5e-3 ? 0 : v);
const fmtRaw = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

// ---------- 결정트리 ----------
export function TreeView({ t }: { t: NonNullable<ResultState['tree']> }) {
  type Pos = { n: TreeNode; x: number; y: number; depth: number };
  const nodes: Pos[] = [];
  const edges: { a: Pos; b: Pos; yes: boolean }[] = [];
  let leaf = 0;
  const place = (n: TreeNode, depth: number): Pos => {
    let p: Pos;
    if (n.feature === undefined || !n.left || !n.right) { p = { n, x: leaf++, y: depth, depth }; }
    else {
      const l = place(n.left, depth + 1), r = place(n.right, depth + 1);
      p = { n, x: (l.x + r.x) / 2, y: depth, depth };
      edges.push({ a: p, b: l, yes: true }, { a: p, b: r, yes: false });
    }
    nodes.push(p);
    return p;
  };
  place(t.root, 0);
  const maxD = Math.max(...nodes.map((p) => p.depth));
  const BW = 92, BH = 46, GX = 104, GY = 78;
  const W = Math.max(360, leaf * GX + 10), H = (maxD + 1) * GY + 10;
  const X = (p: Pos) => 5 + p.x * GX + (GX - BW) / 2, Y = (p: Pos) => 5 + p.y * GY;
  const cls = (n: TreeNode) => t.classNames[n.prediction] ?? String(n.prediction);
  return (
    <figure>
      <figcaption>결정트리 · 깊이 {maxD}, 잎 {leaf}개</figcaption>
      <div className="scroll-x">
        <svg width={W} height={H} role="img" aria-label="결정트리 그림">
          {edges.map((e, i) => (
            <g key={i}>
              <line x1={X(e.a) + BW / 2} y1={Y(e.a) + BH} x2={X(e.b) + BW / 2} y2={Y(e.b)} stroke="#9aa3b2" />
              <text x={(X(e.a) + X(e.b)) / 2 + BW / 2 + (e.yes ? -10 : 10)} y={(Y(e.a) + BH + Y(e.b)) / 2} fontSize={10} textAnchor="middle" fill="#687387">{e.yes ? '예' : '아니오'}</text>
            </g>
          ))}
          {nodes.map((p, i) => {
            const leafNode = p.n.feature === undefined;
            const col = CLASS_COLORS[p.n.prediction % CLASS_COLORS.length];
            return (
              <g key={i} transform={`translate(${X(p)},${Y(p)})`}>
                <rect width={BW} height={BH} rx={8} fill={leafNode ? col : '#fff'} fillOpacity={leafNode ? 0.18 : 1} stroke={col} strokeWidth={leafNode ? 2 : 1} />
                <text x={BW / 2} y={15} fontSize={10.5} textAnchor="middle" fontWeight={700} fill="#1f2836">
                  {leafNode ? `→ ${cls(p.n)}` : `${t.features[p.n.feature!] ?? `x${p.n.feature}`} ≤ ${fmt(p.n.threshold!)}?`}
                </text>
                <text x={BW / 2} y={29} fontSize={9.5} textAnchor="middle" fill="#4a5363">{p.n.samples}개 · 지니 {p.n.gini.toFixed(2)}</text>
                <text x={BW / 2} y={41} fontSize={9} textAnchor="middle" fill="#687387">[{p.n.counts.join(', ')}]</text>
              </g>
            );
          })}
        </svg>
      </div>
      <Legend names={t.classNames} extra="[ ]는 종류별 개수, 지니가 0이면 한 종류만 남은 것" />
    </figure>
  );
}

// ---------- 진리표 ----------
export function TruthView({ t }: { t: NonNullable<ResultState['truth']> }) {
  const ok = t.rows.filter((r) => r.out === r.y).length;
  return (
    <figure>
      <figcaption>진리표 · {ok}/{t.rows.length} 맞음</figcaption>
      <p className="small formula">z = {t.weights.map((w, i) => `${fmt(w)} × ${t.features[i] ?? `x${i + 1}`}`).join(' + ')} + ({fmt(t.bias)}) → z &gt; 0 이면 1</p>
      <table className="confusion truth">
        <thead><tr>{t.features.map((f) => <th key={f}>{f}</th>)}<th>z</th><th>출력</th><th>정답</th><th /></tr></thead>
        <tbody>{t.rows.map((r, i) => (
          <tr key={i}>{r.x.map((v, j) => <td key={j}>{fmt(v)}</td>)}<td>{fmt(r.z)}</td><td><b>{r.out}</b></td><td>{r.y}</td><td className={r.out === r.y ? 'right-text' : 'wrong-text'}>{r.out === r.y ? '✔' : '✘'}</td></tr>
        ))}</tbody>
      </table>
    </figure>
  );
}

// ---------- 군집 ----------
export function ClusterView({ c, kInertia }: { c: NonNullable<ResultState['clusters']>; kInertia?: ResultState['kInertia'] }) {
  const [truth, setTruth] = useState(false);
  const hasLabels = c.data.task === 'classification' && !!c.data.classNames?.length;
  const W = 360, H = 300, P = 30;
  const xs = c.data.rows.map((r) => r.x[0]), ys = c.data.rows.map((r) => r.x[1]);
  const pad = (a: number, b: number) => { const m = (b - a) * 0.08 || 1; return [a - m, b + m]; };
  const [x0, x1] = pad(Math.min(...xs), Math.max(...xs)), [y0, y1] = pad(Math.min(...ys), Math.max(...ys));
  const X = (v: number) => P + ((v - x0) / (x1 - x0)) * (W - P - 8), Y = (v: number) => 8 + (1 - (v - y0) / (y1 - y0)) * (H - P - 8);
  const k = c.centroids.length;
  return (
    <figure>
      <figcaption>군집 · {c.step}단계{c.inertia !== undefined ? ` · 거리합 ${fmt(c.inertia)}` : ''}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="fit" role="img" aria-label="k-평균 군집">
        <rect x={P} y={8} width={W - P - 8} height={H - P - 8} fill="none" stroke="#9aa3b2" />
        <text x={(W + P) / 2} y={H - 6} fontSize={11} textAnchor="middle" fill="#4a5363">{c.data.features[0]}</text>
        <text x={10} y={(H - P) / 2} fontSize={11} textAnchor="middle" fill="#4a5363" transform={`rotate(-90 10 ${(H - P) / 2})`}>{c.data.features[1]}</text>
        {c.data.rows.map((r, i) => <circle key={i} cx={X(r.x[0])} cy={Y(r.x[1])} r={3.3} fill={truth ? CLASS_COLORS[r.y % CLASS_COLORS.length] : c.assignments[i] === undefined ? '#9aa3b2' : CLASS_COLORS[c.assignments[i] % CLASS_COLORS.length]} fillOpacity={0.75} />)}
        {Array.from({ length: k }, (_, j) => {
          const pts = c.path.map((p) => p[j]).filter(Boolean);
          return <polyline key={j} points={pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(' ')} fill="none" stroke="#1f2836" strokeWidth={1.4} strokeDasharray="3 2" />;
        })}
        {c.centroids.map((p, j) => (
          <g key={j} transform={`translate(${X(p[0])},${Y(p[1])})`}>
            <path d="M-8,-8 L8,8 M-8,8 L8,-8" stroke="#fff" strokeWidth={5} />
            <path d="M-8,-8 L8,8 M-8,8 L8,-8" stroke={CLASS_COLORS[j % CLASS_COLORS.length]} strokeWidth={3} />
          </g>
        ))}
      </svg>
      <div className="legend">
        {hasLabels && <label className="small"><input type="checkbox" checked={truth} onChange={(e) => setTruth(e.target.checked)} /> 정답 색 보기</label>}
        <span className="muted">✕ 중심점, 점선은 중심이 지나온 길. {truth ? `점 색 = 정답 (${c.data.classNames!.join(', ')})` : '점 색 = 무리 (정답이 아니에요)'}</span>
      </div>
      {!!kInertia?.length && (
        <div className="bars kinertia">
          <div className="small"><b>K별 관성(거리합)</b> <span className="muted">· K를 바꿔 실행할 때마다 쌓여요. 꺾이는 곳(팔꿈치)을 찾아보세요</span></div>
          {kInertia.map((x) => {
            const mx = Math.max(...kInertia.map((y) => y.inertia)) || 1;
            return <div key={x.k} className="bar-row"><span className="bar-label">K={x.k}</span><span className="bar"><i style={{ width: `${(x.inertia / mx) * 100}%`, background: '#2f9e64' }} /></span><span className="bar-val">{fmt(x.inertia)}</span></div>;
          })}
        </div>
      )}
    </figure>
  );
}

// ---------- 시그모이드 ----------
export function SigmoidView({ s }: { s: NonNullable<ResultState['sigmoid']> }) {
  const [th, setTh] = useState(0.5);
  const zt = Math.log(th / (1 - th));
  const cm = [[0, 0], [0, 0]];
  s.points.forEach((p) => { cm[p.y][1 / (1 + Math.exp(-p.z)) >= th ? 1 : 0]++; });
  const acc = (cm[0][0] + cm[1][1]) / (s.points.length || 1);
  const W = 360, H = 260, P = 32;
  const zs = s.points.map((p) => p.z);
  const lim = Math.max(4, ...zs.map(Math.abs)) * 1.05;
  const X = (z: number) => P + ((z + lim) / (2 * lim)) * (W - P - 8), Y = (p: number) => 8 + (1 - p) * (H - P - 8);
  const curve = Array.from({ length: 81 }, (_, i) => { const z = -lim + (i / 80) * 2 * lim; return `${i ? 'L' : 'M'}${X(z).toFixed(1)},${Y(1 / (1 + Math.exp(-z))).toFixed(1)}`; }).join('');
  return (
    <figure>
      <figcaption>시그모이드 곡선 · 확률 = 1 ÷ (1 + e^(−z))</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="fit" role="img" aria-label="시그모이드 곡선">
        <rect x={P} y={8} width={W - P - 8} height={H - P - 8} fill="none" stroke="#9aa3b2" />
        <line x1={P} x2={W - 8} y1={Y(0.5)} y2={Y(0.5)} stroke="#c3cad6" strokeDasharray="4 3" />
        <line x1={X(0)} x2={X(0)} y1={8} y2={H - P} stroke="#c3cad6" strokeDasharray="4 3" />
        <text x={P - 4} y={Y(1) + 4} fontSize={10} textAnchor="end" fill="#4a5363">1</text>
        <text x={P - 4} y={Y(0.5) + 4} fontSize={10} textAnchor="end" fill="#4a5363">0.5</text>
        <text x={P - 4} y={Y(0) + 4} fontSize={10} textAnchor="end" fill="#4a5363">0</text>
        <text x={(W + P) / 2} y={H - 8} fontSize={11} textAnchor="middle" fill="#4a5363">z = w·x + b (0보다 크면 1로 예측)</text>
        <path d={curve} fill="none" stroke="#8a52cf" strokeWidth={2.5} />
        <line x1={P} x2={W - 8} y1={Y(th)} y2={Y(th)} stroke="#c0392b" strokeWidth={1.5} />
        <line x1={X(Math.max(-lim, Math.min(lim, zt)))} x2={X(Math.max(-lim, Math.min(lim, zt)))} y1={8} y2={H - P} stroke="#c0392b" strokeWidth={1} strokeDasharray="2 2" />
        {s.points.map((p, i) => <circle key={i} cx={X(Math.max(-lim, Math.min(lim, p.z)))} cy={Y(p.y) + (p.y ? 6 : -6)} r={3.2} fill={CLASS_COLORS[p.y % CLASS_COLORS.length]} fillOpacity={0.7} />)}
      </svg>
      <div className="legend"><span className="muted">점: 데이터 (위 줄 = 정답 1, 아래 줄 = 정답 0). 가로 위치가 그 점의 z예요.</span></div>
      <div className="threshold">
        <label className="small"><b>판정 기준</b> 확률 {th.toFixed(2)} 이상이면 1
          <input type="range" min={0.1} max={0.9} step={0.05} value={th} onChange={(e) => setTh(Number(e.target.value))} aria-label="판정 기준" />
        </label>
        <div className="th-presets">{[0.3, 0.5, 0.7].map((v) => <button key={v} className={`btn ghost ${Math.abs(th - v) < 1e-9 ? 'on' : ''}`} onClick={() => setTh(v)}>{v}</button>)}</div>
        <table className="confusion">
          <thead><tr><th>실제 \ 예측</th><th>0</th><th>1</th></tr></thead>
          <tbody>{cm.map((row, i) => <tr key={i}><th>{i}</th>{row.map((v, j) => <td key={j} style={{ background: `rgba(${i === j ? '47,158,100' : '225,120,42'},${v / Math.max(1, ...cm.flat())})` }}>{v}</td>)}</tr>)}</tbody>
        </table>
        <span className="small">훈련 데이터 정확도 {(acc * 100).toFixed(1)}% · 놓친 1: {cm[1][0]}개 · 잘못 고른 1: {cm[0][1]}개</span>
      </div>
    </figure>
  );
}

// ---------- 특징 범위 ----------
export function StatsView({ list }: { list: NonNullable<ResultState['stats']> }) {
  return (
    <figure>
      <figcaption>특징 범위 (최솟값 · 평균 · 최댓값)</figcaption>
      {list.map((snap, si) => {
        const lo = Math.min(...snap.features.map((f) => f.min)), hi = Math.max(...snap.features.map((f) => f.max));
        const X = (v: number) => ((v - lo) / ((hi - lo) || 1)) * 100;
        return (
          <div key={si} className="stats-snap">
            <div className="small"><b>{snap.label}</b> <span className="muted">· 눈금 {fmt(lo)} ~ {fmt(hi)}</span></div>
            {snap.features.map((f) => (
              <div key={f.name} className="bar-row">
                <span className="bar-label">{f.name}</span>
                <span className="bar range"><i style={{ left: `${X(f.min)}%`, width: `${Math.max(0.8, X(f.max) - X(f.min))}%` }} /><b style={{ left: `${X(f.mean)}%` }} /></span>
                <span className="bar-val">σ {fmt(f.std)}</span>
              </div>
            ))}
          </div>
        );
      })}
      <div className="legend"><span className="muted">막대 = 최솟값~최댓값, 세로선 = 평균, σ = 표준편차</span></div>
    </figure>
  );
}
