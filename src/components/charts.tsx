import React, { useEffect, useRef } from "react";
import type { Inspection, StepInfo, TabularDataset } from '../engine/types';
import type { Bounds, ResultState } from '../runner/runner';

export const CLASS_COLORS = ['#3a6fd8', '#e1782a', '#2f9e64', '#b8458f', '#7a5c2e'];
const rgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

const W = 360, H = 300, PAD = 36;

function useCanvas(draw: (ctx: CanvasRenderingContext2D) => void, deps: unknown[]) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = W * dpr; c.height = H * dpr;
    const ctx = c.getContext('2d')!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    draw(ctx);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return ref;
}

function axes(ctx: CanvasRenderingContext2D, b: Bounds, xl: string, yl: string) {
  ctx.strokeStyle = '#9aa3b2'; ctx.lineWidth = 1;
  ctx.strokeRect(PAD, 8, W - PAD - 8, H - PAD - 8);
  ctx.fillStyle = '#4a5363'; ctx.font = '11px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(xl, (PAD + W - 8) / 2, H - 6);
  ctx.fillText(fmt(b.xMin), PAD + 8, H - PAD + 14); ctx.fillText(fmt(b.xMax), W - 20, H - PAD + 14);
  ctx.save(); ctx.translate(11, (H - PAD) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(yl, 0, 0); ctx.restore();
  ctx.textAlign = 'right';
  ctx.fillText(fmt(b.yMax), PAD - 3, 18); ctx.fillText(fmt(b.yMin), PAD - 3, H - PAD);
}
const fmt = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
const sx = (b: Bounds, x: number) => PAD + ((x - b.xMin) / (b.xMax - b.xMin)) * (W - PAD - 8);
const sy = (b: Bounds, y: number) => 8 + (1 - (y - b.yMin) / (b.yMax - b.yMin)) * (H - PAD - 8);

function points(ctx: CanvasRenderingContext2D, b: Bounds, d: TabularDataset, hollow: boolean, regression: boolean) {
  for (const r of d.rows) {
    const x = r.x[0], y = regression ? r.y : r.x[1];
    const col = regression ? '#3a6fd8' : CLASS_COLORS[r.y % CLASS_COLORS.length];
    ctx.beginPath(); ctx.arc(sx(b, x), sy(b, y), hollow ? 4 : 3.5, 0, Math.PI * 2);
    if (hollow) { ctx.strokeStyle = col; ctx.lineWidth = 1.6; ctx.stroke(); }
    else { ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = 'rgba(255,255,255,.8)'; ctx.lineWidth = 0.8; ctx.stroke(); }
  }
}

function boundsOf(sets: TabularDataset[], regression: boolean): Bounds {
  const xs = sets.flatMap((d) => d.rows.map((r) => r.x[0]));
  const ys = sets.flatMap((d) => d.rows.map((r) => (regression ? r.y : r.x[1])));
  const p = (a: number, z: number) => { const m = (z - a) * 0.08 || 1; return [a - m, z + m]; };
  const [xMin, xMax] = p(Math.min(...xs), Math.max(...xs));
  const [yMin, yMax] = p(Math.min(...ys), Math.max(...ys));
  return { xMin, xMax, yMin, yMax };
}

export function Legend({ names, extra }: { names: string[]; extra?: string }) {
  return (
    <div className="legend">
      {names.map((n, i) => <span key={n}><i style={{ background: CLASS_COLORS[i % CLASS_COLORS.length] }} />{n}</span>)}
      {extra && <span className="muted">{extra}</span>}
    </div>
  );
}

export function Scatter({ s }: { s: NonNullable<ResultState['scatter']> }) {
  const regression = s.train.task === 'regression';
  const ref = useCanvas((ctx) => {
    const sets = [s.train, ...(s.test ? [s.test] : [])];
    const b = boundsOf(sets, regression);
    axes(ctx, b, s.train.features[0], regression ? s.train.label : s.train.features[1] ?? '');
    points(ctx, b, s.train, false, regression);
    if (s.test) points(ctx, b, s.test, true, regression);
    if (s.line) {
      const { w, b: bb } = s.line;
      ctx.save(); ctx.beginPath(); ctx.rect(PAD, 8, W - PAD - 8, H - PAD - 8); ctx.clip();
      ctx.strokeStyle = '#c0392b'; ctx.lineWidth = 2.5; ctx.beginPath();
      ctx.moveTo(sx(b, b.xMin), sy(b, w * b.xMin + bb)); ctx.lineTo(sx(b, b.xMax), sy(b, w * b.xMax + bb)); ctx.stroke();
      ctx.restore();
    }
  }, [s]);
  return (
    <figure>
      <figcaption>산점도{s.line ? ` · 예측 = ${s.line.w.toFixed(2)} × x + ${s.line.b.toFixed(2)}` : ''}</figcaption>
      <canvas ref={ref} style={{ width: W, maxWidth: '100%', aspectRatio: `${W} / ${H}`, height: 'auto' }} role="img" aria-label="산점도" />
      <Legend names={regression ? [] : s.train.classNames ?? []} extra={s.test ? `● 훈련  ○ ${s.testLabel ?? '테스트'}` : undefined} />
    </figure>
  );
}

export function Boundary({ s }: { s: NonNullable<ResultState['boundary']> }) {
  const ref = useCanvas((ctx) => {
    const b = s.bounds;
    const n = s.grid.length;
    const cw = (W - PAD - 8) / n, ch = (H - PAD - 8) / n;
    for (let iy = 0; iy < n; iy++)
      for (let ix = 0; ix < n; ix++) {
        const c = s.grid[iy][ix];
        const [r, g, bb] = rgb(CLASS_COLORS[c % CLASS_COLORS.length]);
        const p = s.gridProb?.[iy][ix] ?? 1;
        ctx.fillStyle = `rgba(${r},${g},${bb},${0.12 + 0.28 * p})`;
        // iy=0 은 yMin 쪽(아래)
        ctx.fillRect(PAD + ix * cw, 8 + (n - 1 - iy) * ch, cw + 0.5, ch + 0.5);
      }
    axes(ctx, b, s.train.features[0], s.train.features[1]);
    points(ctx, b, s.train, false, false);
    if (s.test) points(ctx, b, s.test, true, false);
  }, [s]);
  return (
    <figure>
      <figcaption>결정 경계{s.epoch ? ` · ${s.epoch}번째 학습` : ''}</figcaption>
      <canvas ref={ref} style={{ width: W, maxWidth: '100%', aspectRatio: `${W} / ${H}`, height: 'auto' }} role="img" aria-label="결정 경계" />
      <Legend names={s.classNames} extra={s.test ? '● 훈련  ○ 평가용' : undefined} />
    </figure>
  );
}

export function LossCurve({ history, title }: { history: StepInfo[]; title?: string }) {
  const pts = history.filter((h) => h.loss !== undefined);
  if (!pts.length) return null;
  const hasVal = pts.some((p) => p.valLoss !== undefined);
  const all = pts.flatMap((p) => [p.loss!, ...(p.valLoss !== undefined ? [p.valLoss] : [])]).filter(Number.isFinite);
  const maxL = Math.max(...all) || 1;
  const n = pts.length;
  const X = (i: number) => PAD + (i / Math.max(1, n - 1)) * (W - PAD - 8);
  const Y = (v: number) => 8 + (1 - Math.min(v, maxL) / maxL) * (H - PAD - 8);
  const path = (k: 'loss' | 'valLoss') => pts.map((p, i) => (p[k] === undefined ? '' : `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(p[k]!).toFixed(1)}`)).join('');
  // 검증 손실이 가장 낮았던 지점 (과적합 시작점)
  let best = -1;
  if (hasVal) { let m = Infinity; pts.forEach((p, i) => { if (p.valLoss! < m) { m = p.valLoss!; best = i; } }); }
  return (
    <figure>
      <figcaption>{title ?? '손실 곡선'} · {pts[n - 1].epoch}번 학습</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="fit" role="img" aria-label="손실 곡선">
        <rect x={PAD} y={8} width={W - PAD - 8} height={H - PAD - 8} fill="none" stroke="#9aa3b2" />
        <text x={PAD - 4} y={18} fontSize={11} textAnchor="end" fill="#4a5363">{fmt(maxL)}</text>
        <text x={PAD - 4} y={H - PAD} fontSize={11} textAnchor="end" fill="#4a5363">0</text>
        <text x={(W + PAD) / 2} y={H - 6} fontSize={11} textAnchor="middle" fill="#4a5363">학습 횟수(에폭)</text>
        <path d={path('loss')} fill="none" stroke="#3a6fd8" strokeWidth={2} />
        {hasVal && <path d={path('valLoss')} fill="none" stroke="#e1782a" strokeWidth={2} strokeDasharray="5 3" />}
        {best > 0 && best < n - 3 && (
          <g>
            <line x1={X(best)} x2={X(best)} y1={8} y2={H - PAD} stroke="#c0392b" strokeDasharray="2 3" />
            <text x={X(best) + 4} y={22} fontSize={11} fill="#c0392b">검증 손실 최저</text>
          </g>
        )}
      </svg>
      <div className="legend">
        <span><i style={{ background: '#3a6fd8' }} />훈련 손실 {pts[n - 1].loss!.toFixed(3)}</span>
        {hasVal && <span><i style={{ background: '#e1782a' }} />검증 손실 {pts[n - 1].valLoss?.toFixed(3)}</span>}
      </div>
    </figure>
  );
}

export function Contour({ c }: { c: NonNullable<ResultState['contour']> }) {
  const ref = useCanvas((ctx) => {
    const b: Bounds = { xMin: c.w[0], xMax: c.w[1], yMin: c.b[0], yMax: c.b[1] };
    const n = c.surface.length;
    if (n) {
      const flat = c.surface.flat();
      const lo = Math.min(...flat), hi = Math.max(...flat);
      const cw = (W - PAD - 8) / n, ch = (H - PAD - 8) / n;
      for (let iy = 0; iy < n; iy++)
        for (let ix = 0; ix < n; ix++) {
          const t = Math.sqrt((c.surface[iy][ix] - lo) / (hi - lo || 1));
          // 낮은 곳은 밝고, 높은 곳은 짙게. 등고선 띠
          const band = Math.floor(t * 10) % 2 === 0 ? 0 : 8;
          const v = Math.round(250 - t * 150 - band);
          ctx.fillStyle = `rgb(${v - 30},${v - 10},${v + 5})`;
          ctx.fillRect(PAD + ix * cw, 8 + (n - 1 - iy) * ch, cw + 0.5, ch + 0.5);
        }
    }
    axes(ctx, b, 'w (기울기)', 'b (절편)');
    ctx.strokeStyle = '#e1782a'; ctx.lineWidth = 2; ctx.beginPath();
    c.path.forEach((p, i) => (i ? ctx.lineTo(sx(b, p.w), sy(b, p.b)) : ctx.moveTo(sx(b, p.w), sy(b, p.b))));
    ctx.stroke();
    for (const p of c.path) { ctx.fillStyle = '#e1782a'; ctx.beginPath(); ctx.arc(sx(b, p.w), sy(b, p.b), 2.2, 0, Math.PI * 2); ctx.fill(); }
    const last = c.path[c.path.length - 1];
    if (last) { ctx.fillStyle = '#c0392b'; ctx.beginPath(); ctx.arc(sx(b, last.w), sy(b, last.b), 6, 0, Math.PI * 2); ctx.fill(); }
  }, [c]);
  return (
    <figure>
      <figcaption>손실 등고선 · {Math.max(0, c.path.length - 1)}걸음</figcaption>
      <canvas ref={ref} style={{ width: W, maxWidth: '100%', aspectRatio: `${W} / ${H}`, height: 'auto' }} role="img" aria-label="손실 등고선과 이동 경로" />
      <div className="legend"><span className="muted">밝을수록 손실이 작아요. 빨간 점이 지금 위치예요.</span></div>
    </figure>
  );
}

export function Network({ n }: { n: Inspection }) {
  const arch = n.architecture;
  if (!arch?.length) return <p className="muted">학습을 한 번 이상 하면 신경망 그림이 보여요.</p>;
  const cols = arch.length;
  const X = (l: number) => 30 + (l / Math.max(1, cols - 1)) * (W - 60);
  const Y = (l: number, j: number) => { const k = Math.min(arch[l], 12); return H / 2 + (j - (k - 1) / 2) * Math.min(22, (H - 40) / k); };
  const wmax = Math.max(1e-6, ...(n.weights ?? []).flat(2).map(Math.abs));
  const lines: React.ReactElement[] = [];
  for (let l = 1; l < cols; l++)
    for (let j = 0; j < Math.min(arch[l], 12); j++)
      for (let i = 0; i < Math.min(arch[l - 1], 12); i++) {
        const w = n.weights?.[l - 1]?.[j]?.[i] ?? 0;
        lines.push(<line key={`${l}-${j}-${i}`} x1={X(l - 1)} y1={Y(l - 1, i)} x2={X(l)} y2={Y(l, j)} stroke={w >= 0 ? '#3a6fd8' : '#e1782a'} strokeOpacity={0.25 + 0.6 * Math.abs(w) / wmax} strokeWidth={0.4 + 2.6 * Math.abs(w) / wmax} />);
      }
  return (
    <figure>
      <figcaption>신경망 그림 · {arch.join(' → ')}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: W, height: "auto" }} className="fit" role="img" aria-label="신경망 구조">
        {lines}
        {arch.map((k, l) => Array.from({ length: Math.min(k, 12) }, (_, j) => {
          const a = n.activations?.[l]?.[j];
          const fill = a === undefined ? '#fff' : `rgba(201,154,0,${Math.min(1, Math.abs(a))})`;
          return <circle key={`${l}-${j}`} cx={X(l)} cy={Y(l, j)} r={7} fill={fill} stroke="#2b3445" />;
        }))}
        {arch.map((k, l) => <text key={l} x={X(l)} y={H - 6} fontSize={11} textAnchor="middle" fill="#4a5363">{l === 0 ? '입력' : l === cols - 1 ? '출력' : `은닉${l}`} {k > 12 ? `(${k})` : ''}</text>)}
      </svg>
      <div className="legend"><span><i style={{ background: '#3a6fd8' }} />양의 가중치</span><span><i style={{ background: '#e1782a' }} />음의 가중치</span><span className="muted">원 색: 첫 데이터의 뉴런 출력</span></div>
    </figure>
  );
}

export function Confusion({ c }: { c: NonNullable<ResultState['confusion']> }) {
  const max = Math.max(1, ...c.matrix.flat());
  return (
    <figure>
      <figcaption>혼동행렬 (행: 실제, 열: 예측)</figcaption>
      <table className="confusion">
        <thead><tr><th />{c.classNames.map((n) => <th key={n}>{n}</th>)}</tr></thead>
        <tbody>{c.matrix.map((row, i) => (
          <tr key={i}><th>{c.classNames[i]}</th>{row.map((v, j) => <td key={j} style={{ background: `rgba(${i === j ? '47,158,100' : '225,120,42'},${v / max})` }}>{v}</td>)}</tr>
        ))}</tbody>
      </table>
    </figure>
  );
}

export function KHistory({ rows }: { rows: ResultState['kHistory'] }) {
  if (!rows.length) return null;
  return (
    <figure>
      <figcaption>K별 정확도 (실행할 때마다 쌓여요)</figcaption>
      <div className="bars">
        {rows.map((r, i) => (
          <div key={i} className="bar-row">
            <span className="bar-label">K={r.k}{r.normalized ? ' · 정규화' : ''}</span>
            <span className="bar"><i style={{ width: `${r.accuracy * 100}%`, background: r.normalized ? '#2f9e64' : '#8a52cf' }} /></span>
            <span className="bar-val">{(r.accuracy * 100).toFixed(1)}%</span>
          </div>
        ))}
      </div>
    </figure>
  );
}

export function ProbBars({ names, probs }: { names: string[]; probs: number[] }) {
  return (
    <div className="bars">
      {names.map((n, i) => (
        <div key={n} className="bar-row">
          <span className="bar-label">{n}</span>
          <span className="bar"><i style={{ width: `${(probs[i] ?? 0) * 100}%`, background: CLASS_COLORS[i % CLASS_COLORS.length] }} /></span>
          <span className="bar-val">{((probs[i] ?? 0) * 100).toFixed(0)}%</span>
        </div>
      ))}
    </div>
  );
}
