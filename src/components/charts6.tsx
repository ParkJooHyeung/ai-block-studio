/** 4단원 결과 그림: 집단별 개수·정확도, 공격 그림 비교(세기 슬라이더), 특징 중요도, 주목 지도, 반별 모델 합치기 */
import { useEffect, useRef, useState } from 'react';
import type { UnitsResult } from '../runner/units';
import { Gray } from './charts3';

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const COL = ['#3a6fd8', '#e1782a', '#2ea05a', '#c83c78', '#8c5ac8', '#1eaabe', '#b4a028', '#6b7a8f'];

function Bars({ rows, max = 1, fmt = pct }: { rows: { name: string; v: number; color?: string; note?: string }[]; max?: number; fmt?: (v: number) => string }) {
  return (
    <div className="bars">
      {rows.map((r, i) => (
        <div key={i} className="bar-row">
          <span>{r.name}</span>
          <span className="bar"><i style={{ width: `${Math.max(0, Math.min(1, r.v / (max || 1))) * 100}%`, background: r.color ?? '#3a6fd8' }} /></span>
          <span className="bar-val">{fmt(r.v)}{r.note && <span className="muted small"> {r.note}</span>}</span>
        </div>
      ))}
    </div>
  );
}

export function GroupCountsView({ g }: { g: NonNullable<UnitsResult['groupCounts']> }) {
  const total = g.rows.reduce((n, r) => n + r.count, 0);
  const pos = g.classes?.[1];
  return (
    <figure>
      <figcaption>{g.group} 집단별 개수 <span className="muted small">(전체 {total}명)</span></figcaption>
      <Bars rows={g.rows.map((r, i) => ({ name: r.name, v: r.count / total, color: COL[i % COL.length], note: `${r.count}명${pos ? ` · ${pos} ${pct(r.positive / Math.max(1, r.count))}` : ''}` }))} />
    </figure>
  );
}

export function GroupScoresView({ g }: { g: NonNullable<UnitsResult['groupScores']> }) {
  return (
    <figure>
      <figcaption>{g.group} 집단별 정확도</figcaption>
      <Bars rows={g.rows.map((r, i) => ({ name: r.name, v: r.accuracy, color: COL[i % COL.length], note: `${r.count}명${r.recall !== undefined ? ` · 재현율 ${pct(r.recall)}` : ''}` }))} />
      <p className="small">가장 낮은 집단 <b>{pct(g.min)}</b> · 집단 사이 차이 <b className={Math.abs(g.gap) > 0.05 ? 'bad' : ''}>{pct(Math.abs(g.gap))}</b></p>
    </figure>
  );
}

/** 공격 그림: 세기 슬라이더로 원래 그림 + 노이즈 = 공격 그림과 모델의 답을 바꿔 본다 */
export function AdversarialView({ a }: { a: NonNullable<UnitsResult['adversarial']> }) {
  const eps = a.eps ?? [];
  const start = Math.max(0, eps.findIndex((e) => Math.abs(e - a.chosen) < 1e-9));
  const [k, setK] = useState(start);
  const i = Math.min(k, Math.max(0, eps.length - 1));
  return (
    <figure>
      <figcaption>눈에 안 보이는 공격 (FGSM)</figcaption>
      {eps.length > 0 && a.items?.length > 0 && (
        <>
          <label className="small">공격 세기 <input type="range" min={0} max={eps.length - 1} value={i} onChange={(e) => setK(Number(e.target.value))} /> <b>{eps[i]}</b> <span className="muted">(픽셀마다 최대 ±{eps[i]})</span></label>
          <div className="adv-grid">
            <span className="muted small">원래 그림</span><span className="muted small">더한 노이즈</span><span className="muted small">공격 그림</span>
            {a.items.map((it, n) => {
              const b = it.byEps[i];
              return (
                <div key={n} className="adv-row">
                  <div className="cap-cell"><Gray data={b.original} w={a.w} h={a.h} scale={3} range={[0, 1]} /><span className="small">{b.before.label} {pct(b.before.prob)}</span></div>
                  <div className="cap-cell"><Gray data={b.noise} w={a.w} h={a.h} scale={3} signed /><span className="muted small">+</span></div>
                  <div className="cap-cell"><Gray data={b.adversarial} w={a.w} h={a.h} scale={3} range={[0, 1]} /><span className={`small ${b.fooled ? 'bad' : 'ok'}`}>{b.after.label} {pct(b.after.prob)}{b.fooled ? ' 속음' : ''}</span></div>
                </div>
              );
            })}
          </div>
        </>
      )}
      {a.curve && a.curve.length > 0 && (
        <>
          <p className="small" style={{ marginTop: 8 }}>공격 세기별 시험 정확도</p>
          <Bars rows={a.curve.map((c) => ({ name: `세기 ${c.eps}`, v: c.accuracy, color: Math.abs(c.eps - a.chosen) < 1e-9 ? '#c83c78' : '#3a6fd8' }))} />
        </>
      )}
      {!a.items?.length && <p className="muted small">'공격 그림 비교 보기'를 붙이면 그림으로 볼 수 있어요.</p>}
    </figure>
  );
}

export function ImportanceView({ m }: { m: NonNullable<UnitsResult['importance']> }) {
  const rows = [...m.features].sort((a, b) => b.importance - a.importance);
  const max = Math.max(...rows.map((r) => r.importance), 1e-6);
  return (
    <figure>
      <figcaption>특징 중요도 <span className="muted small">({m.metric === '기울기 크기' ? '기울기 크기' : `그 특징을 섞으면 떨어지는 ${m.metric === 'mae' ? '오차 증가' : '정확도'}`})</span></figcaption>
      <Bars rows={rows.map((r) => ({ name: r.name, v: r.importance, note: r.std ? `±${r.std.toFixed(3)}` : '' }))} max={max} fmt={(v) => v.toFixed(3)} />
      {m.baseline ? <p className="muted small">섞기 전 점수 {m.metric === 'mae' || m.metric.includes('RMSE') ? m.baseline.toFixed(2) : pct(m.baseline)}</p> : null}
    </figure>
  );
}

/** 그림 위에 주목 지도를 빨갛게 겹친다 */
function Overlay({ image, map, w, h, scale = 4 }: { image: number[]; map: number[]; w: number; h: number; scale?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const ctx = c.getContext('2d')!;
    const img = ctx.createImageData(w, h);
    let mx = 1e-9; for (const v of map) mx = Math.max(mx, v);
    for (let i = 0; i < w * h; i++) {
      const g = Math.round(255 * (1 - Math.min(1, Math.max(0, image[i] ?? 0))) * 0.55 + 100);
      const s = Math.max(0, Math.min(1, ((map[i] ?? 0) / mx - 0.2) / 0.8)) ** 0.8;
      img.data.set([Math.round(g * (1 - s) + 230 * s), Math.round(g * (1 - s) + 40 * s), Math.round(g * (1 - s) + 40 * s), 255], i * 4);
    }
    ctx.putImageData(img, 0, 0);
  }, [image, map, w, h]);
  return <canvas ref={ref} width={w} height={h} style={{ width: w * scale, height: h * scale, imageRendering: 'pixelated' }} />;
}

export function SaliencyView({ s }: { s: NonNullable<UnitsResult['saliency']> }) {
  return (
    <figure>
      <figcaption>모델이 주목한 곳 <span className="muted small">(빨갈수록 답에 크게 영향)</span></figcaption>
      <div className="img-grid">{s.items.map((it, i) => (
        <div key={i} className="cap-cell">
          <Overlay image={it.image} map={it.map} w={s.w} h={s.h} />
          <span className="small">정답 {it.label} → {it.pred}{it.marked ? ' · 점 있음' : ''}</span>
        </div>
      ))}</div>
      {s.clean !== undefined && <p className="small">점을 지운 시험 그림(점 찍었던 숫자) 정확도 <b className={s.clean < 0.9 ? 'bad' : 'ok'}>{pct(s.clean)}</b></p>}
    </figure>
  );
}

export function ClientsView({ c }: { c: NonNullable<UnitsResult['clients']> }) {
  const H = 140, W = 320;
  const n = c.history.length;
  const x = (i: number) => (n <= 1 ? W / 2 : (i / (n - 1)) * (W - 40) + 30);
  const y = (v: number) => H - 10 - v * (H - 20);
  const names = c.clients.map((k) => k.name);
  return (
    <figure>
      <figcaption>반별 모델과 합친 모델 <span className="muted small">({c.mode === 'iid' ? '반마다 고르게' : '반마다 다른 숫자'}{c.dp ? ` · 노이즈 ${c.dp.noise}` : ''})</span></figcaption>
      <div className="clients">{c.clients.map((k, i) => (
        <div key={k.name} className="client">
          <b style={{ color: COL[i % COL.length] }}>{k.name}</b> <span className="muted small">{k.count}장</span>
          {k.classes && <div className="mini-hist">{k.classes.map((v, j) => <i key={j} title={`${j}: ${v}장`} style={{ height: `${(v / Math.max(1, ...k.classes!)) * 24}px` }} />)}</div>}
        </div>
      ))}</div>
      {n > 0 && (
        <svg viewBox={`0 0 ${W} ${H}`} className="line-chart" style={{ maxWidth: 420 }}>
          {[0, 0.5, 1].map((v) => <g key={v}><line x1={30} x2={W - 10} y1={y(v)} y2={y(v)} stroke="#eee" /><text x={2} y={y(v) + 3} fontSize={8} fill="#999">{v * 100}%</text></g>)}
          {names.map((nm, j) => <polyline key={nm} fill="none" stroke={COL[j % COL.length]} strokeWidth={1} strokeOpacity={0.6} points={c.history.map((r, i) => `${x(i)},${y(r.clients.find((q) => q.name === nm)?.accuracy ?? 0)}`).join(' ')} />)}
          <polyline fill="none" stroke="#111" strokeWidth={2.2} points={c.history.map((r, i) => `${x(i)},${y(r.average)}`).join(' ')} />
        </svg>
      )}
      {n > 0 && <p className="small">굵은 선 = 가중치를 평균 낸 합친 모델 · 마지막 {pct(c.accuracy ?? c.history[n - 1].average)}{c.epsilon ? ` · 개인정보 보호 정도 ε ≈ ${c.epsilon.toFixed(1)} (작을수록 강함)` : ''}</p>}
      {!n && <p className="muted small">연합학습을 실행하면 라운드별 정확도가 그려져요.</p>}
    </figure>
  );
}
