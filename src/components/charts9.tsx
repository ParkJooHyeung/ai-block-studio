/** 6단원 시계열: 선 그래프 + 훈련/시험 경계, 예측과 예측 구간 띠, 이상 표시, 가중치, 거리별 오차 */
import { useState } from 'react';

export interface SeriesViewData {
  title: string;
  /** 칸 이름 (날짜 또는 시각) */
  t: (string | number)[];
  y: number[];
  unit?: string;
  /** 시험이 시작하는 칸 번호 */
  split?: number;
  /** 예측 (칸 번호 → 값), 예측 구간 */
  forecast?: { name: string; values: (number | null)[]; lo?: (number | null)[]; hi?: (number | null)[] };
  /** 이상: 찾은 칸, 정답 칸(채점용) */
  anomalies?: { found: number[]; truth?: number[] };
  /** 정확도 표시 줄 */
  caption?: string;
}

export function SeriesView({ d }: { d: SeriesViewData }) {
  const n = d.y.length;
  const hasTest = d.split !== undefined && d.split < n;
  const [zoom, setZoom] = useState<'all' | 'test'>(hasTest && d.forecast ? 'test' : 'all');
  const from = zoom === 'test' && hasTest ? Math.max(0, d.split! - Math.round((n - d.split!) * 0.25)) : 0;
  const idx = Array.from({ length: n - from }, (_, k) => from + k);
  const W = 380, H = 190, L = 34, R = 8, T = 8, B = 22;
  const vals = idx.flatMap((i) => [d.y[i], d.forecast?.values[i], d.forecast?.lo?.[i], d.forecast?.hi?.[i]]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const x = (i: number) => L + ((i - from) / Math.max(1, n - 1 - from)) * (W - L - R);
  const y = (v: number) => T + (1 - (v - lo) / (hi - lo || 1)) * (H - T - B);
  const path = (get: (i: number) => number | null | undefined) => {
    let s = '';
    let pen = false;
    for (const i of idx) {
      const v = get(i);
      if (typeof v !== 'number' || !Number.isFinite(v)) { pen = false; continue; }
      s += `${pen ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    }
    return s;
  };
  let band = '';
  if (d.forecast?.lo && d.forecast.hi) {
    const ok = idx.filter((i) => typeof d.forecast!.lo![i] === 'number' && typeof d.forecast!.hi![i] === 'number');
    if (ok.length) band = `M${ok.map((i) => `${x(i).toFixed(1)},${y(d.forecast!.hi![i]!).toFixed(1)}`).join('L')}L${ok.reverse().map((i) => `${x(i).toFixed(1)},${y(d.forecast!.lo![i]!).toFixed(1)}`).join('L')}Z`;
  }
  const found = new Set(d.anomalies?.found ?? []);
  const truth = new Set(d.anomalies?.truth ?? []);
  const label = (i: number) => String(d.t[i] ?? i);
  return (
    <figure className="line-chart ts-chart">
      <figcaption>
        <b>{d.title}</b>
        {hasTest && d.forecast && (
          <span className="row-gap" style={{ float: 'right' }}>
            <button className={`btn small ${zoom === 'all' ? 'primary' : ''}`} onClick={() => setZoom('all')}>전체</button>
            <button className={`btn small ${zoom === 'test' ? 'primary' : ''}`} onClick={() => setZoom('test')}>시험 기간 확대</button>
          </span>
        )}
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%">
        {[lo, (lo + hi) / 2, hi].map((v) => <g key={v}><line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="#eee" /><text x={2} y={y(v) + 3} fontSize={9} fill="#888">{v.toFixed(Math.abs(hi - lo) < 10 ? 1 : 0)}</text></g>)}
        {hasTest && d.split! >= from && <><rect x={x(d.split!)} y={T} width={W - R - x(d.split!)} height={H - T - B} fill="#f8fafc" /><line x1={x(d.split!)} x2={x(d.split!)} y1={T} y2={H - B} stroke="#94a3b8" strokeDasharray="3 3" /><text x={x(d.split!) + 3} y={T + 9} fontSize={9} fill="#64748b">시험 →</text></>}
        {band && <path d={band} fill="rgba(217,119,6,.18)" stroke="none" />}
        <path d={path((i) => d.y[i])} fill="none" stroke="#334155" strokeWidth={1} />
        {d.forecast && <path d={path((i) => d.forecast!.values[i])} fill="none" stroke="#d97706" strokeWidth={1.6} />}
        {idx.filter((i) => found.has(i)).map((i) => <circle key={`f${i}`} cx={x(i)} cy={y(d.y[i])} r={3} fill={truth.size && !truth.has(i) ? '#f59e0b' : '#dc2626'} />)}
        {idx.filter((i) => truth.has(i) && !found.has(i)).map((i) => <circle key={`m${i}`} cx={x(i)} cy={y(d.y[i])} r={3.5} fill="none" stroke="#dc2626" strokeWidth={1.2} />)}
        <text x={L} y={H - 6} fontSize={9} fill="#888">{label(from)}</text>
        <text x={W - R} y={H - 6} fontSize={9} fill="#888" textAnchor="end">{label(n - 1)}</text>
      </svg>
      <div className="small">
        <span style={{ color: '#334155' }}>— 실제{d.unit ? ` (${d.unit})` : ''}</span>
        {d.forecast && <span style={{ color: '#d97706', marginLeft: 10 }}>— {d.forecast.name}</span>}
        {band && <span style={{ color: '#b45309', marginLeft: 10 }}>▒ 예측 구간</span>}
        {d.anomalies && <><span style={{ color: '#dc2626', marginLeft: 10 }}>● 찾은 이상</span>{truth.size > 0 && <><span style={{ color: '#f59e0b', marginLeft: 10 }}>● 잘못 찾음</span><span style={{ color: '#dc2626', marginLeft: 10 }}>○ 놓친 이상</span></>}</>}
      </div>
      {d.caption && <p className="small">{d.caption}</p>}
    </figure>
  );
}

/** 가중치 막대 (자기회귀) */
export function WeightsView({ w }: { w: { name: string; value: number }[] }) {
  const mx = Math.max(1e-9, ...w.map((x) => Math.abs(x.value)));
  return (
    <div>
      <h4>모델의 가중치 <span className="small">(오른쪽 = 늘리는 쪽, 왼쪽 = 줄이는 쪽)</span></h4>
      <div className="wbars">
        {w.map((x) => (
          <div key={x.name} className="wbar"><span>{x.name}</span>
            <div className="wtrack"><div className="wmid" /><div style={{ position: 'absolute', top: 0, bottom: 0, left: x.value >= 0 ? '50%' : `${50 - (Math.abs(x.value) / mx) * 50}%`, width: `${(Math.abs(x.value) / mx) * 50}%`, background: x.value >= 0 ? '#dc2626' : '#2563eb' }} /></div>
            <b>{x.value.toFixed(2)}</b></div>
        ))}
      </div>
    </div>
  );
}

/** 며칠 뒤까지: 거리별 평균 오차 */
export function HorizonErrorView({ e }: { e: number[] }) {
  const mx = Math.max(1e-9, ...e);
  return (
    <div>
      <h4>며칠 뒤를 맞히나 <span className="small">(예측 거리별 평균 절대 오차)</span></h4>
      <div className="cv-folds">
        {e.map((v, i) => (
          <div key={i} className="cv-fold"><div className="rate-track tall"><div style={{ height: `${(v / mx) * 100}%`, background: '#d97706' }} /></div><span className="small">{i + 1}일 뒤</span><span className="small">{v.toFixed(1)}</span></div>
        ))}
      </div>
      <p className="small">멀리 내다볼수록 오차가 커지는지 봐요.</p>
    </div>
  );
}
