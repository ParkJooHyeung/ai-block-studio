/** 7단원 추천, 8단원 라벨·정제·능동 학습 화면 */
import { useState } from 'react';
import type { Units78Result } from '../runner/units78';
import { handLabels } from '../runner/units78';

const GC = ['#7c3aed', '#2563eb', '#16a34a', '#d97706', '#db2777', '#0891b2', '#65a30d', '#475569'];
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
type R = Units78Result;

// ---------- 별점표 ----------
export function RatingsView({ v }: { v: NonNullable<R['ratingsView']> }) {
  const cs = 5, U = v.users, I = v.items.length;
  const W = 40 + I * cs, H = 20 + U * cs;
  const color = (r: number) => ['#fee2e2', '#fecaca', '#fde68a', '#bbf7d0', '#4ade80', '#15803d'][r] ?? '#eee';
  return (
    <div>
      <h4>별점표 <span className="small">(학생 {U}명 × 책 {I}권, 회색 = 안 읽음{v.split ? ', 테두리 = 시험으로 숨긴 칸' : ''})</span></h4>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ background: '#fff' }}>
        <rect x={40} y={20} width={I * cs} height={U * cs} fill="#e5e7eb" />
        {v.genres.map((g, k) => <text key={g} x={40 + (k * I / v.genres.length + I / v.genres.length / 2) * cs} y={12} fontSize={8} textAnchor="middle" fill={GC[k]}>{g}</text>)}
        {v.cells.map((c, k) => <rect key={k} x={40 + c.i * cs} y={20 + c.u * cs} width={cs - 0.5} height={cs - 0.5} fill={color(c.r)} stroke={c.test ? '#111' : 'none'} strokeWidth={0.6} />)}
        {v.newItems?.map((i) => <rect key={`n${i}`} x={40 + i * cs} y={20} width={cs} height={U * cs} fill="none" stroke="#dc2626" strokeWidth={0.8} />)}
        <text x={2} y={24} fontSize={7} fill="#888">1번</text><text x={2} y={20 + U * cs} fontSize={7} fill="#888">{U}번</text>
      </svg>
      <p className="small">색: 1점 분홍 → 5점 진한 초록. 대부분 빈칸이라 추천은 이 빈칸을 채우는 일이에요.{v.newItems ? ' 빨간 세로줄 = 아무도 안 읽은 새 책.' : ''}</p>
    </div>
  );
}

export function RecScoresView({ s }: { s: NonNullable<R['recScores']> }) {
  return (
    <div>
      <h4>추천 채점 <span className="small">({s.model}{s.lambda ? `, 다양성 λ ${s.lambda}` : ''})</span></h4>
      <div className="tiles4">
        <div className="tile"><span className="muted">{s.newOnly ? '새 책 ' : ''}별점 오차 RMSE</span><b>{s.rmse.toFixed(3)}</b></div>
        <div className="tile"><span className="muted">좋아한 책이 상위 5권에</span><b>{pct(s.hitAt5)}</b></div>
        <div className="tile"><span className="muted">5권의 장르 수</span><b>{s.genreDiversity.toFixed(2)}</b></div>
        <div className="tile"><span className="muted">한 번이라도 추천된 책</span><b>{pct(s.coverage)}</b></div>
      </div>
      <p className="small">시험 칸에 4점 이상 준 책이 있는 학생 {s.users}명 기준이에요.</p>
    </div>
  );
}

export function NeighborsView({ n }: { n: NonNullable<R['neighbors']> }) {
  return (
    <div>
      <h4>{n.user + 1}번 학생과 취향이 비슷한 친구</h4>
      <div className="rate-bars">
        {n.list.map((q) => (
          <div key={q.user} className="rate-row nb"><span>{q.user + 1}번</span><div className="rate-track"><div style={{ width: `${Math.max(0, q.similarity) * 100}%`, background: '#7c3aed' }} /></div><b>{q.similarity.toFixed(2)}</b><span className="small">좋아한 장르 {q.favorite} · {q.count}권 읽음</span></div>
        ))}
      </div>
      <p className="small">유사도 = 각자 평균을 뺀 별점이 같은 방향인 정도(코사인). 1에 가까울수록 취향이 비슷해요.</p>
    </div>
  );
}

export function RecListView({ r }: { r: NonNullable<R['recList']> }) {
  const [lam, setLam] = useState(r.lambda);
  const read = new Set(r.read);
  const cand = r.items.filter((b) => !read.has(b.id));
  const pick: number[] = [];
  while (pick.length < 5 && pick.length < cand.length) {
    let best = -1, bs = -Infinity;
    for (const b of cand) { if (pick.includes(b.id)) continue; const sc = r.pred[b.id] - lam * pick.filter((j) => r.items[j].genre === b.genre).length; if (sc > bs) { bs = sc; best = b.id; } }
    pick.push(best);
  }
  const genres = [...new Set(r.items.map((b) => b.genre))];
  return (
    <div>
      <h4>{r.user + 1}번 학생 추천 5권 <span className="small">({r.model})</span></h4>
      <ol className="rec-list">
        {pick.map((i) => <li key={i}><span className="gtag" style={{ background: GC[genres.indexOf(r.items[i].genre)] }}>{r.items[i].genre}</span> {r.items[i].title} <span className="muted">예상 ★{r.pred[i].toFixed(1)}</span></li>)}
      </ol>
      <label className="small slider-row">다양성 λ <input type="range" min={0} max={2} step={0.1} value={lam} onChange={(e) => setLam(Number(e.target.value))} /> <b>{lam.toFixed(1)}</b> · 장르 {new Set(pick.map((i) => r.items[i].genre)).size}가지</label>
      <p className="small">λ를 올리면 같은 장르 책이 이미 골라졌을 때 점수를 깎아서 여러 장르가 섞여요(필터 버블 줄이기). 이 슬라이더는 보기만 바꿔요. 채점은 블록의 λ로 해요.</p>
    </div>
  );
}

export function ProfileView({ p }: { p: NonNullable<R['profile']> }) {
  const mx = Math.max(0.5, ...p.rows.filter((q) => q.count).map((q) => Math.abs(q.mean - p.mean)));
  return (
    <div>
      <h4>{p.user + 1}번 학생 취향 <span className="small">(평소 평균 ★{p.mean.toFixed(2)}보다 높게/낮게)</span></h4>
      <div className="wbars">
        {p.rows.map((q) => { const d = q.count ? q.mean - p.mean : 0; return (
          <div key={q.genre} className="wbar"><span>{q.genre}</span>
            <div className="wtrack"><div className="wmid" /><div style={{ position: 'absolute', top: 0, bottom: 0, left: d >= 0 ? '50%' : `${50 - (Math.abs(d) / mx) * 50}%`, width: `${(Math.abs(d) / mx) * 50}%`, background: d >= 0 ? '#16a34a' : '#dc2626' }} /></div>
            <b className="small">{q.count ? `${d >= 0 ? '+' : ''}${d.toFixed(2)} (${q.count}권)` : '안 읽음'}</b></div>
        ); })}
      </div>
    </div>
  );
}

export function ItemMapView({ m }: { m: NonNullable<R['itemMap']> }) {
  const xs = m.points.map((p) => p.x), ys = m.points.map((p) => p.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const W = 360, H = 260, sx = (v: number) => 20 + ((v - x0) / (x1 - x0 || 1)) * (W - 40), sy = (v: number) => H - 20 - ((v - y0) / (y1 - y0 || 1)) * (H - 40);
  return (
    <div>
      <h4>책 임베딩 지도 <span className="small">(행렬 분해가 배운 책 벡터, 장르별 색)</span></h4>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ background: '#fafafa', borderRadius: 8 }}>
        {m.points.map((p) => <g key={p.id}><circle cx={sx(p.x)} cy={sy(p.y)} r={5} fill={GC[m.genres.indexOf(p.genre)]} opacity={0.8}><title>{p.title}</title></circle></g>)}
      </svg>
      <div className="small">{m.genres.map((g, k) => <span key={g} style={{ color: GC[k], marginRight: 8 }}>● {g}</span>)}</div>
      {m.purity !== undefined && <p className="small">가장 가까운 책이 같은 장르인 비율 {pct(m.purity)} (아무렇게나 놓으면 약 14%). 장르를 알려 주지 않았는데도 별점만으로 장르끼리 모였어요.</p>}
    </div>
  );
}

export function CoverageView({ c }: { c: NonNullable<R['recCoverage']> }) {
  const mx = Math.max(1, ...c.counts);
  const zero = c.counts.filter((v) => !v).length;
  return (
    <div>
      <h4>책마다 추천된 횟수 <span className="small">(학생 전체의 상위 5권)</span></h4>
      <div className="cov-bars">
        {c.counts.map((v, i) => <div key={i} title={`${c.items[i].title}: ${v}명`} style={{ height: `${(v / mx) * 100}%`, background: GC[c.genres.indexOf(c.items[i].genre)] }} />)}
      </div>
      <p className="small">한 번도 추천되지 않은 책 {zero}권 / {c.items.length}권. 몇 권에만 몰리면 다른 책은 아무도 발견하지 못해요.</p>
    </div>
  );
}

// ---------- 라벨 ----------
export function LabelCompareView({ l }: { l: NonNullable<R['labelCompare']> }) {
  const [, force] = useState(0);
  const [onlyDiff, setOnlyDiff] = useState(false);
  const rows = l.rows.filter((r) => !onlyDiff || new Set(l.labelers.map((w) => r.labels[w])).size > 1);
  const diff = l.rows.filter((r) => new Set(l.labelers.map((w) => r.labels[w])).size > 1).length;
  return (
    <div>
      <h4>라벨 비교표 <span className="small">(세 사람이 다르게 붙인 줄 {diff}개)</span></h4>
      <div className="row-gap small">
        <label><input type="checkbox" checked={onlyDiff} onChange={(e) => setOnlyDiff(e.target.checked)} /> 다른 줄만</label>
        <span>· 직접 붙인 라벨 {handLabels.size}개</span>
        <button className="btn small" onClick={() => { handLabels.clear(); force((k) => k + 1); }}>직접 라벨 지우기</button>
      </div>
      <div className="label-table">
        <table className="rec-table">
          <thead><tr><th>#</th>{l.features.map((f) => <th key={f}>{f}</th>)}{l.labelers.map((w) => <th key={w}>{w}</th>)}<th>나 (직접)</th></tr></thead>
          <tbody>{rows.map((r) => {
            const d = new Set(l.labelers.map((w) => r.labels[w])).size > 1;
            return (
              <tr key={r.i} className={d ? 'diff' : ''}><td>{r.i + 1}</td>{r.x.map((v, j) => <td key={j}>{v}</td>)}{l.labelers.map((w) => <td key={w}>{l.classes[r.labels[w]]}</td>)}
                <td><select value={handLabels.get(r.i) ?? ''} onChange={(e) => { if (e.target.value === '') handLabels.delete(r.i); else handLabels.set(r.i, Number(e.target.value)); force((k) => k + 1); }}>
                  <option value="">-</option>{l.classes.map((c, k) => <option key={c} value={k}>{c}</option>)}</select></td></tr>
            );
          })}</tbody>
        </table>
      </div>
      <p className="small">무게·당도·지름을 보고 직접 라벨을 골라 보세요. 그다음 일치도 블록에서 '나 (직접)'을 고르면 내 라벨과 다른 사람의 일치도를 잴 수 있어요.</p>
    </div>
  );
}

export function AgreementView({ g }: { g: NonNullable<R['agreement']> }) {
  return (
    <div>
      <h4>{g.a}와 {g.b}의 일치도 <span className="small">({g.n}줄)</span></h4>
      <div className="tiles4">
        <div className="tile"><span className="muted">같은 라벨 비율</span><b>{pct(g.agreement)}</b></div>
        <div className="tile"><span className="muted">코헨 카파</span><b>{g.kappa.toFixed(2)}</b></div>
        {g.accuracyA !== undefined && <div className="tile"><span className="muted">{g.a} 정확도</span><b>{pct(g.accuracyA)}</b></div>}
        {g.accuracyB !== undefined && <div className="tile"><span className="muted">{g.b} 정확도</span><b>{pct(g.accuracyB)}</b></div>}
      </div>
      <table className="rec-table conf-small"><thead><tr><th>{g.a} ↓ / {g.b} →</th>{g.classes.map((c) => <th key={c}>{c}</th>)}</tr></thead>
        <tbody>{g.confusion.map((row, i) => <tr key={i}><th>{g.classes[i]}</th>{row.map((v, j) => <td key={j} className={i === j ? 'same' : v ? 'off' : ''}>{v}</td>)}</tr>)}</tbody></table>
      <p className="small">카파는 우연히 맞을 만큼을 빼고 잰 일치도예요. 0.8 이상 매우 좋음, 0.6~0.8 좋음, 0.4 아래면 라벨 기준을 다시 맞춰야 해요.</p>
    </div>
  );
}

// ---------- 정제 ----------
export function IssuesView({ i }: { i: NonNullable<R['issues']> }) {
  const items: [string, number][] = [['완전히 같은 줄(중복)', i.duplicates], ...i.missing.filter((q) => q.count).map((q) => [`빈칸: ${q.feature}`, q.count] as [string, number]), ...i.suspiciousSmall.filter((q) => q.count).map((q) => [`단위 의심: ${q.feature} (보통 ${q.median}인데 아주 작은 값)`, q.count] as [string, number]), ...i.unknownLabels.filter((q) => q.count).map((q) => [`클래스에 없는 라벨: '${q.label}'`, q.count] as [string, number])];
  return (
    <div>
      <h4>데이터 문제 찾기 <span className="small">(지금 {i.rows}줄)</span></h4>
      {i.total === 0 ? <p className="ok">✔ 찾은 문제가 없어요.</p> : (
        <table className="rec-table"><tbody>{items.map(([k, v]) => <tr key={k}><td>{k}</td><td><b className="bad">{v}</b></td></tr>)}</tbody></table>
      )}
      {i.fixes && i.fixes.length > 0 && <p className="small">고친 라벨: {i.fixes.map((f) => `'${f.from}' → ${f.to} (${f.count})`).join(', ')}</p>}
    </div>
  );
}

export function DataCardView({ d }: { d: NonNullable<R['dataCard']> }) {
  return (
    <div className="plan-card">
      <div className="plan-head">🗂 데이터 카드</div>
      <dl><dt>목적</dt><dd>{d.purpose}</dd><dt>출처</dt><dd>{d.source}</dd><dt>라벨링</dt><dd>{d.labeling}</dd><dt>한계</dt><dd>{d.limits}</dd></dl>
    </div>
  );
}

// ---------- 능동 학습 ----------
const SNAME: Record<string, string> = { uncertain: '헷갈리는 것부터', random: '무작위' };
export function AlCurveView({ c }: { c: NonNullable<R['alCurves']> }) {
  const all = Object.values(c).flat();
  const W = 360, H = 170, xmax = Math.max(...all.map((p) => p.labels)), ymin = Math.min(0.5, ...all.map((p) => p.accuracy));
  const sx = (v: number) => 34 + (v / xmax) * (W - 44), sy = (v: number) => H - 20 - ((v - ymin) / (1 - ymin)) * (H - 30);
  const col: Record<string, string> = { uncertain: '#dc2626', random: '#2563eb' };
  return (
    <figure className="line-chart">
      <h4>학습 곡선 <span className="small">(라벨 수 대 시험 정확도)</span></h4>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%">
        {[ymin, (ymin + 1) / 2, 1].map((v) => <g key={v}><line x1={34} x2={W - 10} y1={sy(v)} y2={sy(v)} stroke="#eee" /><text x={2} y={sy(v) + 3} fontSize={9} fill="#888">{(v * 100).toFixed(0)}%</text></g>)}
        {Object.entries(c).map(([k, pts]) => <polyline key={k} fill="none" stroke={col[k] ?? '#333'} strokeWidth={2} points={pts.map((p) => `${sx(p.labels)},${sy(p.accuracy)}`).join(' ')} />)}
        <text x={W / 2} y={H - 3} fontSize={9} fill="#888" textAnchor="middle">라벨 붙인 개수</text>
      </svg>
      <figcaption className="small">{Object.entries(c).map(([k, pts]) => <span key={k} style={{ color: col[k], marginRight: 10 }}>● {SNAME[k] ?? k} (마지막 {pct(pts[pts.length - 1].accuracy)})</span>)}{Object.keys(c).length < 2 && ' · 다른 전략으로도 실행하면 겹쳐 그려요'}</figcaption>
    </figure>
  );
}

export function AlQueriesView({ q }: { q: NonNullable<R['alQueries']> }) {
  const xs = q.x.map((p) => p[0]), ys = q.x.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const W = 360, H = 240, sx = (v: number) => 10 + ((v - x0) / (x1 - x0 || 1)) * (W - 20), sy = (v: number) => H - 10 - ((v - y0) / (y1 - y0 || 1)) * (H - 20);
  const round = new Map<number, number>();
  q.queries.forEach((list, r) => list.forEach((i) => round.set(i, r + 1)));
  const start = new Set(q.start);
  const n = q.queries.length;
  return (
    <div>
      <h4>라벨을 붙인 점 <span className="small">(진할수록 나중에 고른 점, 테두리 = 처음 {q.start.length}개)</span></h4>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ background: '#fafafa', borderRadius: 8 }}>
        {q.x.map((p, i) => !round.has(i) && !start.has(i) && <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={2} fill="#cbd5e1" />)}
        {q.x.map((p, i) => (round.has(i) || start.has(i)) && <circle key={`l${i}`} cx={sx(p[0])} cy={sy(p[1])} r={4.5} fill={q.y[i] ? '#dc2626' : '#2563eb'} opacity={start.has(i) ? 1 : 0.35 + 0.65 * (round.get(i)! / n)} stroke={start.has(i) ? '#111' : 'none'} />)}
      </svg>
      <p className="small">회색 = 아직 라벨 없는 점. 헷갈리는 것부터 고르면 두 반달이 맞닿는 경계 근처 점을 주로 골라요.</p>
    </div>
  );
}
