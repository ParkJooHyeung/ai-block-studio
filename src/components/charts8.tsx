/** 9단원 프로젝트: 문제 정의 카드, 정밀도·재현율, 회귀 오차, 교차검증, 결과 표, 보고서, 데모 화면, 그림판·필터 */
import { useEffect, useRef, useState } from 'react';
import type { ResultState } from '../runner/runner';
import { demoStore, drawStore, defaultDrawing, type DemoState, type PlanCard, type RecordRow, type Units9Result } from '../runner/units9';

const METRIC_NAME: Record<string, string> = { recall: '재현율', precision: '정밀도', f1: 'F1', accuracy: '정확도', mae: '평균 절대 오차' };
const lowerBetter = (m: string) => m === 'mae';
const fmt = (m: string, v: number) => (m === 'mae' ? v.toFixed(2) : m === 'f1' ? v.toFixed(2) : `${(v * 100).toFixed(1)}%`);
const fmtTarget = (m: string, v: number) => (m === 'mae' || m === 'f1' ? String(v) : `${(v * 100).toFixed(0)}%`);
const met = (p: PlanCard) => p.value === undefined ? undefined : lowerBetter(p.metric) ? p.value <= p.target : p.value >= p.target;

export function PlanCardView({ p }: { p: PlanCard }) {
  const ok = met(p);
  return (
    <div className="plan-card">
      <div className="plan-head">📋 문제 정의 카드</div>
      <dl>
        <dt>문제</dt><dd>{p.problem}</dd>
        <dt>쓰는 사람</dt><dd>{p.user}</dd>
        <dt>평가 기준</dt><dd>{METRIC_NAME[p.metric] ?? p.metric} {lowerBetter(p.metric) ? '≤' : '≥'} {fmtTarget(p.metric, p.target)}</dd>
        <dt>지금</dt><dd>{p.value === undefined ? <span className="muted">평가 블록을 실행하면 채워져요</span> : <b className={ok ? 'ok' : 'bad'}>{fmt(p.metric, p.value)} {ok ? '✔ 목표 달성' : '✗ 아직'}</b>}</dd>
      </dl>
    </div>
  );
}

export function PRFView({ m }: { m: NonNullable<Units9Result['metricsPRF']> }) {
  return (
    <div>
      <h4>정밀도·재현율·F1 <span className="small">(양성 = {m.positive})</span></h4>
      <div className="prf-grid">
        <div className="prf-cell tp">진짜 {m.positive}<br />맞게 찾음 <b>{m.tp}</b></div>
        <div className="prf-cell fn">진짜 {m.positive}<br />놓침 <b>{m.fn}</b></div>
        <div className="prf-cell fp">아닌데<br />{m.positive}라고 함 <b>{m.fp}</b></div>
        <div className="prf-cell tn">아닌 것을<br />아니라고 함 <b>{m.tn}</b></div>
      </div>
      <div className="rate-bars">
        {([['정밀도', m.precision, `${m.positive}라고 한 것 중 진짜 비율`], ['재현율', m.recall, `진짜 ${m.positive} 중 찾아낸 비율`], ['F1', m.f1, '정밀도와 재현율의 조화 평균'], ['정확도', m.accuracy, '전체 중 맞힌 비율']] as const).map(([k, v, t]) => (
          <div key={k} className="rate-row wide" title={t}><span>{k}</span><div className="rate-track"><div style={{ width: `${v * 100}%`, background: '#2563eb' }} /></div><b>{k === 'F1' ? v.toFixed(2) : `${(v * 100).toFixed(1)}%`}</b></div>
        ))}
      </div>
    </div>
  );
}

export function RegressionView({ r }: { r: NonNullable<Units9Result['regression']> }) {
  const mx = Math.max(...r.rows.map((x) => x.rmse), 1);
  return (
    <div>
      <h4>회귀 오차 <span className="small">(작을수록 좋아요)</span></h4>
      <table className="rec-table"><thead><tr><th>모델</th><th>평균 절대 오차</th><th>RMSE</th><th /></tr></thead>
        <tbody>{r.rows.map((x) => <tr key={x.name}><td>{x.name}</td><td><b>{x.mae.toFixed(2)}</b></td><td>{x.rmse.toFixed(2)}</td><td style={{ width: '40%' }}><div className="rate-track"><div style={{ width: `${(x.mae / mx) * 100}%`, background: '#d97706' }} /></div></td></tr>)}</tbody>
      </table>
    </div>
  );
}

export function CvView({ c }: { c: NonNullable<Units9Result['cv']> }) {
  return (
    <div>
      <h4>{c.folds}겹 교차검증 <span className="small">({c.model})</span></h4>
      <div className="cv-folds">
        {c.scores.map((v, i) => (
          <div key={i} className="cv-fold"><div className="rate-track tall"><div style={{ height: `${Math.max(0, v) * 100}%` }} /></div><span className="small">{i + 1}겹</span><span className="small">{(v * 100).toFixed(0)}%</span></div>
        ))}
      </div>
      <p className="small">평균 <b>{(c.mean * 100).toFixed(1)}%</b> · 흔들림(표준편차) {(c.std * 100).toFixed(1)}%p — 조각마다 시험 문제가 달라서 점수가 흔들려요.</p>
    </div>
  );
}

export function RecordsView({ rows }: { rows: RecordRow[] }) {
  return (
    <div>
      <h4>결과 표 <span className="small">(평균이 높은 순서)</span></h4>
      <table className="rec-table">
        <thead><tr><th>#</th><th>실험</th><th>평균</th><th>± 흔들림</th><th>시험 수</th></tr></thead>
        <tbody>{rows.map((x, i) => (
          <tr key={x.name} className={i === 0 ? 'best' : ''}><td>{i + 1}</td><td>{x.name}</td><td><b>{(x.mean * 100).toFixed(1)}%</b></td><td>{(x.std * 100).toFixed(1)}%p</td><td>{x.runs}</td></tr>
        ))}</tbody>
      </table>
    </div>
  );
}

function esc(s: string) { return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]!)); }
export function buildReport(r: ResultState & Units9Result, code?: string) {
  const parts: string[] = [];
  const dc = (r as { dataCard?: { purpose: string; source: string; labeling: string; limits: string } }).dataCard;
  if (dc) parts.push(`<h2>데이터 카드</h2><table><tr><th>목적</th><td>${esc(dc.purpose)}</td></tr><tr><th>출처</th><td>${esc(dc.source)}</td></tr><tr><th>라벨링</th><td>${esc(dc.labeling)}</td></tr><tr><th>한계</th><td>${esc(dc.limits)}</td></tr></table>`);
  const p = r.plan;
  if (p) parts.push(`<h2>1. 문제 정의</h2><table><tr><th>문제</th><td>${esc(p.problem)}</td></tr><tr><th>쓰는 사람</th><td>${esc(p.user)}</td></tr><tr><th>평가 기준</th><td>${METRIC_NAME[p.metric] ?? p.metric} ${lowerBetter(p.metric) ? '≤' : '≥'} ${fmtTarget(p.metric, p.target)}</td></tr><tr><th>결과</th><td>${p.value === undefined ? '-' : `${fmt(p.metric, p.value)} ${met(p) ? '(목표 달성)' : '(목표 미달)'}`}</td></tr></table>`);
  const ev: string[] = [];
  if (r.accuracy?.value !== undefined) ev.push(`<p>${r.accuracy.on} 데이터 정확도: <b>${(r.accuracy.value * 100).toFixed(1)}%</b></p>`);
  if (r.metricsPRF) { const m = r.metricsPRF; ev.push(`<p>양성 = ${esc(m.positive)} · 정밀도 ${(m.precision * 100).toFixed(1)}% · 재현율 ${(m.recall * 100).toFixed(1)}% · F1 ${m.f1.toFixed(2)} (맞게 찾음 ${m.tp}, 놓침 ${m.fn}, 잘못 경보 ${m.fp})</p>`); }
  if (r.regression) ev.push(`<table><tr><th>모델</th><th>MAE</th><th>RMSE</th></tr>${r.regression.rows.map((x) => `<tr><td>${esc(x.name)}</td><td>${x.mae.toFixed(2)}</td><td>${x.rmse.toFixed(2)}</td></tr>`).join('')}</table>`);
  if (r.importance) ev.push(`<p>특징 중요도: ${r.importance.features.slice().sort((a, b) => b.importance - a.importance).map((f) => `${esc(f.name)} ${f.importance.toFixed(3)}`).join(', ')}</p>`);
  if (ev.length) parts.push(`<h2>2. 평가</h2>${ev.join('')}`);
  if (r.records?.length) parts.push(`<h2>3. 실험 결과 표</h2><table><tr><th>실험</th><th>평균</th><th>흔들림</th><th>시험 수</th></tr>${r.records.map((x) => `<tr><td>${esc(x.name)}</td><td>${(x.mean * 100).toFixed(1)}%</td><td>${(x.std * 100).toFixed(1)}%p</td><td>${x.runs}</td></tr>`).join('')}</table>`);
  if (r.demo?.note) parts.push(`<h2>쓰는 사람에게 알릴 점</h2><p class="note">${esc(r.demo.note)}</p>`);
  if (code) parts.push(`<h2>블록 흐름 (코드)</h2><pre>${esc(code)}</pre>`);
  const title = p?.problem ?? 'AI 프로젝트 보고서';
  return `<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>${esc(title)}</title><style>body{font-family:system-ui,sans-serif;max-width:760px;margin:32px auto;padding:0 16px;color:#1e293b;line-height:1.6}h1{font-size:24px}h2{font-size:18px;border-bottom:2px solid #e2e8f0;padding-bottom:4px;margin-top:28px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #cbd5e1;padding:6px 8px;text-align:left}th{background:#f1f5f9;width:140px}pre{background:#f8fafc;padding:12px;border-radius:6px;font-size:12px;white-space:pre-wrap}.note{background:#fef3c7;padding:10px;border-radius:6px}</style></head><body><h1>${esc(title)}</h1><p style="color:#64748b">AI 블록 스튜디오에서 만든 보고서 · ${new Date().toLocaleDateString('ko-KR')}</p>${parts.join('')}</body></html>`;
}

export function ReportView({ r, code }: { r: ResultState & Units9Result; code?: string }) {
  const rep = r.report!;
  const html = buildReport(r, code);
  const download = () => {
    const url = URL.createObjectURL(new Blob([html], { type: 'text/html' }));
    const a = document.createElement('a');
    a.href = url; a.download = `${rep.name.slice(0, 30) || '보고서'}.html`; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  const pdf = () => {
    const w = window.open('', '_blank');
    if (!w) return;
    w.document.write(html); w.document.close(); w.focus();
    setTimeout(() => w.print(), 300);
  };
  return (
    <div className="report-box">
      <h4>📄 보고서</h4>
      <p className="small">문제 정의 카드, 평가, 결과 표, 안내 문구, 블록 코드를 한 파일로 묶었어요.</p>
      <div className="row-gap">
        <button className={`btn small ${rep.format === 'html' ? 'primary' : ''}`} onClick={download}>HTML 내려받기</button>
        <button className={`btn small ${rep.format === 'pdf' ? 'primary' : ''}`} onClick={pdf}>PDF로 저장 (인쇄 창)</button>
      </div>
      <iframe className="report-preview" title="보고서 미리 보기" srcDoc={html} />
    </div>
  );
}

/** 발표용 데모 화면: 작업대를 덮고 입력 칸과 예측만 */
export function DemoLauncher({ d }: { d: DemoState }) {
  const [open, setOpen] = useState(true);
  useEffect(() => setOpen(true), [d]);
  return (
    <>
      <button className="btn primary" onClick={() => setOpen(true)}>🎤 데모 화면 열기</button>
      {open && <DemoOverlay d={d} onClose={() => setOpen(false)} />}
    </>
  );
}
function DemoOverlay({ d, onClose }: { d: DemoState; onClose(): void }) {
  const [x, setX] = useState<number[]>(d.defaults);
  const [out, setOut] = useState<string>('');
  const [probs, setProbs] = useState<number[]>();
  useEffect(() => {
    let live = true;
    const m = demoStore.model;
    if (!m) return;
    void m.predict(x).then((p) => {
      if (!live) return;
      if (d.task === 'regression') setOut(Number(p.value).toFixed(1));
      else setOut(d.classNames?.[Math.round(Number(p.value))] ?? String(p.value));
      setProbs(p.probs);
    }).catch(() => setOut('?'));
    return () => { live = false; };
  }, [x, d]);
  return (
    <div className="demo-overlay" role="dialog" aria-label="데모 화면">
      <div className="demo-card">
        <button className="btn small demo-close" onClick={onClose}>✕ 닫기</button>
        <h2>{d.title}</h2>
        {d.plan && <p className="muted">쓰는 사람: {d.plan.user}</p>}
        <div className="demo-inputs">
          {d.features.map((f, j) => {
            const [lo, hi] = d.ranges[j];
            const step = hi - lo > 20 ? 1 : (hi - lo) / 100 || 0.1;
            return (
              <label key={f}><span>{f}</span>
                <input type="range" min={lo} max={hi} step={step} value={x[j]} onChange={(e) => setX(x.map((v, q) => (q === j ? Number(e.target.value) : v)))} />
                <input type="number" value={Number(x[j].toFixed(2))} step={step} onChange={(e) => setX(x.map((v, q) => (q === j ? Number(e.target.value) : v)))} />
              </label>
            );
          })}
        </div>
        <div className="demo-out">AI 예측: <b>{out}</b>{probs && d.classNames && <span className="small"> ({d.classNames.map((c, i) => `${c} ${((probs[i] ?? 0) * 100).toFixed(0)}%`).join(' · ')})</span>}</div>
        {d.normalized && <p className="small">※ 표준화한 데이터로 학습해서 입력 칸이 표준화된 값이에요.</p>}
        {d.note && <p className="demo-note">⚠ {d.note}</p>}
      </div>
    </div>
  );
}

/** 28×28 그림판 */
export function DrawPad() {
  const ref = useRef<HTMLCanvasElement>(null);
  const [img, setImg] = useState<number[]>(() => drawStore.image ?? defaultDrawing());
  const down = useRef(false);
  useEffect(() => {
    const c = ref.current?.getContext('2d');
    if (!c) return;
    const im = c.createImageData(28, 28);
    img.forEach((v, i) => { const g = 255 - Math.round(v * 255); im.data.set([g, g, g, 255], i * 4); });
    c.putImageData(im, 0, 0);
  }, [img]);
  const paint = (e: React.PointerEvent) => {
    if (!down.current) return;
    const r = ref.current!.getBoundingClientRect();
    const cx = ((e.clientX - r.left) / r.width) * 28, cy = ((e.clientY - r.top) / r.height) * 28;
    const next = img.slice();
    for (let y = 0; y < 28; y++) for (let x0 = 0; x0 < 28; x0++) {
      const d = Math.hypot(x0 + 0.5 - cx, y + 0.5 - cy);
      if (d < 1.6) next[y * 28 + x0] = Math.max(next[y * 28 + x0], d < 0.9 ? 1 : 0.6);
    }
    drawStore.image = next;
    setImg(next);
  };
  return (
    <div className="draw-pad">
      <h4>그림판 (28×28)</h4>
      <canvas ref={ref} width={28} height={28} onPointerDown={(e) => { down.current = true; paint(e); }} onPointerMove={paint} onPointerUp={() => (down.current = false)} onPointerLeave={() => (down.current = false)} />
      <div className="row-gap">
        <button className="btn small" onClick={() => { const z = new Array(784).fill(0); drawStore.image = z; setImg(z); }}>지우기</button>
        <button className="btn small" onClick={() => { const z = defaultDrawing(); drawStore.image = z; setImg(z); }}>예시 7</button>
      </div>
      <p className="small">그린 다음 ▶ 실행을 다시 누르면 필터 결과가 바뀌어요.</p>
    </div>
  );
}

export function FilterView({ f }: { f: NonNullable<Units9Result['filter']> }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const o = f.size - 2;
  useEffect(() => {
    const c = ref.current?.getContext('2d');
    if (!c) return;
    const mx = Math.max(1e-6, ...f.out.map(Math.abs));
    const im = c.createImageData(o, o);
    f.out.forEach((v, i) => {
      const s = Math.min(1, Math.abs(v) / mx);
      const col = v >= 0 ? [255, 255 - s * 220, 255 - s * 220] : [255 - s * 220, 255 - s * 160, 255];
      im.data.set([...col, 255], i * 4);
    });
    c.putImageData(im, 0, 0);
  }, [f, o]);
  const sum = f.w.reduce((a, b) => a + b, 0);
  return (
    <div>
      <h4>필터 결과 <span className="small">(채움 없이 {o}×{o}, 빨강 = 양수, 파랑 = 음수)</span></h4>
      <div className="filter-row">
        <div className="kernel">{f.w.map((v, i) => <span key={i} style={{ background: v > 0 ? `rgba(220,38,38,${Math.min(1, v / 5) * 0.7})` : v < 0 ? `rgba(37,99,235,${Math.min(1, -v / 5) * 0.7})` : '#fff' }}>{v}</span>)}</div>
        <span>⊛</span>
        <canvas ref={ref} width={o} height={o} className="filter-out" />
      </div>
      <p className="small">필터 숫자 합 {sum}{sum === 0 ? ' (합이 0이면 평평한 곳은 0, 경계에서만 값이 커요)' : ''}</p>
    </div>
  );
}
