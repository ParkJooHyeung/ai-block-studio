/** 엔진 v0.5 결과 그림: 낱말 지도, 낱말 계산, 어텐션 지도, 헤드별 어텐션, 토큰, 크기-손실, 생성 점, 디퓨전 단계, 에폭 시간 */
import { useMemo, useState } from 'react';
import type { ModernResult } from '../runner/modern';
import { forwardNoise } from '../runner/modern';

const W = 420, H = 320;

function bounds(pts: number[][]) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of pts) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (!Number.isFinite(x0)) return { x0: -1, x1: 1, y0: -1, y1: 1 };
  const px = (x1 - x0) * 0.08 || 1, py = (y1 - y0) * 0.08 || 1;
  return { x0: x0 - px, x1: x1 + px, y0: y0 - py, y1: y1 + py };
}

/** 0~1 값을 흰색→파랑으로 */
const heat = (v: number) => `rgba(58, 111, 216, ${Math.max(0, Math.min(1, v)).toFixed(3)})`;

export function EmbeddingMap({ e }: { e: NonNullable<ModernResult['embedding']> }) {
  const pts = e.points.slice().sort((a, b) => b.count - a.count).slice(0, 80);
  const b = bounds(pts.map((p) => [p.x, p.y]));
  const sx = (x: number) => ((x - b.x0) / (b.x1 - b.x0)) * W;
  const sy = (y: number) => H - ((y - b.y0) / (b.y1 - b.y0)) * H;
  const hl = new Set(e.highlight ?? []);
  const maxC = Math.max(...pts.map((p) => p.count), 1);
  // 겹치는 이름은 빼고 (강조한 낱말과 많이 나온 낱말 먼저)
  const placed: { x: number; y: number; w: number }[] = [];
  const showLabel = new Set<string>();
  for (const p of [...pts].sort((x, y) => Number(hl.has(y.word)) - Number(hl.has(x.word)) || y.count - x.count)) {
    const x = sx(p.x) + 6, y = sy(p.y), w = p.word.length * 10;
    if (hl.has(p.word) || !placed.some((q) => Math.abs(q.y - y) < 12 && x < q.x + q.w && q.x < x + w)) { placed.push({ x, y, w }); showLabel.add(p.word); }
  }
  return (
    <figure>
      <figcaption>낱말 지도 <span className="muted small">(자주 나온 {pts.length}개, 가까울수록 비슷하게 쓰인 낱말)</span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg" role="img" aria-label="낱말 지도">
        {pts.map((p) => (
          <g key={p.word} transform={`translate(${sx(p.x)},${sy(p.y)})`}>
            <circle r={2 + 5 * Math.sqrt(p.count / maxC)} fill={hl.has(p.word) ? '#e1782a' : '#3a6fd8'} opacity={hl.size && !hl.has(p.word) ? 0.35 : 0.75} />
            {showLabel.has(p.word) && <text x={6} y={4} fontSize={hl.has(p.word) ? 12 : 10} fontWeight={hl.has(p.word) ? 700 : 400} fill={hl.size && !hl.has(p.word) ? '#999' : '#222'}>{p.word}</text>}
            <title>{`${p.word} (${p.count}번)`}</title>
          </g>
        ))}
      </svg>
    </figure>
  );
}

export function WordResults({ list }: { list: NonNullable<ModernResult['wordResults']> }) {
  return (
    <figure>
      <figcaption>낱말 계산 결과</figcaption>
      <div className="word-results">
        {list.map((r, i) => (
          <div key={i} className="word-card">
            <b>{r.kind === 'similar' ? `‘${r.query}’와 비슷한 낱말` : r.kind === 'pair' ? `비슷한 정도: ${r.query}` : r.query}</b>
            {r.kind === 'pair'
              ? <div className="sim-bar"><span style={{ width: `${Math.max(0, r.items[0].score) * 100}%` }} /><em>{r.items[0].score.toFixed(2)}</em></div>
              : <ol>{r.items.map((x) => <li key={x.word}>{x.word} <span className="muted small">{x.score.toFixed(2)}</span></li>)}</ol>}
          </div>
        ))}
      </div>
      <p className="muted small">비슷한 정도는 두 벡터 사이 각도의 코사인이에요. 1에 가까울수록 같은 방향이에요.</p>
    </figure>
  );
}

export function WordCounts({ list }: { list: { word: string; count: number }[] }) {
  const max = Math.max(...list.map((x) => x.count), 1);
  return (
    <figure>
      <figcaption>낱말 사전 <span className="muted small">(많이 나온 순)</span></figcaption>
      <div className="word-counts">{list.map((x) => <span key={x.word} style={{ fontSize: 11 + 8 * (x.count / max) }}>{x.word}<sub>{x.count}</sub></span>)}</div>
    </figure>
  );
}

export function PairsPreview({ p }: { p: NonNullable<ModernResult['pairsPreview']> }) {
  return (
    <figure>
      <figcaption>바꾸기 쌍 {p.total}개 중 일부</figcaption>
      <table className="pairs-table"><thead><tr><th>입력</th><th /><th>정답</th></tr></thead>
        <tbody>{p.src.map((s, i) => <tr key={i}><td>{s}</td><td>→</td><td><code>{p.tgt[i]}</code></td></tr>)}</tbody></table>
    </figure>
  );
}

export function AttentionMap({ a, translations }: { a?: ModernResult['attention']; translations?: ModernResult['translations'] }) {
  const cell = 18;
  return (
    <figure>
      <figcaption>어텐션 지도 <span className="muted small">(출력 글자 하나를 쓸 때 입력의 어디를 봤나)</span></figcaption>
      {translations && translations.length > 0 && <ul className="gen">{translations.map((t, i) => <li key={i}>{t.input} → <b>{t.output}</b></li>)}</ul>}
      {a && (
        <div className="attn-wrap">
          <svg width={40 + a.input.length * cell} height={30 + a.output.length * cell} role="img" aria-label="어텐션 지도">
            {a.input.map((c, j) => <text key={j} x={40 + j * cell + cell / 2} y={20} fontSize={11} textAnchor="middle">{c === ' ' ? '␣' : c}</text>)}
            {a.output.map((c, i) => (
              <g key={i}>
                <text x={30} y={30 + i * cell + 13} fontSize={11} textAnchor="end">{c}</text>
                {a.weights[i]?.map((v, j) => <rect key={j} x={40 + j * cell} y={30 + i * cell} width={cell - 1} height={cell - 1} fill={heat(v)} stroke="#eee"><title>{`${c} ← ${a.input[j]}: ${v.toFixed(2)}`}</title></rect>)}
              </g>
            ))}
          </svg>
          <p className="muted small">가로 = 입력 글자, 세로 = 모델이 쓴 글자. 진할수록 그 입력을 많이 봤어요. 대각선 모양이 보이면 순서를 맞춰 옮기고 있다는 뜻이에요.</p>
        </div>
      )}
      {!a && translations?.length ? <p className="muted small">어텐션을 끈 모델이라 지도가 없어요.</p> : null}
    </figure>
  );
}

export function HeadsView({ h }: { h: NonNullable<ModernResult['heads']> }) {
  const [layer, setLayer] = useState(0);
  const L = h.attention.length;
  const heads = h.attention[Math.min(layer, L - 1)] ?? [];
  const n = Math.min(h.tokens.length, heads[0]?.length ?? 0);
  const cell = Math.max(10, Math.min(18, Math.floor(260 / Math.max(n, 1))));
  return (
    <figure>
      <figcaption>헤드별 어텐션 {L > 1 && (
        <span className="seg">{h.attention.map((_, i) => <button key={i} className={i === layer ? 'on' : ''} onClick={() => setLayer(i)}>{i + 1}층</button>)}</span>
      )}</figcaption>
      <div className="heads">
        {heads.map((m, k) => (
          <div key={k}>
            <div className="muted small">헤드 {k + 1}</div>
            <svg width={30 + n * cell} height={22 + n * cell}>
              {h.tokens.slice(0, n).map((t, j) => <text key={j} x={30 + j * cell + cell / 2} y={14} fontSize={10} textAnchor="middle">{t === ' ' ? '␣' : t}</text>)}
              {h.tokens.slice(0, n).map((t, i) => (
                <g key={i}>
                  <text x={24} y={22 + i * cell + cell * 0.7} fontSize={10} textAnchor="end">{t === ' ' ? '␣' : t}</text>
                  {m[i]?.slice(0, n).map((v, j) => <rect key={j} x={30 + j * cell} y={22 + i * cell} width={cell - 1} height={cell - 1} fill={j > i ? '#f4f4f4' : heat(v)}><title>{`${t} → ${h.tokens[j]}: ${v.toFixed(2)}`}</title></rect>)}
                </g>
              ))}
            </svg>
          </div>
        ))}
      </div>
      <p className="muted small">세로 글자가 다음 글자를 맞힐 때 앞 글자(가로) 중 어디를 봤는지예요. 오른쪽 위가 빈 것은 GPT가 뒤 글자를 못 보게 가려 두었기 때문이에요. 헤드마다 보는 곳이 달라요.</p>
    </figure>
  );
}

const TOKEN_COLORS = ['#dbe7ff', '#ffe3c7', '#d7f2df', '#f6d9f2', '#fff2b3', '#d9f3f6'];
export function TokensView({ t }: { t: NonNullable<ModernResult['tokens']> }) {
  return (
    <figure>
      <figcaption>토큰으로 자른 문장</figcaption>
      <div className="tile-row">
        <div className="tile"><span className="muted">사전 크기</span><b>{t.vocabSize}</b></div>
        <div className="tile"><span className="muted">문장당 토큰</span><b>{t.avgTokens.toFixed(2)}</b><span className="muted small">글자로는 {t.avgChars.toFixed(2)}</span></div>
        <div className="tile"><span className="muted">합친 횟수</span><b>{t.merges.length}</b></div>
      </div>
      {t.samples.map((s, i) => (
        <p key={i} className="tok-line">{s.pieces.map((p, k) => p === ' ' ? <span key={k} className="tok-sp"> </span> : <span key={k} className="tok" style={{ background: TOKEN_COLORS[k % TOKEN_COLORS.length] }}>{p}</span>)}
          <span className="muted small"> {s.pieces.filter((p) => p !== ' ').length}토큰</span></p>
      ))}
      {t.merges.length > 0 && (
        <details><summary>합친 순서 보기 (처음 {Math.min(30, t.merges.length)}개)</summary>
          <ol className="merges">{t.merges.slice(0, 30).map((m, i) => <li key={i}>{m.a} + {m.b} → <b>{m.token}</b> <span className="muted small">{m.count}번</span></li>)}</ol>
        </details>
      )}
    </figure>
  );
}

export function ScalingView({ s }: { s: NonNullable<ModernResult['scaling']> }) {
  const rows = s.rows;
  const pad = 40;
  const lx = rows.map((r) => Math.log10(Math.max(1, r.params)));
  const ys = rows.flatMap((r) => [r.loss, r.valLoss ?? r.loss]);
  const x0 = Math.min(...lx, 3) - 0.1, x1 = Math.max(...lx, 4) + 0.1;
  const y0 = 0, y1 = Math.max(...ys, 1) * 1.1;
  const sx = (v: number) => pad + ((v - x0) / (x1 - x0)) * (W - pad - 10);
  const sy = (v: number) => H - pad - ((v - y0) / (y1 - y0)) * (H - pad - 10);
  const line = (k: 'loss' | 'valLoss') => rows.filter((r) => r[k] !== undefined).map((r) => `${sx(Math.log10(r.params))},${sy(r[k]!)}`).join(' ');
  return (
    <figure>
      <figcaption>크기-손실 그래프 <span className="muted small">(크기마다 {s.epochs}에폭씩 학습{s.running ? ' · 학습 중…' : ''})</span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg" role="img" aria-label="크기-손실 그래프">
        <line x1={pad} y1={H - pad} x2={W - 10} y2={H - pad} stroke="#999" />
        <line x1={pad} y1={10} x2={pad} y2={H - pad} stroke="#999" />
        {[3, 4, 5, 6].filter((v) => v >= x0 && v <= x1).map((v) => <text key={v} x={sx(v)} y={H - pad + 14} fontSize={10} textAnchor="middle">{v === 3 ? '1천' : v === 4 ? '1만' : v === 5 ? '10만' : '100만'}</text>)}
        <text x={W / 2} y={H - 6} fontSize={11} textAnchor="middle">매개변수 수 (로그 눈금)</text>
        <text x={12} y={H / 2} fontSize={11} transform={`rotate(-90 12 ${H / 2})`} textAnchor="middle">손실</text>
        <polyline points={line('loss')} fill="none" stroke="#3a6fd8" strokeWidth={2} />
        <polyline points={line('valLoss')} fill="none" stroke="#e1782a" strokeWidth={2} strokeDasharray="4 3" />
        {rows.map((r) => (
          <g key={r.dim}>
            <circle cx={sx(Math.log10(r.params))} cy={sy(r.loss)} r={4} fill="#3a6fd8" />
            <text x={sx(Math.log10(r.params))} y={sy(r.loss) - 8} fontSize={10} textAnchor="middle">차원 {r.dim}</text>
          </g>
        ))}
      </svg>
      <table className="mini"><thead><tr><th>차원</th><th>매개변수</th><th>훈련 손실</th><th>테스트 손실</th><th>시간</th></tr></thead>
        <tbody>{rows.map((r) => <tr key={r.dim}><td>{r.dim}</td><td>{r.params.toLocaleString()}</td><td>{r.loss.toFixed(3)}</td><td>{r.valLoss?.toFixed(3) ?? '-'}</td><td>{(r.ms / 1000).toFixed(1)}초</td></tr>)}</tbody></table>
      <p className="muted small">— 훈련 손실, - - 테스트 손실. 모델이 커질수록 손실이 일정한 비율로 줄어드는지 보세요.</p>
    </figure>
  );
}

function PointsSvg({ layers, label }: { layers: { pts: number[][]; color: string; r: number; op: number }[]; label: string }) {
  // 축은 진짜 데이터(첫 겹)에 맞추고 둘레를 넉넉히: 노이즈 점은 밖으로 나가도 된다
  const b = bounds(layers[0].pts.length ? layers[0].pts : layers.flatMap((l) => l.pts));
  const span = Math.max(b.x1 - b.x0, b.y1 - b.y0) * 1.5;
  const cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
  const S = 300;
  const sx = (x: number) => ((x - cx) / span + 0.5) * S;
  const sy = (y: number) => S - ((y - cy) / span + 0.5) * S;
  return (
    <svg viewBox={`0 0 ${S} ${S}`} className="chart-svg square" role="img" aria-label={label}>
      <clipPath id="pts-clip"><rect width={S} height={S} /></clipPath>
      {layers.map((l, k) => <g key={k} clipPath="url(#pts-clip)">{l.pts.slice(0, 1500).map((p, i) => <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={l.r} fill={l.color} opacity={l.op} />)}</g>)}
    </svg>
  );
}

export function SamplesView({ s }: { s: NonNullable<ModernResult['samples']> }) {
  return (
    <figure>
      <figcaption>생성 결과 <span className="muted small">(회색 = 진짜 데이터, 주황 = {s.label}이 만든 점 {s.generated.length}개)</span></figcaption>
      <PointsSvg label="생성 결과" layers={[{ pts: s.data, color: '#999', r: 1.6, op: 0.45 }, { pts: s.generated, color: '#e1782a', r: 2, op: 0.75 }]} />
    </figure>
  );
}

export function DiffusionView({ d }: { d: NonNullable<ModernResult['diffusion']> }) {
  const [mode, setMode] = useState<'forward' | 'reverse'>(d.trajectory?.length ? 'reverse' : 'forward');
  const frames = d.trajectory ?? [];
  const [k, setK] = useState(d.trajectory?.length ? d.trajectory.length - 1 : 0);
  const max = mode === 'forward' ? d.T : Math.max(0, frames.length - 1);
  const idx = Math.min(k, max);
  const pts = useMemo(() => (mode === 'forward' ? forwardNoise(d.data.slice(0, 600), d.T, idx) : frames[idx] ?? []), [mode, idx, d, frames]);
  const label = mode === 'forward' ? `노이즈 더하기 ${idx}/${d.T}단계` : d.flow ? `흐름 따라 ${idx}/${max}걸음${idx === max ? ' (완성)' : ''}` : `되돌리기 ${idx}/${max}단계${idx === max ? ' (완성)' : ''}`;
  return (
    <figure>
      <figcaption>단계별 점 보기
        <span className="seg">
          <button className={mode === 'forward' ? 'on' : ''} onClick={() => { setMode('forward'); setK(0); }}>노이즈 더하기</button>
          <button className={mode === 'reverse' ? 'on' : ''} disabled={!frames.length} onClick={() => { setMode('reverse'); setK(frames.length - 1); }} title={frames.length ? '' : "'한 단계씩 되돌려' 블록을 실행하면 볼 수 있어요"}>되돌리기</button>
        </span>
      </figcaption>
      <PointsSvg label={label} layers={[{ pts: d.data, color: '#ccc', r: 1.4, op: 0.5 }, { pts, color: mode === 'forward' ? '#3a6fd8' : '#e1782a', r: 1.8, op: 0.7 }]} />
      <label className="slider">{label}
        <input type="range" min={0} max={max} value={idx} onChange={(e) => setK(Number(e.target.value))} aria-label="단계" />
      </label>
      <p className="muted small">{mode === 'forward' ? '단계가 갈수록 원래 모양(회색)이 노이즈에 묻혀 사라져요. 모델은 이 과정을 거꾸로 하는 법을 배워요.' : '완전한 노이즈에서 시작해, 모델이 예측한 노이즈를 한 단계씩 빼면 모양이 되살아나요.'}</p>
    </figure>
  );
}

export function TimingView({ t }: { t: NonNullable<ModernResult['timing']> }) {
  const max = Math.max(...t.rows.map((r) => r.ms), 1);
  const avg = t.rows.reduce((s, r) => s + r.ms, 0) / Math.max(1, t.rows.length);
  return (
    <figure>
      <figcaption>에폭당 걸린 시간 <span className="muted small">(계산 장치: {t.backend === 'cpu' ? 'CPU' : t.backend === 'webgl' ? 'GPU (WebGL)' : t.backend ?? '-'})</span></figcaption>
      <div className="bars">{t.rows.map((r) => (
        <div key={r.epoch} className="bar-row"><span>{r.epoch}에폭</span><div><i style={{ width: `${(r.ms / max) * 100}%` }} /></div><em>{(r.ms / 1000).toFixed(2)}초</em></div>
      ))}</div>
      <p className="small">평균 <b>{(avg / 1000).toFixed(2)}초</b>. 계산 장치를 바꿔 다시 실행해 비교해 보세요.</p>
    </figure>
  );
}

// ================= v0.6 묶음 B =================
import { Gray } from './charts3';
const CLASS_COLORS = ['#3a6fd8', '#e1782a', '#2f9e64', '#b8458f', '#7a5c2e', '#d64545', '#1aa3b8', '#c9a100', '#6b6bd6', '#555'];
import { autoPick, prefBridge, type PreferencePair } from '../runner/modern';

/** 그림 위에 패치 격자와 (있으면) 칸별 색을 겹쳐 그린다 */
function GridImage({ image, w, h, rows, cols, heat: vals, scale = 6 }: { image: number[]; w: number; h: number; rows: number; cols: number; heat?: number[]; scale?: number }) {
  const max = vals ? Math.max(...vals, 1e-9) : 1;
  return (
    <div className="grid-img" style={{ width: w * scale, height: h * scale }}>
      <Gray data={image} w={w} h={h} scale={scale} />
      <svg width={w * scale} height={h * scale} className="grid-over">
        {vals && vals.map((v, i) => <rect key={i} x={(i % cols) * (w / cols) * scale} y={Math.floor(i / cols) * (h / rows) * scale} width={(w / cols) * scale} height={(h / rows) * scale} fill={`rgba(225,120,42,${(0.75 * v / max).toFixed(3)})`} />)}
        {Array.from({ length: cols - 1 }, (_, i) => <line key={`c${i}`} x1={((i + 1) * w * scale) / cols} y1={0} x2={((i + 1) * w * scale) / cols} y2={h * scale} stroke="#3a6fd8" strokeWidth={1.5} />)}
        {Array.from({ length: rows - 1 }, (_, i) => <line key={`r${i}`} x1={0} y1={((i + 1) * h * scale) / rows} x2={w * scale} y2={((i + 1) * h * scale) / rows} stroke="#3a6fd8" strokeWidth={1.5} />)}
      </svg>
    </div>
  );
}

export function PatchesView({ p }: { p: NonNullable<ModernResult['patches']> }) {
  const cols = Math.floor(p.w / p.patch), rows = Math.floor(p.h / p.patch);
  return (
    <figure>
      <figcaption>패치로 자른 모습 <span className="muted small">({p.patch}×{p.patch} 패치 {rows * cols}개 = 낱말 {rows * cols}개짜리 문장)</span></figcaption>
      <GridImage image={p.image} w={p.w} h={p.h} rows={rows} cols={cols} />
      <p className="muted small">ViT는 패치 하나하나를 낱말처럼 숫자 벡터로 바꾸고, 앞에 [분류] 토큰을 하나 붙여 트랜스포머에 넣어요.</p>
    </figure>
  );
}

export function VitAttnView({ v }: { v: NonNullable<ModernResult['vitAttn']> }) {
  return (
    <figure>
      <figcaption>헤드별 어텐션 <span className="muted small">(마지막 층, [분류] 토큰이 어느 패치를 봤나)</span></figcaption>
      <div className="heads">{v.heads.map((hd, k) => (
        <div key={k}><div className="muted small">헤드 {k + 1}</div><GridImage image={v.image} w={v.w} h={v.h} rows={v.grid[0]} cols={v.grid[1]} heat={hd} scale={5} /></div>
      ))}</div>
      <p className="muted small">주황이 진할수록 많이 본 패치예요. 헤드마다 보는 곳이 다르면 서로 다른 단서를 모은다는 뜻이에요.</p>
    </figure>
  );
}

export function FillView({ list }: { list: NonNullable<ModernResult['fills']> }) {
  return (
    <figure>
      <figcaption>빈칸 맞혀 보기</figcaption>
      {list.map((f, i) => (
        <div key={i} className="word-card"><b>{f.text}</b>
          {f.out.map((o) => <ol key={o.position}>{o.candidates.map((c) => <li key={c.token}>{c.token === ' ' ? '␣' : c.token} <span className="muted small">{pct0(c.prob)}</span></li>)}</ol>)}
        </div>
      ))}
    </figure>
  );
}
const pct0 = (v: number) => `${(v * 100).toFixed(0)}%`;

export function ReconView({ r }: { r: NonNullable<ModernResult['recon']> }) {
  return (
    <figure>
      <figcaption>복원 그림 <span className="muted small">(위 = 원래 그림, 아래 = 잠재 공간을 거쳐 다시 그린 그림)</span></figcaption>
      <div className="img-grid">{r.pairs.map((p, i) => <div key={i} className="pair-col"><Gray data={p.orig} w={r.w} h={r.h} scale={2} /><Gray data={p.rec} w={r.w} h={r.h} scale={2} /></div>)}</div>
    </figure>
  );
}

export function LatentScatter({ l }: { l: NonNullable<ModernResult['latent']> }) {
  const b = bounds(l.points.map((p) => [p.x, p.y]));
  const S = 300;
  const sx = (x: number) => ((x - b.x0) / (b.x1 - b.x0)) * S;
  const sy = (y: number) => S - ((y - b.y0) / (b.y1 - b.y0)) * S;
  const labels = [...new Set(l.points.map((p) => p.label))].sort((a, b2) => a - b2);
  return (
    <figure>
      <figcaption>{l.title}</figcaption>
      <svg viewBox={`0 0 ${S} ${S}`} className="chart-svg square" role="img" aria-label={l.title}>
        {l.points.map((p, i) => <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={2.2} fill={CLASS_COLORS[p.label % CLASS_COLORS.length]} opacity={0.75} />)}
      </svg>
      <div className="legend">{labels.map((k) => <span key={k}><i style={{ background: CLASS_COLORS[k % CLASS_COLORS.length] }} />{l.classNames?.[k] ?? k}</span>)}</div>
      <p className="muted small">같은 색(같은 숫자)끼리 모여 있으면, 정답을 모른 채로도 그림의 특징을 잘 정리했다는 뜻이에요.</p>
    </figure>
  );
}

export function LatentGridView({ g }: { g: NonNullable<ModernResult['latentGrid']> }) {
  return (
    <figure>
      <figcaption>잠재 지도에서 고른 점마다 그린 그림 <span className="muted small">(가로·세로 = 잠재 좌표 두 개)</span></figcaption>
      <div className="latent-grid" style={{ gridTemplateColumns: `repeat(${g.grid[0]?.length ?? 1}, auto)` }}>
        {g.grid.flatMap((row, i) => row.map((img, j) => <Gray key={`${i}-${j}`} data={img} w={g.w} h={g.h} scale={1.4} />))}
      </div>
      <p className="muted small">지도 위를 조금씩 옮기면 숫자가 다른 숫자로 부드럽게 바뀌어요. 지도 빈 곳에서도 그럴듯한 그림이 나오는 게 VAE의 힘이에요.</p>
    </figure>
  );
}

export function GenImagesView({ g }: { g: NonNullable<ModernResult['genImages']> }) {
  return (
    <figure>
      <figcaption>{g.title}</figcaption>
      <div className="img-grid">{g.images.map((im, i) => <Gray key={i} data={im} w={g.w} h={g.h} scale={2} />)}</div>
      {g.score && <p className="small">{g.score}</p>}
    </figure>
  );
}

export function ParamsView({ p }: { p: NonNullable<ModernResult['params']> }) {
  const rows = [
    { name: '전체', v: p.total, c: '#bbb' },
    { name: '학습하는', v: p.trainable, c: '#3a6fd8' },
    ...(p.activeRatio < 1 ? [{ name: '글자마다 쓰는', v: p.active, c: '#e1782a' }] : []),
  ];
  return (
    <figure>
      <figcaption>파라미터 수 <span className="muted small">({p.title})</span></figcaption>
      <div className="bars">{rows.map((r) => (
        <div key={r.name} className="bar-row wide"><span>{r.name}</span><div><i style={{ width: `${(r.v / p.total) * 100}%`, background: r.c }} /></div><em>{r.v.toLocaleString()}</em></div>
      ))}</div>
      <p className="small">학습하는 비율 <b>{(p.trainableRatio * 100).toFixed(2)}%</b>{p.activeRatio < 1 && <> · 글자마다 쓰는 비율 <b>{(p.activeRatio * 100).toFixed(1)}%</b></>}</p>
    </figure>
  );
}

export function StyleView({ list }: { list: NonNullable<ModernResult['style']> }) {
  return (
    <figure>
      <figcaption>말투 비율 <span className="muted small">(‘요.’로 끝나는 문장 비율)</span></figcaption>
      {list.map((r, i) => (
        <div key={i} className="word-card"><b>{r.title}: 존댓말 {(r.rate * 100).toFixed(0)}%</b>
          <ul className="gen small">{r.samples.slice(0, 6).map((x, k) => <li key={k} className={/요\.\s*$/.test(x) ? 'polite' : ''}>{x}</li>)}</ul>
        </div>
      ))}
    </figure>
  );
}

export function PrefCards({ p }: { p: NonNullable<ModernResult['prefs']> }) {
  const [picks, setPicks] = useState<('a' | 'b' | 'skip' | null)[]>(() => p.pairs.map((q) => q.chosen));
  const done = picks.filter(Boolean).length;
  const pick = (i: number, c: 'a' | 'b' | 'skip') => setPicks((xs) => xs.map((x, k) => (k === i ? c : x)));
  return (
    <figure className="prefs">
      <figcaption>{p.pending ? `두 답 중 마음에 드는 쪽을 골라 주세요 (${done}/${p.pairs.length})` : `고른 선호 ${p.pairs.length}쌍`}</figcaption>
      {p.pairs.map((q: PreferencePair, i) => (
        <div key={i} className="pref-row">
          <span className="muted small">{i + 1}. {q.prompt}…</span>
          {(['a', 'b'] as const).map((c) => (
            <button key={c} disabled={!p.pending} className={`choice ${picks[i] === c ? 'right' : ''}`} onClick={() => pick(i, c)}>{q[c]}</button>
          ))}
          {p.pending && <button className={`btn small ${picks[i] === 'skip' ? 'primary' : ''}`} onClick={() => pick(i, 'skip')}>고르기 어려움 (건너뛰기)</button>}
        </div>
      ))}
      {p.pending && (
        <div className="pb-nav">
          <button className="btn primary" disabled={done < p.pairs.length} onClick={() => prefBridge.resolve?.(picks.map((x) => (x === 'skip' ? null : x)) as ('a' | 'b' | null)[])}>다 골랐어요 → 계속 실행</button>
          <button className="btn" onClick={() => setPicks(p.pairs.map((q) => autoPick(q) ?? 'skip'))}>‘요.’로 끝나는 쪽 자동 선택</button>
        </div>
      )}
    </figure>
  );
}

export function CompareView({ c }: { c: NonNullable<ModernResult['compare']> }) {
  return (
    <figure>
      <figcaption>학습 전후 답 비교</figcaption>
      <div className="compare">
        <div><b>학습 전 · 존댓말 {(c.beforeRate * 100).toFixed(0)}%</b><ul className="gen small">{c.before.map((x, i) => <li key={i} className={/요\.\s*$/.test(x) ? 'polite' : ''}>{x}</li>)}</ul></div>
        <div><b>학습 뒤 · 존댓말 {(c.afterRate * 100).toFixed(0)}%</b><ul className="gen small">{c.after.map((x, i) => <li key={i} className={/요\.\s*$/.test(x) ? 'polite' : ''}>{x}</li>)}</ul></div>
      </div>
    </figure>
  );
}

const EXPERT_COLORS = ['#3a6fd8', '#e1782a', '#2f9e64', '#8a5cf6', '#d64545', '#c9a100', '#1aa3b8', '#7a7a7a'];
export function RouterView({ r }: { r: NonNullable<ModernResult['router']> }) {
  return (
    <figure>
      <figcaption>라우터 선택 <span className="muted small">(글자마다 고른 전문가 색)</span></figcaption>
      {r.layers.map((L, li) => (
        <div key={li} className="router-layer">
          <span className="muted small">{li + 1}층</span>
          <p className="tok-line">{r.tokens.map((t, i) => <span key={i} className="tok" style={{ background: EXPERT_COLORS[(L.picks[i]?.[0] ?? 0) % EXPERT_COLORS.length], color: '#fff' }} title={`전문가 ${(L.picks[i] ?? []).map((x) => x + 1).join(', ')}`}>{t === ' ' ? '␣' : t}</span>)}</p>
          <div className="bars">{L.usage.map((u, k) => <div key={k} className="bar-row"><span>전문가 {k + 1}</span><div><i style={{ width: `${u * 100}%`, background: EXPERT_COLORS[k % EXPERT_COLORS.length] }} /></div><em>{(u * 100).toFixed(0)}%</em></div>)}</div>
        </div>
      ))}
      <p className="muted small">한 전문가에게만 몰리지 않고 고르게 나뉘면, 전문가마다 맡는 일이 달라졌다는 뜻이에요.</p>
    </figure>
  );
}

export function ArithView({ a }: { a: NonNullable<ModernResult['arith']> }) {
  return (
    <figure>
      <figcaption>덧셈 결과 {a.mode && <span className="muted small">({a.mode === 'steps' ? '풀이 쓰고 답하기' : '바로 답하기'})</span>}</figcaption>
      {a.byCarry && (
        <div className="tile-row">{a.byCarry.map((b) => <div key={String(b.carry)} className="tile"><span className="muted">받아올림 {b.carry ? '있음' : '없음'} ({b.count})</span><b>{(b.accuracy * 100).toFixed(1)}%</b></div>)}</div>
      )}
      <ul className="gen small">{a.examples.map((e, i) => <li key={i}>{e.correct ? '✔' : '✘'} <code>{e.problem}</code> {e.output}</li>)}</ul>
    </figure>
  );
}

export function SizesView({ list }: { list: NonNullable<ModernResult['sizes']> }) {
  return (
    <figure>
      <figcaption>모델 크기</figcaption>
      <table className="mini"><thead><tr><th>비트</th><th>매개변수</th><th>크기</th><th>테스트 정확도</th></tr></thead>
        <tbody>{list.map((r) => <tr key={r.bits}><td>{r.bits}</td><td>{r.params.toLocaleString()}</td><td>{r.modelKB.toFixed(1)}KB</td><td>{r.accuracy !== undefined ? `${(r.accuracy * 100).toFixed(1)}%` : '-'}</td></tr>)}</tbody></table>
      <p className="muted small">비트를 바꿔 여러 번 실행하면 줄이 늘어나요. 크기가 줄어도 정확도는 얼마나 지켜지나요?</p>
    </figure>
  );
}

export function ProbeView({ p }: { p: NonNullable<ModernResult['probe']> }) {
  return (
    <div className="tile"><span className="muted">이름표 {p.labels}개로 붙인 분류기 · 테스트 {p.count}개</span><b>선형 평가 정확도 {(p.accuracy * 100).toFixed(1)}%</b></div>
  );
}

export function RewardView({ list }: { list: NonNullable<ModernResult['rlRewards']> }) {
  const S = 260, H2 = 120;
  const n = Math.max(1, list.length - 1);
  const pts = list.map((r, i) => `${(i / n) * S},${H2 - r.reward * H2}`).join(' ');
  return (
    <figure>
      <figcaption>보상 곡선 <span className="muted small">(정답이면 보상 1, 틀리면 0 · 평균)</span></figcaption>
      <svg viewBox={`0 0 ${S} ${H2}`} className="chart-svg"><polyline points={pts} fill="none" stroke="#2f9e64" strokeWidth={2} /></svg>
    </figure>
  );
}
