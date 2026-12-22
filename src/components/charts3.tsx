/** 모델 역사 트랙 결과 그림: 그림 데이터, 층 표, 특징 맵, 필터, 틀린 그림, 층별 기울기, 탐지 상자, 은닉 상태·게이트, 거리별 정확도, 만든 글 */
import { useEffect, useRef, useState } from 'react';
import type { Box, PixelDataset, SequenceDataset } from '../engine/types';
import type { TrackResult } from '../runner/track';
import { CLASS_COLORS } from './charts';

/** 0~1 흑백(또는 아무 범위) 2차원 값을 작은 캔버스에 그린다 */
export function Gray({ data, w, h, scale = 3, range, title, signed }: { data: ArrayLike<number>; w: number; h: number; scale?: number; range?: [number, number]; title?: string; signed?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const ctx = c.getContext('2d')!;
    const img = ctx.createImageData(w, h);
    let lo = range?.[0] ?? Infinity, hi = range?.[1] ?? -Infinity;
    if (!range) for (let i = 0; i < w * h; i++) { lo = Math.min(lo, data[i]); hi = Math.max(hi, data[i]); }
    const m = signed ? Math.max(Math.abs(lo), Math.abs(hi)) || 1 : 0;
    for (let i = 0; i < w * h; i++) {
      const v = data[i];
      if (signed) {
        const t = Math.max(-1, Math.min(1, v / m));
        img.data.set(t >= 0 ? [255 - 200 * t, 255 - 120 * t, 255 - 40 * t, 255] : [255 + 30 * t, 255 + 160 * t, 255 + 200 * t, 255], i * 4);
      } else {
        const t = hi > lo ? (v - lo) / (hi - lo) : 0;
        const g = Math.round(255 - t * 235);
        img.data.set([g, g, g, 255], i * 4);
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [data, w, h, range, signed]);
  return <canvas ref={ref} width={w} height={h} title={title} style={{ width: w * scale, height: h * scale, imageRendering: 'pixelated' }} className="px" />;
}

const grid2flat = (m: number[][]) => { const h = m.length, w = m[0]?.length ?? 0; const out = new Float32Array(w * h); m.forEach((r, y) => r.forEach((v, x) => (out[y * w + x] = v))); return { out, w, h }; };

export function PixelGallery({ p }: { p: NonNullable<TrackResult['pixels']> }) {
  const ds = p.ds;
  const det = !!ds.rows[0]?.boxes;
  const shown = ds.rows.slice(0, det ? 8 : 30);
  return (
    <div>
      <p className="small"><b>{p.label}</b> · {ds.rows.length}장 · {ds.width}×{ds.height} {ds.channels === 1 ? '흑백' : '컬러'} · {det ? `물체 종류: ${ds.classNames.join(', ')}` : `정답: ${ds.classNames.join(', ')}`}</p>
      <div className="gallery">
        {shown.map((r, i) => (
          <div key={i} className="g-item">
            {det ? <BoxImage img={r.x} w={ds.width} h={ds.height} truth={r.boxes ?? []} boxes={[]} classNames={ds.classNames} scale={2} /> : <Gray data={r.x} w={ds.width} h={ds.height} scale={2} range={[0, 1]} />}
            {!det && <span>{ds.classNames[r.y]}</span>}
          </div>
        ))}
      </div>
      <p className="muted small">그림 한 장은 숫자 {ds.width * ds.height * ds.channels}개(픽셀 밝기 0~1)로 이루어져 있어요.</p>
    </div>
  );
}

/** 엔진에 따라 원문이 문자열 또는 문장 배열 */
export const textLines = (t: unknown): string[] => (Array.isArray(t) ? t.map(String) : String(t ?? '').split('\n'));

export function SequencePreview({ ds }: { ds: SequenceDataset }) {
  const show = (toks: number[]) => toks.filter((t) => t > 0).map((t) => ds.vocab[t]).join('');
  return (
    <div>
      <p className="small"><b>{ds.name}</b> · {ds.task === 'next' ? `학습 조각 ${ds.sequences.length}개 · 글자 ${ds.vocab.length - 1}종` : `${ds.sequences.length}개 · 정답 ${ds.classNames?.join(' / ')}`}</p>
      {ds.task === 'next' && ds.text ? (
        <pre className="code small">{textLines(ds.text).slice(0, 12).join('\n')}</pre>
      ) : (
        <table className="data"><thead><tr><th>#</th><th>순서</th><th>정답</th></tr></thead>
          <tbody>{ds.sequences.slice(0, 15).map((s, i) => <tr key={i}><td className="muted">{i + 1}</td><td><code>{show(s)}</code></td><td>{ds.classNames?.[ds.labels?.[i] ?? 0]}</td></tr>)}</tbody>
        </table>
      )}
      <p className="muted small">모델은 글자를 하나씩 차례로 읽어요. 각 글자는 사전 번호(0~{ds.vocab.length - 1})로 바뀌어 들어가요.</p>
    </div>
  );
}

export function LayerTable({ t }: { t: NonNullable<TrackResult['layerTable']> }) {
  return (
    <figure>
      <figcaption>층 요약 {t.title && `· ${t.title}`} · 파라미터 {t.total?.toLocaleString()}개</figcaption>
      <table className="data small">
        <thead><tr><th>층</th><th>출력 모양</th><th>파라미터</th></tr></thead>
        <tbody>{t.layers.map((l, i) => <tr key={i}><td>{l.label ?? l.name}</td><td><code>{l.outputShape.join('×')}</code></td><td>{l.params.toLocaleString()}</td></tr>)}</tbody>
      </table>
    </figure>
  );
}

export function FeatureMapsView({ f }: { f: NonNullable<TrackResult['featureMaps']> }) {
  return (
    <figure>
      <figcaption>특징 맵 · 정답 {f.truth}{f.pred !== undefined && ` · 예측 ${f.pred}`}</figcaption>
      <div className="fm-row"><span className="fm-label">입력</span><Gray data={f.input} w={f.width} h={f.height} scale={3} range={[0, 1]} /></div>
      {f.maps.map((l, i) => (
        <div key={i} className="fm-row">
          <span className="fm-label">{l.layer}<br /><span className="muted">{l.maps[0]?.[0]?.length}×{l.maps[0]?.length}</span></span>
          <div className="fm-maps">{l.maps.map((m, j) => { const g = grid2flat(m); return <Gray key={j} data={g.out} w={g.w} h={g.h} scale={Math.max(1, Math.round(56 / Math.max(g.w, 1)))} />; })}</div>
        </div>
      ))}
      <p className="muted small">진할수록 그 필터의 무늬가 강하게 나타난 곳이에요. 풀링을 지날 때마다 맵이 작아져요.</p>
    </figure>
  );
}

export function FiltersView({ filters }: { filters: number[][][] }) {
  return (
    <figure>
      <figcaption>첫 합성곱 층 필터 {filters.length}개 (파랑 +, 주황 −)</figcaption>
      <div className="fm-maps">{filters.map((k, i) => { const g = grid2flat(k); return <Gray key={i} data={g.out} w={g.w} h={g.h} scale={Math.round(48 / g.w)} signed />; })}</div>
    </figure>
  );
}

export function MistakesView({ m }: { m: NonNullable<TrackResult['mistakes']> }) {
  return (
    <figure>
      <figcaption>틀린 그림 {m.total}장 중 {m.items.length}장</figcaption>
      {m.items.length ? (
        <div className="gallery">{m.items.map((it, i) => (
          <div key={i} className="g-item"><Gray data={m.ds.rows[it.index].x} w={m.ds.width} h={m.ds.height} scale={2} range={[0, 1]} /><span>{m.ds.classNames[it.y]} → <b className="bad">{m.ds.classNames[it.predicted] ?? '?'}</b></span></div>
        ))}</div>
      ) : <p className="muted small">틀린 그림이 없어요!</p>}
    </figure>
  );
}

export function GradNormsView({ runs }: { runs: NonNullable<TrackResult['gradRuns']> }) {
  const all = runs.flatMap((r) => r.norms.map((n) => n.norm)).filter((v) => v > 0);
  const lo = Math.log10(Math.min(...all, 1e-6)), hi = Math.log10(Math.max(...all, 1e-6));
  const pos = (v: number) => (v <= 0 ? 0 : Math.max(2, ((Math.log10(v) - lo) / Math.max(1e-9, hi - lo)) * 100));
  return (
    <figure>
      <figcaption>층별 기울기 크기 (입력 쪽 → 출력 쪽, 로그 눈금)</figcaption>
      {runs.map((r, k) => (
        <div key={k} className="grad-run">
          <div className="small"><span className="swatch" style={{ background: CLASS_COLORS[k] }} /> <b>{r.label}</b>{r.acc !== undefined && ` · 테스트 정확도 ${(r.acc * 100).toFixed(1)}%`}</div>
          <div className="grad-bars">{r.norms.map((n, i) => (
            <div key={i} className="gb" title={`${n.layer}: ${n.norm.toExponential(2)}`}>
              <div className="gb-bar" style={{ height: `${pos(n.norm)}%`, background: CLASS_COLORS[k] }} />
            </div>
          ))}</div>
          <div className="muted small grad-axis"><span>{r.norms[0]?.layer} {r.norms[0]?.norm.toExponential(1)}</span><span>{r.norms[r.norms.length - 1]?.layer}</span></div>
        </div>
      ))}
      <p className="muted small">입력 쪽 막대가 아주 낮으면 그 층에 기울기가 거의 전해지지 않아 배우지 못해요(기울기 소실). 지름길을 켜고 끄며 비교해 보세요.</p>
    </figure>
  );
}

function BoxImage({ img, w, h, boxes, truth, classNames, scale = 3, heat, grid, ious }: {
  img: ArrayLike<number>; w: number; h: number; boxes: Box[]; truth: Box[]; classNames: string[]; scale?: number;
  heat?: number[][]; grid?: { S: number; cells?: { obj: number; cls: number; box: Box }[][] }; ious?: number[];
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const W = w * scale, H = h * scale;
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const ctx = c.getContext('2d')!;
    const tmp = document.createElement('canvas'); tmp.width = w; tmp.height = h;
    const tc = tmp.getContext('2d')!; const id = tc.createImageData(w, h);
    for (let i = 0; i < w * h; i++) { const g = Math.round(255 - img[i] * 220); id.data.set([g, g, g, 255], i * 4); }
    tc.putImageData(id, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(tmp, 0, 0, W, H);
    if (heat?.length) {
      const rows = heat.length, cols = heat[0].length;
      const cw = W / cols, ch = H / rows;
      heat.forEach((r, y) => r.forEach((v, x) => { ctx.fillStyle = `rgba(225,120,42,${Math.min(0.55, v * 0.55)})`; ctx.fillRect(x * cw, y * ch, cw, ch); }));
    }
    if (grid) {
      const S = grid.S;
      ctx.strokeStyle = 'rgba(58,111,216,.5)'; ctx.lineWidth = 1;
      for (let i = 1; i < S; i++) { ctx.beginPath(); ctx.moveTo((i * W) / S, 0); ctx.lineTo((i * W) / S, H); ctx.moveTo(0, (i * H) / S); ctx.lineTo(W, (i * H) / S); ctx.stroke(); }
      grid.cells?.forEach((row, y) => row.forEach((cell, x) => {
        ctx.fillStyle = `rgba(58,111,216,${cell.obj * 0.45})`; ctx.fillRect((x * W) / S, (y * H) / S, W / S, H / S);
        ctx.fillStyle = '#1b2a4a'; ctx.font = '10px sans-serif'; ctx.fillText(cell.obj.toFixed(2), (x * W) / S + 3, (y * H) / S + 11);
      }));
    }
    ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5; ctx.strokeStyle = '#2f9e64';
    truth.forEach((b, i) => {
      ctx.strokeRect(b.x * W, b.y * H, b.w * W, b.h * H);
      if (ious?.[i] !== undefined) { ctx.fillStyle = '#2f9e64'; ctx.font = 'bold 11px sans-serif'; ctx.fillText(`IoU ${ious[i].toFixed(2)}`, b.x * W + 2, (b.y + b.h) * H - 3); }
    });
    ctx.setLineDash([]); ctx.lineWidth = 2;
    boxes.forEach((b) => {
      const col = CLASS_COLORS[b.cls % CLASS_COLORS.length];
      ctx.strokeStyle = col; ctx.globalAlpha = 0.35 + 0.65 * (b.score ?? 1);
      ctx.strokeRect(b.x * W, b.y * H, b.w * W, b.h * H);
      ctx.globalAlpha = 1;
    });
    if (boxes.length <= 6) boxes.forEach((b) => {
      const col = CLASS_COLORS[b.cls % CLASS_COLORS.length];
      const t = `${classNames[b.cls] ?? b.label ?? b.cls} ${b.score !== undefined ? b.score.toFixed(2) : ''}`;
      ctx.font = '11px sans-serif';
      const tw = ctx.measureText(t).width + 4;
      ctx.fillStyle = col; ctx.fillRect(b.x * W, Math.max(0, b.y * H - 13), tw, 13);
      ctx.fillStyle = '#fff'; ctx.fillText(t, b.x * W + 2, Math.max(10, b.y * H - 3));
    });
  }, [img, w, h, boxes, truth, heat, grid, ious, W, H, classNames]);
  return <canvas ref={ref} width={W} height={H} className="px" />;
}

export function BoxesView({ b, stats }: { b: NonNullable<TrackResult['boxes']>; stats?: TrackResult['detectStats'] }) {
  const n = Math.min(6, b.images.length);
  return (
    <figure>
      <figcaption>탐지 결과 (시험 사진 {n}장, 점선 = 정답 상자)</figcaption>
      <ol className="stages small">{b.stage.map((s, i) => <li key={i}>{s}</li>)}</ol>
      <div className="gallery">
        {b.images.slice(0, n).map((img, i) => (
          <BoxImage key={i} img={img.x} w={b.width} h={b.height} boxes={b.boxes[i] ?? []} truth={img.boxes ?? []} classNames={b.classNames} heat={b.heat?.[i]} grid={b.grid?.[i]} ious={b.iou?.[i]} />
        ))}
      </div>
      <p className="muted small"><span className="swatch" style={{ background: CLASS_COLORS[0] }} /> {b.classNames[0]} <span className="swatch" style={{ background: CLASS_COLORS[1] }} /> {b.classNames[1]} <span className="swatch" style={{ background: CLASS_COLORS[2] }} /> {b.classNames[2]} · 진한 상자일수록 신뢰도가 높아요{b.heat ? ' · 주황 칸 = 창 훑기 확률' : ''}</p>
      {stats && <DetectStats s={stats} />}
    </figure>
  );
}

export function DetectStats({ s }: { s: NonNullable<TrackResult['detectStats']> }) {
  const p = (v?: number) => (v === undefined ? '-' : `${(v * 100).toFixed(1)}%`);
  return (
    <div className="tiles">
      {s.meanIoU !== undefined && <div className="tile"><span className="muted">평균 IoU</span><b>{s.meanIoU.toFixed(2)}</b></div>}
      {s.precision !== undefined && <div className="tile"><span className="muted">정밀도</span><b>{p(s.precision)}</b></div>}
      {s.recall !== undefined && <div className="tile"><span className="muted">재현율</span><b>{p(s.recall)}</b></div>}
      {s.checked !== undefined && <div className="tile"><span className="muted">사진당 분류기 호출</span><b>{Math.round(s.checked)}번</b></div>}
      {s.ms !== undefined && <div className="tile"><span className="muted">사진당 시간</span><b>{s.ms.toFixed(1)}ms</b></div>}
    </div>
  );
}

function Heat({ rows, labels, title, range, signed }: { rows: number[][]; labels: string[]; title: string; range?: [number, number]; signed?: boolean }) {
  // rows[t][unit] → 세로 = 뉴런, 가로 = 시간
  const T = rows.length, U = Math.min(32, rows[0]?.length ?? 0);
  const flat = new Float32Array(T * U);
  for (let t = 0; t < T; t++) for (let u = 0; u < U; u++) flat[u * T + t] = rows[t][u];
  const cell = Math.max(10, Math.min(18, Math.floor(420 / Math.max(T, 1))));
  return (
    <div className="heat">
      <div className="small"><b>{title}</b></div>
      <div className="scroll-x">
        <Gray data={flat} w={T} h={U} scale={cell} range={range} signed={signed} />
        <div className="heat-labels" style={{ gridTemplateColumns: `repeat(${T}, ${cell}px)` }}>{labels.map((l, i) => <span key={i}>{l === ' ' ? '␣' : l}</span>)}</div>
      </div>
    </div>
  );
}

export function HiddenView({ h }: { h: NonNullable<TrackResult['hidden']> }) {
  const [showGate, setShowGate] = useState<'forget' | 'input' | 'output'>('forget');
  const g = h.gates;
  const avgForget = g?.map((x) => x.forget.reduce((s, v) => s + v, 0) / x.forget.length);
  return (
    <figure>
      <figcaption>{h.cell} 시간으로 펼쳐 보기 · 글자 {h.tokens.length}개</figcaption>
      <Heat rows={h.states} labels={h.tokens} title={`은닉 상태 (세로 = 뉴런 ${Math.min(32, h.states[0]?.length ?? 0)}개, 가로 = 시간)`} range={[-1, 1]} signed />
      {g && (
        <>
          <div className="seg small" role="group" aria-label="게이트 고르기">
            {(['forget', 'input', 'output'] as const).map((k) => <button key={k} className={showGate === k ? 'on' : ''} onClick={() => setShowGate(k)}>{k === 'forget' ? '망각 게이트' : k === 'input' ? '입력 게이트' : '출력 게이트'}</button>)}
          </div>
          <Heat rows={g.map((x) => x[showGate])} labels={h.tokens} title={`${showGate === 'forget' ? '망각' : showGate === 'input' ? '입력' : '출력'} 게이트 (진할수록 1에 가까움 = 열림)`} range={[0, 1]} />
          {avgForget && <p className="small">망각 게이트 평균: {avgForget.map((v) => v.toFixed(2)).join(' → ')}<br /><span className="muted">망각 게이트가 1에 가까우면 지난 기억을 지키고, 0에 가까우면 지워요.</span></p>}
        </>
      )}
      {h.next && <p className="small">다음 예측: {h.next.map((n) => `${n.ch === '\n' ? '(끝)' : n.ch === ' ' ? '␣' : n.ch} ${(n.p * 100).toFixed(0)}%`).join(' · ')}</p>}
    </figure>
  );
}

export function ByDistanceView({ runs }: { runs: NonNullable<TrackResult['byDistance']> }) {
  const ds = [...new Set(runs.flatMap((r) => r.rows.map((x) => x.distance)))].sort((a, b) => a - b);
  return (
    <figure>
      <figcaption>거리별 정확도 (기억할 글자와 답 사이 거리)</figcaption>
      <div className="dist-chart">
        {ds.map((d) => (
          <div key={d} className="dist-col">
            <div className="dist-bars">{runs.map((r, k) => { const row = r.rows.find((x) => x.distance === d); return <div key={k} className="db" title={`${r.label}: ${row ? (row.accuracy * 100).toFixed(1) + '%' : '-'}`} style={{ height: `${(row?.accuracy ?? 0) * 100}%`, background: CLASS_COLORS[k] }} />; })}</div>
            <span className="small muted">~{d}</span>
          </div>
        ))}
      </div>
      <div className="small">{runs.map((r, k) => <span key={k} className="legend-item"><span className="swatch" style={{ background: CLASS_COLORS[k] }} /> {r.label}</span>)}</div>
      <p className="muted small">앞 글자를 잊으면 찍어서 맞히는 정도(정답이 2가지면 50%, 4가지면 25%)까지 막대가 떨어져요.</p>
    </figure>
  );
}

export function GeneratedView({ list }: { list: NonNullable<TrackResult['generated']> }) {
  return (
    <figure>
      <figcaption>모델이 이어 쓴 글</figcaption>
      <ul className="gen">{list.map((g, i) => <li key={i}><span className="muted small">{g.cell} · 온도 {g.temp}</span><br /><b>{g.prompt}</b>{g.text.slice(g.prompt.length)}</li>)}</ul>
    </figure>
  );
}

export type { PixelDataset };
