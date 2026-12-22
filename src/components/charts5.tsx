/** 엔진 v0.7 결과 그림 (묶음 C): 분할 지도, 그림-설명, 문장으로 찾기, 영상, 시공간 패치, RAG, 계산 비용, DETR 쿼리, 멜 그림, 마이크 녹음 */
import { useEffect, useRef, useState } from 'react';
import type { ModernResult } from '../runner/modern';
import { micStore } from '../runner/modern';
import { Gray } from './charts3';

const PAL: [number, number, number][] = [[245, 245, 245], [58, 111, 216], [225, 120, 42], [46, 160, 90], [200, 60, 120], [140, 90, 200], [30, 170, 190], [180, 160, 40]];
const css = (c: [number, number, number]) => `rgb(${c[0]},${c[1]},${c[2]})`;
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

/** 픽셀마다 클래스 번호 → 색 */
function LabelMap({ data, w, h, scale = 3 }: { data: ArrayLike<number>; w: number; h: number; scale?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const ctx = c.getContext('2d')!;
    const img = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      const col = PAL[Math.round(data[i]) % PAL.length] ?? PAL[0];
      img.data.set([col[0], col[1], col[2], 255], i * 4);
    }
    ctx.putImageData(img, 0, 0);
  }, [data, w, h]);
  return <canvas ref={ref} width={w} height={h} style={{ width: w * scale, height: h * scale, imageRendering: 'pixelated' }} />;
}

function Legend({ names }: { names: string[] }) {
  return <p className="legend small">{names.map((n, i) => <span key={i}><i style={{ background: css(PAL[i % PAL.length]), border: '1px solid #ccc' }} /> {n}</span>)}</p>;
}

export function SegView({ s }: { s: NonNullable<ModernResult['seg']> }) {
  const scale = s.w > 40 ? 2 : 3;
  return (
    <figure>
      <figcaption>{s.title}</figcaption>
      <div className="img-grid">{s.items.map((it, i) => (
        <div key={i} className="pair-col">
          <Gray data={it.image} w={s.w} h={s.h} scale={scale} />
          <LabelMap data={it.truth} w={s.w} h={s.h} scale={scale} />
          {it.pred && <LabelMap data={it.pred} w={s.w} h={s.h} scale={scale} />}
        </div>
      ))}</div>
      <Legend names={s.classNames} />
    </figure>
  );
}

export function SegScoreView({ s }: { s: NonNullable<ModernResult['segScore']> }) {
  return (
    <figure>
      <figcaption>분할 성적</figcaption>
      <p>{s.pixelAccuracy !== undefined && <>픽셀 정확도 <b>{pct(s.pixelAccuracy)}</b> · </>}평균 IoU <b>{s.meanIoU?.toFixed(3) ?? '-'}</b></p>
      {s.classIoU && (
        <table className="mini"><tbody>
          {s.classIoU.map((v, i) => (
            <tr key={i}><td>{s.classNames[i] ?? i}</td><td><span className="bar" style={{ width: `${Math.max(2, v * 160)}px`, background: css(PAL[i % PAL.length]) }} /> {v.toFixed(2)}</td></tr>
          ))}
        </tbody></table>
      )}
    </figure>
  );
}

export function CaptionsView({ c, examples }: { c: NonNullable<ModernResult['captions']>; examples?: ModernResult['captionExamples'] }) {
  return (
    <figure>
      <figcaption>{c.title}</figcaption>
      <div className="img-grid">{c.items.map((it, i) => (
        <div key={i} className="cap-cell">
          <Gray data={it.image} w={c.w} h={c.h} scale={c.w > 40 ? 2 : 3} />
          <span className={it.truth !== undefined && !c.plain ? (it.truth === it.text ? 'ok' : 'bad') : ''}>{it.text || '(빈 문장)'}</span>
          {it.truth !== undefined && it.truth !== it.text && <span className="muted small">{it.truth}</span>}
        </div>
      ))}</div>
      {examples && examples.length > 0 && !c.items.some((x) => x.truth !== undefined) && (
        <ul className="small">{examples.map((e, i) => <li key={i}>{e.caption} <span className="muted">(정답: {e.truth})</span></li>)}</ul>
      )}
    </figure>
  );
}

export function RetrievedView({ r }: { r: NonNullable<ModernResult['retrieved']> }) {
  return (
    <figure>
      <figcaption>“{r.text}” 로 찾은 그림 <span className="muted small">(왼쪽일수록 문장과 더 비슷)</span></figcaption>
      <div className="img-grid">{r.items.map((it, i) => (
        <div key={i} className="cap-cell">
          <Gray data={it.image} w={r.w} h={r.h} scale={r.w > 40 ? 2 : 3} />
          <span className="small">{it.label}</span>
          <span className="muted small">{it.score.toFixed(2)}</span>
        </div>
      ))}</div>
    </figure>
  );
}

/** 영상: 프레임을 한 줄로 + 재생 */
export function VideoView({ v }: { v: NonNullable<ModernResult['video']> }) {
  const [f, setF] = useState(0);
  const [play, setPlay] = useState(true);
  useEffect(() => {
    if (!play) return;
    const id = setInterval(() => setF((x) => (x + 1) % v.frames), 250);
    return () => clearInterval(id);
  }, [play, v.frames]);
  const n = v.w * v.h;
  return (
    <figure>
      <figcaption>{v.title} <button className="small" onClick={() => setPlay((p) => !p)}>{play ? '⏸ 멈춤' : '▶ 재생'}</button></figcaption>
      <div className="img-grid">{v.videos.map((vid, i) => <Gray key={i} data={vid.slice(f * n, (f + 1) * n)} w={v.w} h={v.h} scale={4} range={[0, 1]} />)}</div>
      <p className="muted small">프레임 {f + 1}/{v.frames}</p>
      <div className="frame-strip">{Array.from({ length: v.frames }, (_, k) => (
        <span key={k} className={k === f ? 'on' : ''} onClick={() => { setPlay(false); setF(k); }}><Gray data={v.videos[0].slice(k * n, (k + 1) * n)} w={v.w} h={v.h} scale={2} range={[0, 1]} /></span>
      ))}</div>
    </figure>
  );
}

export function SpacetimeView({ s }: { s: NonNullable<ModernResult['spacetime']> }) {
  const n = s.w * s.h;
  const [gt, gy, gx] = s.grid;
  return (
    <figure>
      <figcaption>시공간 패치 <span className="muted small">({s.patch}×{s.patch} 칸 × {s.tpatch}프레임 두께 = 패치 하나)</span></figcaption>
      <div className="frame-strip">{Array.from({ length: s.frames }, (_, k) => (
        <span key={k} className="patch-frame" style={{ outline: k % s.tpatch === 0 ? '2px solid #e1782a' : undefined }}>
          <Gray data={s.video.slice(k * n, (k + 1) * n)} w={s.w} h={s.h} scale={3} range={[0, 1]} />
          <svg className="patch-grid" viewBox={`0 0 ${s.w} ${s.h}`} preserveAspectRatio="none">
            {Array.from({ length: Math.ceil(s.w / s.patch) - 1 }, (_, i) => <line key={`x${i}`} x1={(i + 1) * s.patch} x2={(i + 1) * s.patch} y1={0} y2={s.h} />)}
            {Array.from({ length: Math.ceil(s.h / s.patch) - 1 }, (_, i) => <line key={`y${i}`} y1={(i + 1) * s.patch} y2={(i + 1) * s.patch} x1={0} x2={s.w} />)}
          </svg>
        </span>
      ))}</div>
      <p>시간 {gt} × 세로 {gy} × 가로 {gx} = 패치 <b>{s.count}</b>개 <span className="muted small">(모델이 한꺼번에 보는 조각 수)</span></p>
    </figure>
  );
}

export function RagView({ r }: { r: NonNullable<ModernResult['rag']> }) {
  return (
    <figure>
      <figcaption>문단 사전 <span className="muted small">(용어집 문단 {r.docs}개)</span></figcaption>
      {r.question ? (
        <>
          <p>질문: <b>{r.question}</b></p>
          <ol className="rag-hits">{r.hits.map((x, i) => (
            <li key={x.id}><b>{x.title ?? x.id}</b> <span className="muted small">유사도 {x.score.toFixed(3)}</span><br /><span className="small">{x.text.length > 140 ? x.text.slice(0, 140) + '…' : x.text}</span>{i === 0 && <span className="demo-tag">1위</span>}</li>
          ))}</ol>
          {r.prompt && <details><summary className="small">언어 모델에 넘길 질문지 보기</summary><pre className="code small">{r.prompt}</pre></details>}
        </>
      ) : <p className="muted small">'질문으로 문단 찾기' 블록을 붙이면 찾은 문단이 보여요.</p>}
    </figure>
  );
}

export function RagEvalView({ r }: { r: NonNullable<ModernResult['ragEval']> }) {
  const ks = Object.keys(r.hitAtK).map(Number).sort((a, b) => a - b);
  return (
    <figure>
      <figcaption>질문 {r.total}개로 찾기 정확도</figcaption>
      <table className="mini"><tbody>{ks.map((k) => (
        <tr key={k} className={k === r.k ? 'on' : ''}><td>상위 {k}개 안에</td><td><span className="bar" style={{ width: `${Math.max(2, r.hitAtK[k] * 180)}px` }} /> {pct(r.hitAtK[k])}</td></tr>
      ))}</tbody></table>
      {r.missed.length > 0 && (
        <details><summary className="small">상위 3개 안에 못 찾은 질문 {r.missed.length}개</summary>
          <ul className="small">{r.missed.map((m, i) => <li key={i}>{m.q} <span className="muted">(정답 {m.answer} · 찾은 것 {m.top.join(', ')})</span></li>)}</ul>
        </details>
      )}
    </figure>
  );
}

export function CostView({ list }: { list: NonNullable<ModernResult['cost']> }) {
  const max = Math.max(...list.map((x) => x.msPerSeq), 1e-6);
  return (
    <figure>
      <figcaption>문장 하나 계산 시간 <span className="muted small">(길이 {list[0]?.length}글자)</span></figcaption>
      <table className="mini"><tbody>{list.map((x) => (
        <tr key={x.model}><td>{x.model}</td><td><span className="bar" style={{ width: `${Math.max(2, (x.msPerSeq / max) * 180)}px` }} /> {x.msPerSeq.toFixed(2)}ms</td><td>{x.accuracy !== undefined ? `정확도 ${pct(x.accuracy)}` : ''}</td></tr>
      ))}</tbody></table>
      {list.length < 2 && <p className="muted small">다른 모델로 바꿔 한 번 더 실행하면 나란히 비교돼요.</p>}
    </figure>
  );
}

export function QueriesView({ q }: { q: NonNullable<ModernResult['queries']> }) {
  const S = 3;
  return (
    <figure>
      <figcaption>쿼리마다 낸 상자 <span className="muted small">(진한 상자 = 물체, 점선 = '물체 없음'이라고 답한 쿼리)</span></figcaption>
      <div className="img-grid">{q.items.map((it, i) => (
        <div key={i} className="q-cell" style={{ position: 'relative', width: q.w * S, height: q.h * S }}>
          <Gray data={it.image} w={q.w} h={q.h} scale={S} />
          <svg viewBox={`0 0 ${q.w} ${q.h}`} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}>
            {it.preds.map((p) => {
              const obj = (p.noObject ?? 0) < 0.5 && p.cls >= 0;
              const col = obj ? css(PAL[(p.cls % (PAL.length - 1)) + 1]) : '#999';
              return (
                <g key={p.query}>
                  <rect x={p.box.x * q.w} y={p.box.y * q.h} width={p.box.w * q.w} height={p.box.h * q.h} fill="none" stroke={col} strokeWidth={obj ? 0.7 : 0.3} strokeDasharray={obj ? undefined : '1 1'} />
                  {obj && <text x={p.box.x * q.w + 0.5} y={p.box.y * q.h + 3} fontSize={3} fill={col}>{p.query}:{p.label ?? q.classNames[p.cls]}</text>}
                </g>
              );
            })}
          </svg>
        </div>
      ))}</div>
    </figure>
  );
}

export function MelView({ list }: { list: NonNullable<ModernResult['mel']> }) {
  return (
    <figure>
      <figcaption>멜 스펙트로그램 <span className="muted small">(가로 = 시간, 세로 = 높낮이, 밝을수록 큰 소리)</span></figcaption>
      <div className="img-grid">{list.map((m) => {
        const T = m.mel.length, B = m.mel[0]?.length ?? 0;
        const flat: number[] = [];
        for (let b = B - 1; b >= 0; b--) for (let t = 0; t < T; t++) flat.push(m.mel[t][b]);
        return <div key={m.name} className="cap-cell"><Gray data={flat} w={T} h={B} scale={3} /><span>{m.name}</span></div>;
      })}</div>
    </figure>
  );
}

/** 🎙 낱말마다 1초씩 녹음해 두면 다음 실행에서 '마이크 소리 모으기'가 합성 소리 대신 쓴다 */
export function MicRecorder({ classes }: { classes: string[] }) {
  const [counts, setCounts] = useState<Record<string, number>>(() => Object.fromEntries(classes.map((c) => [c, micStore.get(c)?.length ?? 0])));
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState('');
  async function rec(cls: string) {
    setErr(''); setBusy(cls);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];
      proc.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      src.connect(proc); proc.connect(ctx.destination);
      await new Promise((r) => setTimeout(r, 1000));
      proc.disconnect(); src.disconnect(); stream.getTracks().forEach((t) => t.stop());
      const n = chunks.reduce((s, c) => s + c.length, 0);
      const samples = new Float32Array(n);
      let o = 0; for (const c of chunks) { samples.set(c, o); o += c.length; }
      const sampleRate = ctx.sampleRate;
      await ctx.close();
      const list = micStore.get(cls) ?? [];
      list.push({ samples, sampleRate });
      micStore.set(cls, list);
      setCounts((c) => ({ ...c, [cls]: list.length }));
    } catch {
      setErr('마이크를 쓸 수 없어요. 브라우저 주소창의 마이크 권한을 확인해 주세요.');
    } finally { setBusy(null); }
  }
  return (
    <div className="mic-rec">
      <p className="small">🎙 낱말마다 <b>4번 이상</b> 녹음한 뒤 ▶ 실행을 다시 누르면 내 목소리로 학습해요. (녹음이 적으면 합성 소리를 써요)</p>
      {classes.map((c) => (
        <button key={c} disabled={!!busy} onClick={() => rec(c)}>{busy === c ? '듣는 중… (1초)' : `‘${c}’ 녹음`} <span className="muted small">{counts[c] ?? 0}개</span></button>
      ))}
      {err && <p className="bad small">{err}</p>}
    </div>
  );
}

export function HfLoadView({ l }: { l: NonNullable<ModernResult['hfLoad']> }) {
  const r = Math.min(1, l.loadedMB / Math.max(1, l.totalMB));
  return (
    <figure>
      <figcaption>{l.name} {l.done ? '준비됨' : '내려받는 중'} <span className="muted small">(공개 사전학습 모델, 처음 한 번만 내려받아요)</span></figcaption>
      <div className="bar" style={{ maxWidth: 360 }}><i style={{ width: `${(l.done ? 1 : r) * 100}%`, background: '#3a6fd8' }} /></div>
      <p className="small">{l.done ? `${l.totalMB}MB · ${l.device ?? ''}${l.loadMs ? ` · 불러오기 ${(l.loadMs / 1000).toFixed(1)}초` : ''}` : `${l.loadedMB.toFixed(0)} / ${l.totalMB.toFixed(0)}MB`}</p>
    </figure>
  );
}

export function NextTokensView({ n }: { n: NonNullable<ModernResult['nextTokens']> }) {
  const max = Math.max(...n.items.map((x) => x.prob), 1e-6);
  return (
    <figure>
      <figcaption>“{n.prompt}” 다음에 올 토큰</figcaption>
      <table className="mini"><tbody>{n.items.map((x, i) => (
        <tr key={i}><td><code>{JSON.stringify(x.token)}</code></td><td><span className="bar" style={{ width: `${Math.max(2, (x.prob / max) * 180)}px` }} /> {pct(x.prob)}</td></tr>
      ))}</tbody></table>
    </figure>
  );
}

export function LlmTextView({ l }: { l: NonNullable<ModernResult['llmText']> }) {
  return (
    <figure>
      <figcaption>이어 쓴 글 {l.running && <span className="muted small">(쓰는 중…)</span>}</figcaption>
      <p className="llm-out"><b>{l.prompt}</b>{l.text}</p>
      {!l.running && l.tokensPerSec !== undefined && <p className="muted small">첫 토큰 {Math.round(l.firstTokenMs ?? 0)}ms · 초당 {l.tokensPerSec.toFixed(1)}토큰</p>}
    </figure>
  );
}

export function TranscriptsView({ list }: { list: NonNullable<ModernResult['transcripts']> }) {
  return (
    <figure>
      <figcaption>받아쓰기 결과 (whisper-tiny)</figcaption>
      <table className="mini"><tbody>{list.map((x, i) => (
        <tr key={i}><td>‘{x.word}’ {x.real ? '녹음' : '합성 소리'}</td><td>→ <b>{x.text || '(빈 글)'}</b></td><td className="muted">{Math.round(x.ms)}ms</td></tr>
      ))}</tbody></table>
      {list.some((x) => !x.real) && <p className="muted small">합성 소리는 말이 아니어서 엉뚱한 글이 나올 수 있어요 (환각).</p>}
    </figure>
  );
}
