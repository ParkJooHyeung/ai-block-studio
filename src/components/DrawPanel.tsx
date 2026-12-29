import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import type { ImageInput, ModelHandle } from '../engine/types';
import { CLASS_COLORS, ProbBars } from './charts';
import { photoStore } from './photos';

/** 그린 그림은 photoStore 에 'draw:이름' 으로 둔다 (메모리에만, 새로고침하면 사라진다) */
export const drawKey = (name: string, test = false) => `${test ? 'drawtest' : 'draw'}:${name}`;
const SIZE = 112; // 엔진이 그린 부분만 잘라 16×16 으로 바꾼다 (v0.9.7)
const VIEW = 280;

function snapshot(cv: HTMLCanvasElement): { img: ImageInput; thumb: string; ink: number } {
  const c = document.createElement('canvas');
  c.width = SIZE; c.height = SIZE;
  const x = c.getContext('2d', { willReadFrequently: true })!;
  x.fillStyle = '#fff'; x.fillRect(0, 0, SIZE, SIZE);
  x.drawImage(cv, 0, 0, SIZE, SIZE);
  const d = x.getImageData(0, 0, SIZE, SIZE);
  let ink = 0;
  for (let i = 0; i < d.data.length; i += 16) if (d.data[i] < 128) ink++;
  return { img: { width: SIZE, height: SIZE, data: d.data }, thumb: c.toDataURL('image/png'), ink };
}

/** 터치·마우스로 그리는 판 */
function Pad({ onReady, onStroke }: { onReady(cv: HTMLCanvasElement): void; onStroke?(): void }) {
  const cv = useRef<HTMLCanvasElement>(null);
  const drawing = useRef(false);
  useEffect(() => {
    const c = cv.current!;
    const x = c.getContext('2d')!;
    x.fillStyle = '#fff'; x.fillRect(0, 0, VIEW, VIEW);
    onReady(c);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const pos = (e: React.PointerEvent) => { const r = cv.current!.getBoundingClientRect(); return [(e.clientX - r.left) * VIEW / r.width, (e.clientY - r.top) * VIEW / r.height]; };
  return (
    <canvas ref={cv} width={VIEW} height={VIEW} className="draw-pad" aria-label="그림 그리는 판"
      onPointerDown={(e) => { drawing.current = true; (e.target as HTMLCanvasElement).setPointerCapture(e.pointerId); const [px, py] = pos(e); const x = cv.current!.getContext('2d')!; x.beginPath(); x.moveTo(px, py); x.lineTo(px + 0.1, py); x.lineWidth = 14; x.lineCap = 'round'; x.lineJoin = 'round'; x.strokeStyle = '#111'; x.stroke(); }}
      onPointerMove={(e) => { if (!drawing.current) return; const [px, py] = pos(e); const x = cv.current!.getContext('2d')!; x.lineTo(px, py); x.stroke(); }}
      onPointerUp={() => { drawing.current = false; onStroke?.(); }}
      onPointerCancel={() => { drawing.current = false; }} />
  );
}
function clear(c: HTMLCanvasElement | null) { if (!c) return; const x = c.getContext('2d')!; x.fillStyle = '#fff'; x.fillRect(0, 0, VIEW, VIEW); }

export function DrawPanel({ classes, live }: { classes: string[]; live?: { model: ModelHandle; classNames: string[] } }) {
  const pad = useRef<HTMLCanvasElement | null>(null);
  const [cls, setCls] = useState(classes[0] ?? '');
  const [msg, setMsg] = useState('');
  const [mode, setMode] = useState<'collect' | 'guess'>(live ? 'guess' : 'collect');
  const [probs, setProbs] = useState<number[]>([]);
  const [test, setTest] = useState(false);
  useSyncExternalStore(photoStore.subscribe, () => classes.map((c) => `${photoStore.get(drawKey(c)).length}/${photoStore.get(drawKey(c, true)).length}`).join(','));
  useEffect(() => { if (!classes.includes(cls)) setCls(classes[0] ?? ''); }, [classes.join('|')]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (live) setMode('guess'); }, [live]);

  function add() {
    if (!pad.current || !cls) return;
    const s = snapshot(pad.current);
    if (s.ink < 30) { setMsg('조금 더 크게 그려 주세요.'); return; }
    photoStore.add(drawKey(cls, test), s.img, s.thumb);
    setMsg(`'${cls}' ${test ? '시험' : '공부'} 그림 ${photoStore.get(drawKey(cls, test)).length}장`);
    clear(pad.current);
  }
  async function guess() {
    if (!pad.current || !live) return;
    const s = snapshot(pad.current);
    if (s.ink < 30) return;
    try { const p = await live.model.predict(s.img); setProbs(p.probs ?? []); } catch (e) { setMsg(`맞히기 오류: ${(e as Error).message}`); }
  }
  const top = probs.length ? probs.indexOf(Math.max(...probs)) : -1;

  if (!classes.length) return <div className="draw-panel"><p className="muted">작업대에 <b>✏️ 그림 예시 모으기</b> 블록을 놓고 이름(예: 동그라미)을 적으면 여기서 그릴 수 있어요.</p></div>;
  return (
    <div className="draw-panel">
      <div className="draw-modes" role="tablist">
        <button role="tab" aria-selected={mode === 'collect'} className={mode === 'collect' ? 'on' : ''} onClick={() => setMode('collect')}>✏️ 예시 그리기</button>
        <button role="tab" aria-selected={mode === 'guess'} className={mode === 'guess' ? 'on' : ''} disabled={!live} onClick={() => setMode('guess')} title={live ? '' : '학습하고 ▶ 실행하면 열려요'}>🤖 맞혀 보기</button>
      </div>
      <div className="draw-row">
        <Pad onReady={(c) => { pad.current = c; }} onStroke={mode === 'guess' ? guess : undefined} />
        <div className="draw-side">
          {mode === 'collect' ? (
            <>
              <div className="draw-modes small-modes">
                <button className={!test ? 'on' : ''} onClick={() => setTest(false)}>📚 공부 그림</button>
                <button className={test ? 'on' : ''} onClick={() => setTest(true)}>🧪 시험 그림</button>
              </div>
              <p className="small">무엇을 그렸나요?</p>
              <div className="draw-classes">
                {classes.map((c, i) => (
                  <button key={c} className={`big-chip ${cls === c ? 'on' : ''}`} style={{ borderColor: CLASS_COLORS[i % CLASS_COLORS.length] }} onClick={() => setCls(c)}>
                    {c} <span className="muted small">{photoStore.get(drawKey(c, test)).length}</span>
                  </button>
                ))}
              </div>
              <button className="btn run big" onClick={add}>＋ '{cls}' {test ? '시험' : '공부'} 그림으로 넣기</button>
              <button className="btn ghost big" onClick={() => clear(pad.current)}>지우기</button>
            </>
          ) : (
            <>
              <p className="small">판에 그리면 블록이가 맞혀요.</p>
              {top >= 0 && <p className="draw-guess">블록이 생각: <b>{live!.classNames[top]}</b></p>}
              {probs.length > 0 && <ProbBars names={live!.classNames} probs={probs} />}
              <button className="btn ghost big" onClick={() => { clear(pad.current); setProbs([]); }}>지우기</button>
            </>
          )}
          {msg && <p className="small">{msg}</p>}
        </div>
      </div>
      {[false, true].map((t) => (
        <div key={String(t)} className="draw-thumbs">
          <b className="small">{t ? '🧪 시험 그림' : '📚 공부 그림'}</b>
          {classes.map((c) => (
            <div key={c} className="dt-row">
              <span className="small">{c}</span>
              <div className="dt-imgs">{photoStore.thumbs(drawKey(c, t)).map((u, k) => <img key={k} src={u} alt="" />)}</div>
              {photoStore.get(drawKey(c, t)).length > 0 && <button className="link small" onClick={() => photoStore.clear(drawKey(c, t))}>모두 지우기</button>}
            </div>
          ))}
        </div>
      ))}
      <p className="muted small">그림은 이 기기 메모리에만 있고, 새로고침하면 사라져요.</p>
    </div>
  );
}
