import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import type { Box, ImageInput, ModelHandle } from '../engine/types';
import { getEngine } from '../engine';
import { CLASS_COLORS } from './charts';
import { ProbBars } from './charts';
import { photoStore } from './photos';

const SIZE = 224;

function grab(video: HTMLVideoElement, canvas: HTMLCanvasElement): { img: ImageInput; thumb: string } {
  canvas.width = SIZE; canvas.height = SIZE;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  const s = Math.min(video.videoWidth, video.videoHeight);
  // 가운데 정사각형을 잘라 좌우 반전 없이 담는다
  ctx.drawImage(video, (video.videoWidth - s) / 2, (video.videoHeight - s) / 2, s, s, 0, 0, SIZE, SIZE);
  const d = ctx.getImageData(0, 0, SIZE, SIZE);
  return { img: { width: SIZE, height: SIZE, data: d.data }, thumb: canvas.toDataURL('image/jpeg', 0.5) };
}

/** 화면 전체(자르지 않음) → ImageInput: 탐지용 */
function grabFull(video: HTMLVideoElement, canvas: HTMLCanvasElement): ImageInput {
  const w = video.videoWidth, h = video.videoHeight;
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(video, 0, 0, w, h);
  return { width: w, height: h, data: ctx.getImageData(0, 0, w, h).data };
}

function drawBoxes(cv: HTMLCanvasElement | null, boxes: Box[], w: number, h: number) {
  if (!cv) return;
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d')!;
  ctx.clearRect(0, 0, w, h);
  ctx.lineWidth = 2; ctx.font = '12px sans-serif';
  boxes.forEach((b) => {
    const col = CLASS_COLORS[b.cls % CLASS_COLORS.length];
    ctx.strokeStyle = col; ctx.strokeRect(b.x * w, b.y * h, b.w * w, b.h * h);
    const t = `${b.label ?? b.cls} ${b.score !== undefined ? Math.round(b.score * 100) + '%' : ''}`;
    const tw = ctx.measureText(t).width + 6;
    ctx.fillStyle = col; ctx.fillRect(b.x * w, Math.max(0, b.y * h - 15), tw, 15);
    ctx.fillStyle = '#fff'; ctx.fillText(t, b.x * w + 3, Math.max(11, b.y * h - 3));
  });
}

/** 사진 파일 → ImageInput (웹캠이 없거나 막힌 기기용) */
async function fromFile(f: File, canvas: HTMLCanvasElement) {
  const bmp = await createImageBitmap(f);
  canvas.width = SIZE; canvas.height = SIZE;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  const s = Math.min(bmp.width, bmp.height);
  ctx.drawImage(bmp, (bmp.width - s) / 2, (bmp.height - s) / 2, s, s, 0, 0, SIZE, SIZE);
  const d = ctx.getImageData(0, 0, SIZE, SIZE);
  return { img: { width: SIZE, height: SIZE, data: d.data }, thumb: canvas.toDataURL('image/jpeg', 0.5) };
}

export function WebcamPanel({ classes, live, detect }: { classes: string[]; live?: { model: ModelHandle; classNames: string[] }; detect?: { score: number; iou: number } }) {
  const overlay = useRef<HTMLCanvasElement>(null);
  const [detInfo, setDetInfo] = useState('');
  const [detShot, setDetShot] = useState<{ url: string; boxes: Box[] } | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(document.createElement('canvas'));
  const [on, setOn] = useState(false);
  const [err, setErr] = useState('');
  const [probs, setProbs] = useState<number[]>([]);
  const [shot, setShot] = useState('');
  const holding = useRef<string | null>(null);
  useSyncExternalStore(photoStore.subscribe, () => classes.map((c) => photoStore.get(c).length).join(','));

  async function start() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
      if (video.current) { video.current.srcObject = stream; await video.current.play(); }
      setOn(true); setErr('');
    } catch {
      setErr('웹캠을 켤 수 없어요. 카메라 권한을 확인하거나, 분류마다 [사진 파일 올리기]로 사진을 넣어 주세요.');
    }
  }
  useEffect(() => () => {
    const s = video.current?.srcObject as MediaStream | null;
    s?.getTracks().forEach((t) => t.stop());
  }, []);

  // 버튼을 누르고 있는 동안 0.15초마다 찍기
  useEffect(() => {
    if (!on) return;
    const t = setInterval(() => {
      const name = holding.current;
      if (name && video.current) { const g = grab(video.current, canvas.current); photoStore.add(name, g.img, g.thumb); }
    }, 150);
    return () => clearInterval(t);
  }, [on]);

  // 실시간 예측
  useEffect(() => {
    if (!on || !live) return;
    let stop = false;
    const loop = async () => {
      while (!stop) {
        if (video.current && video.current.videoWidth) {
          try { const p = await live.model.predict(grab(video.current, canvas.current).img); setProbs(p.probs ?? []); } catch { /* 무시 */ }
        }
        await new Promise((r) => setTimeout(r, 250));
      }
    };
    loop();
    return () => { stop = true; };
  }, [on, live]);

  // 실시간 탐지 (YOLOX)
  useEffect(() => {
    if (!on || !detect) return;
    let stop = false;
    const loop = async () => {
      while (!stop) {
        const v = video.current;
        if (v && v.videoWidth) {
          try {
            const r = await getEngine().detect!(grabFull(v, canvas.current), { score: detect.score, iou: detect.iou });
            if (stop) break;
            drawBoxes(overlay.current, r.boxes, v.clientWidth, v.clientHeight);
            setDetInfo(`${r.boxes.length}개 찾음 · ${Math.round(r.ms)}ms · ${r.boxes.map((b) => b.label).filter(Boolean).slice(0, 5).join(', ')}`);
          } catch (e) { setErr(`탐지 오류: ${(e as Error).message}`); break; }
        }
        await new Promise((r) => setTimeout(r, 120));
      }
    };
    loop();
    return () => { stop = true; };
  }, [on, detect]);

  return (
    <div className="webcam">
      <div className="cam-box">
        <video ref={video} muted playsInline width={detect ? 320 : 224} height={detect ? 240 : 168} />
        {detect && <canvas ref={overlay} className="cam-overlay" />}
        {!on && <button className="btn" onClick={start}>📷 웹캠 켜기</button>}
      </div>
      {err && <p className="error-text">{err}</p>}
      <p className="muted small">사진은 이 기기의 메모리에만 있고 어디로도 보내지 않아요. 새로고침하면 지워져요.</p>
      {detect && (
        <div className="live">
          <h4>실시간 물체 탐지 (YOLOX-nano)</h4>
          <p className="small">신뢰도 기준 {detect.score} · 겹침 정리 IoU {detect.iou} {detInfo && <><br /><b>{detInfo}</b></>}</p>
          {!on && <p className="muted small">위의 [웹캠 켜기]를 누르면 화면에서 물체를 계속 찾아요. 웹캠이 없으면 사진으로 해 볼 수 있어요.</p>}
          <label className="btn ghost">사진으로 탐지해 보기
            <input type="file" accept="image/*" hidden onChange={async (e) => {
              const f = e.target.files?.[0]; e.target.value = '';
              if (!f) return;
              try {
                const bmp = await createImageBitmap(f);
                const c = canvas.current; c.width = bmp.width; c.height = bmp.height;
                const ctx = c.getContext('2d', { willReadFrequently: true })!; ctx.drawImage(bmp, 0, 0);
                const r = await getEngine().detect!({ width: bmp.width, height: bmp.height, data: ctx.getImageData(0, 0, bmp.width, bmp.height).data }, { score: detect.score, iou: detect.iou });
                setDetShot({ url: URL.createObjectURL(f), boxes: r.boxes });
                setDetInfo(`${r.boxes.length}개 찾음 · ${Math.round(r.ms)}ms`);
              } catch { setErr('이 파일로는 탐지할 수 없어요. 사진 파일을 골라 주세요.'); }
            }} />
          </label>
          {detShot && <div className="cam-box"><img className="shot-big" src={detShot.url} alt="탐지한 사진" onLoad={(ev) => { const im = ev.currentTarget; drawBoxes(im.nextElementSibling as HTMLCanvasElement, detShot.boxes, im.clientWidth, im.clientHeight); }} /><canvas className="cam-overlay" /></div>}
        </div>
      )}
      {live && (
        <div className="live">
          <h4>실시간 예측</h4>
          {!on && <p className="muted small">위의 [웹캠 켜기]를 누르면 화면을 계속 예측해요. 웹캠이 없으면 사진 한 장으로 예측해 볼 수 있어요.</p>}
          <label className="btn ghost">사진으로 예측해 보기
            <input type="file" accept="image/*" hidden onChange={async (e) => {
              const f = e.target.files?.[0]; e.target.value = '';
              if (!f) return;
              try { const g = await fromFile(f, canvas.current); setShot(g.thumb); const p = await live.model.predict(g.img); setProbs(p.probs ?? []); } catch { setErr('이 파일로는 예측할 수 없어요. 사진 파일을 골라 주세요.'); }
            }} />
          </label>
          {shot && !on && <img className="shot" src={shot} alt="예측한 사진" />}
          <ProbBars names={live.classNames} probs={probs} />
        </div>
      )}
      {!classes.length && <p className="muted">작업대에 '웹캠으로 [ ] 사진 모으기' 블록을 놓으면 여기에 분류가 생겨요.</p>}
      {classes.map((c) => (
        <div className="basket" key={c}>
          <div className="basket-head">
            <b>{c}</b> <span className="muted">{photoStore.get(c).length}장</span>
            <button className="btn" disabled={!on}
              onPointerDown={() => (holding.current = c)} onPointerUp={() => (holding.current = null)} onPointerLeave={() => (holding.current = null)}
              onKeyDown={(e) => { if (e.key === ' ' || e.key === 'Enter') holding.current = c; }} onKeyUp={() => (holding.current = null)}>
              누르고 있으면 찍기
            </button>
            <label className="btn ghost">사진 파일 올리기
              <input type="file" accept="image/*" multiple hidden onChange={async (e) => {
                for (const f of Array.from(e.target.files ?? [])) { try { const g = await fromFile(f, canvas.current); photoStore.add(c, g.img, g.thumb); } catch { /* 이미지가 아니면 건너뜀 */ } }
                e.target.value = '';
              }} />
            </label>
            <button className="btn ghost" onClick={() => photoStore.clear(c)}>비우기</button>
          </div>
          <div className="thumbs">{photoStore.thumbs(c).slice(-24).map((t, i) => <img key={i} src={t} alt="" />)}</div>
        </div>
      ))}
    </div>
  );
}
