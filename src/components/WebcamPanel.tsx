import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import type { ImageInput, ModelHandle } from '../engine/types';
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

export function WebcamPanel({ classes, live }: { classes: string[]; live?: { model: ModelHandle; classNames: string[] } }) {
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

  return (
    <div className="webcam">
      <div className="cam-box">
        <video ref={video} muted playsInline width={224} height={168} />
        {!on && <button className="btn" onClick={start}>📷 웹캠 켜기</button>}
      </div>
      {err && <p className="error-text">{err}</p>}
      <p className="muted small">사진은 이 기기의 메모리에만 있고 어디로도 보내지 않아요. 새로고침하면 지워져요.</p>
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
