import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { soundFeatures, synthSound } from '../../engine/src';
import { CLASS_COLORS } from './charts';
import { soundKey, soundStore } from './sounds';

/** 소리 무늬: 특징 숫자를 막대로 */
function Pattern({ f, colour }: { f: number[]; colour: string }) {
  const mx = Math.max(...f.map((v) => Math.abs(v)), 1e-6);
  return <svg viewBox={`0 0 ${f.length * 6} 30`} className="snd-pattern" aria-hidden>{f.map((v, i) => <rect key={i} x={i * 6} y={30 - Math.abs(v) / mx * 28} width={5} height={Math.abs(v) / mx * 28} fill={colour} />)}</svg>;
}

const SYNTH: Record<string, 'clap' | 'whistle' | 'quiet'> = { 손뼉: 'clap', 휘파람: 'whistle', 조용함: 'quiet', '우~': 'whistle' };

/** E8 소리 예시: 마이크는 아이가 [마이크 켜기]를 눌렀을 때만 켠다 */
export function SoundPanel({ classes }: { classes: string[] }) {
  const [cls, setCls] = useState(classes[0] ?? '');
  const [test, setTest] = useState(false);
  const [on, setOn] = useState(false);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');
  const stream = useRef<MediaStream | null>(null);
  const ac = useRef<AudioContext | null>(null);
  useSyncExternalStore(soundStore.subscribe, () => classes.map((c) => `${soundStore.get(soundKey(c)).length}/${soundStore.get(soundKey(c, true)).length}`).join(','));
  useEffect(() => { if (!classes.includes(cls)) setCls(classes[0] ?? ''); }, [classes.join('|')]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => { stream.current?.getTracks().forEach((t) => t.stop()); ac.current?.close(); }, []);

  async function start() {
    try {
      stream.current = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false }, video: false });
      ac.current = new AudioContext();
      setOn(true); setMsg('');
    } catch { setMsg('마이크를 켤 수 없어요. 선생님이 [예시 소리 넣기]로 시연해도 돼요.'); }
  }
  function stop() { stream.current?.getTracks().forEach((t) => t.stop()); stream.current = null; setOn(false); }

  /** 1초 녹음 → 특징 17개 (원래 소리는 버린다) */
  async function record() {
    if (!stream.current || !ac.current || !cls) return;
    setBusy(true); setMsg('🔴 듣는 중… (1초)');
    const ctx = ac.current;
    const src = ctx.createMediaStreamSource(stream.current);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const chunks: Float32Array[] = [];
    const need = ctx.sampleRate;
    await new Promise<void>((res) => {
      let got = 0;
      proc.onaudioprocess = (e) => { const d = new Float32Array(e.inputBuffer.getChannelData(0)); chunks.push(d); got += d.length; if (got >= need) res(); };
      src.connect(proc); proc.connect(ctx.destination);
    });
    src.disconnect(); proc.disconnect();
    const all = new Float32Array(need); let o = 0;
    for (const c of chunks) { const n = Math.min(c.length, need - o); all.set(c.subarray(0, n), o); o += n; if (o >= need) break; }
    soundStore.add(soundKey(cls, test), soundFeatures(all, ctx.sampleRate));
    setBusy(false); setMsg(`'${cls}' ${test ? '시험' : '공부'} 소리 ${soundStore.get(soundKey(cls, test)).length}개`);
  }
  function synth() {
    const k = SYNTH[cls] ?? 'clap';
    const n = soundStore.get(soundKey(cls, test)).length;
    soundStore.add(soundKey(cls, test), soundFeatures(synthSound(k, { seed: (test ? 500 : 0) + n + 1, sampleRate: 16000 }), 16000));
    setMsg(`'${cls}' ${test ? '시험' : '공부'} 소리 ${n + 1}개 (예시 소리)`);
  }

  if (!classes.length) return <div className="draw-panel"><p className="muted">작업대에 <b>🎤 소리 예시 모으기</b> 블록을 놓고 이름(예: 손뼉)을 적으면 여기서 녹음할 수 있어요.</p></div>;
  return (
    <div className="draw-panel sound-panel">
      <div className="draw-modes" role="tablist">
        <button role="tab" aria-selected={!test} className={!test ? 'on' : ''} onClick={() => setTest(false)}>📚 공부 소리</button>
        <button role="tab" aria-selected={test} className={test ? 'on' : ''} onClick={() => setTest(true)}>🧪 시험 소리</button>
      </div>
      {!on ? <button className="btn run big" onClick={start}>🎤 마이크 켜기</button> : <button className="btn ghost big" onClick={stop}>마이크 끄기</button>}
      <p className="small">무슨 소리를 들려줄까요?</p>
      <div className="draw-classes">
        {classes.map((c, i) => (
          <button key={c} className={`big-chip ${cls === c ? 'on' : ''}`} style={{ borderColor: CLASS_COLORS[i % CLASS_COLORS.length] }} onClick={() => setCls(c)}>
            {c} <span className="muted small">{soundStore.get(soundKey(c, test)).length}</span>
          </button>
        ))}
      </div>
      <button className="btn run big" disabled={!on || busy} onClick={record}>{busy ? '듣는 중…' : `🔴 '${cls}' 1초 녹음하기`}</button>
      <button className="btn ghost" onClick={synth} title="마이크가 없거나 시끄러울 때 선생님 시연용">🔈 예시 소리 넣기</button>
      {msg && <p className="small">{msg}</p>}
      <div className="draw-thumbs">
        {classes.map((c, i) => (
          <div key={c} className="dt-row">
            <b className="small">{c}</b>
            <div className="dt-imgs">{soundStore.get(soundKey(c, test)).slice(-8).map((f, k) => <Pattern key={k} f={f} colour={CLASS_COLORS[i % CLASS_COLORS.length]} />)}</div>
            {soundStore.get(soundKey(c, test)).length > 0 && <button className="link small" onClick={() => soundStore.clear(soundKey(c, test))}>모두 지우기</button>}
          </div>
        ))}
      </div>
      <p className="muted small">소리는 숫자 무늬로만 바꿔 이 기기 메모리에 두고, 원래 소리는 저장하지 않아요. 새로고침하면 사라져요.</p>
    </div>
  );
}
