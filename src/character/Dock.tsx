import { useEffect, useMemo, useRef, useState } from 'react';
import type { ResultState, RunStatus } from '../runner/runner';
import { charOn, type CharEvent } from './bus';
import { loadLines, pick, STICKY, type CharEventName, type CharLevel, type Lines, type Stage } from './events';
import { autoSpeak, speak } from '../components/speak';
import { getPrefs, ITEMS, onPrefs, setPrefs, systemReducedMotion, type CharPrefs } from './prefs';
import { EMPTY_SHAPE, GROWTH_NAMES, Robot, type CharShape, type CharState } from './Robot';

/** 작업대에 붙은 블록에서 캐릭터 모양을 읽는다 */
export interface BlockInfo { type: string; fields: Record<string, unknown> }
function shapeFromBlocks(blocks: BlockInfo[]): Omit<CharShape, 'growth' | 'data' | 'biased'> {
  const s = { ...EMPTY_SHAPE, rings: [] as CharShape['rings'] };
  for (const b of blocks) {
    const f = b.fields;
    if (b.type === 'model_layer') s.rings.push({ units: Number(f.UNITS) || 4, act: String(f.ACT ?? 'relu') });
    if (b.type === 'model_knn') s.friends = Number(f.K) || 0;
    if (b.type === 'model_tree') s.cards = Number(f.DEPTH) || 0;
    if (b.type === 'layer_conv' || b.type === 'model_cnn') s.lenses += Number(f.FILTERS) || 1;
    if (/dropout/.test(b.type)) s.dropout = true;
    if (b.type === 'data_normalize' || b.type === 'data_minmax') s.normalize = true;
    if (b.type === 'model_perceptron' && !s.rings.length) s.rings.push({ units: 1, act: 'step' });
  }
  return s;
}
const totalSteps = (blocks: BlockInfo[]) => {
  let t = 0;
  for (const b of blocks) {
    if (b.type === 'train_epochs') t += Number(b.fields.EPOCHS) || 0;
    if (b.type === 'flow_repeat') t += Number(b.fields.TIMES) || 0;
  }
  return t;
};
const bestScore = (m: Record<string, number>) => m.testAccuracy ?? m.valAccuracy ?? m.accuracy ?? m.trainAccuracy;

let audio: AudioContext | null = null;
function chirp(up: boolean) {
  try {
    audio ??= new AudioContext();
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.setValueAtTime(up ? 520 : 360, audio.currentTime);
    o.frequency.exponentialRampToValueAtTime(up ? 880 : 240, audio.currentTime + 0.18);
    g.gain.setValueAtTime(0.06, audio.currentTime); g.gain.exponentialRampToValueAtTime(0.0001, audio.currentTime + 0.25);
    o.connect(g).connect(audio.destination); o.start(); o.stop(audio.currentTime + 0.26);
  } catch { /* 소리 장치 없음 */ }
}

export function CharacterDock({ level, status, result, metrics, blocks, runs, stage }: {
  level: CharLevel; status: RunStatus; result: ResultState; metrics: Record<string, number>; blocks: BlockInfo[]; runs: number; stage?: Stage;
}) {
  const [prefs, setP] = useState<CharPrefs>(getPrefs);
  useEffect(() => onPrefs(setP), []);
  const [lines, setLines] = useState<Lines | null>(null);
  useEffect(() => { loadLines().then(setLines); }, []);
  const [flash, setFlash] = useState<{ state: CharState; say?: string; until: number } | null>(null);
  const [sticky, setSticky] = useState<{ state: CharState; say?: string } | null>(null);
  const [open, setOpen] = useState(false);
  const best = useRef<number | undefined>(undefined);
  const usedOnce = useRef(new Set<string>());
  // 무대 강도: 활동의 stage.intensity 가 있으면 그것 (normal = 중학교, light = 고등)
  const lv: CharLevel = stage?.intensity === 'strong' ? 'elementary' : stage?.intensity === 'normal' ? 'middle' : stage?.intensity === 'light' ? 'high' : level;
  const big = lv !== 'high';
  const huge = lv === 'elementary';
  const live = useRef({ prefs, lines, metrics, blocks, lv, stage });
  live.current = { prefs, lines, metrics, blocks, lv, stage };

  const fire = (ev: CharEventName, extra: { vars?: Record<string, string | number>; cap?: string; say?: string; strength?: 'mild' | 'strong' } = {}) => {
    const L = live.current;
    const r = pick(ev, { level: L.lv, lines: L.lines, stage: L.stage, metrics: L.metrics, blocks: L.blocks, vars: extra.vars, cap: extra.cap, strength: extra.strength, usedOnce: usedOnce.current });
    if (!r) return;
    const say = extra.say !== undefined && L.lv !== 'high' ? extra.say : r.say;
    if (say && L.lv === 'elementary' && autoSpeak()) speak(say);
    if (L.prefs.sound) { if (ev === 'goalDone' || ev === 'trainEnd' || ev === 'blockSnap') chirp(true); if (ev === 'diverged' || ev === 'runError') chirp(false); }
    if (STICKY.includes(ev)) setSticky({ state: r.state, say });
    else setFlash({ state: r.state, say, until: Date.now() + (say ? (L.lv === 'elementary' ? 4200 : 2800) : 1300) + (ev === 'goalDone' ? 800 : 0) });
  };

  // 활동을 열면 한 번 (중학교 무대)
  useEffect(() => {
    if (big && stage?.intro?.say) setFlash({ state: stage.intro.state ?? 'idle', say: stage.intro.say, until: Date.now() + 4000 });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => charOn((e: CharEvent) => {
    switch (e.kind) {
      case 'connect': if (!/^data_/.test(e.block)) fire('blockSnap'); break;
      case 'badDrop': fire('blockReject', { cap: e.cap }); break;
      case 'runStart': setSticky(null); setFlash(null); if (live.current.blocks.some((b) => /^train_/.test(b.type))) fire('trainStart'); break;
      case 'error': fire('runError'); break;
      case 'pass': {
        const name = e.unlocked ? ITEMS.find((i) => i.id === e.unlocked)?.name : undefined;
        fire('goalDone', name ? { say: `해냈다! 새 꾸미기 '${name}'을 받았어!` } : {});
        break;
      }
      case 'hint': fire('hint', { vars: { group: e.group ?? '왼쪽' } }); break;
      case 'predict': fire(e.correct ? 'predictRight' : 'predictWrong'); break;
      case 'signal': fire(e.signal, { strength: e.level }); break;
      default: break;
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }), []);

  // 데이터가 들어오면 가방에 담기
  const rows = result.dataset?.rows.length ?? 0;
  const lastRows = useRef(rows);
  useEffect(() => {
    if (rows && rows !== lastRows.current) fire('dataIn', { vars: { n: rows } });
    lastRows.current = rows;
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows]);

  // 실행이 끝나면 지표로 반응 (발산 · 과적합 · 편향 · 학습 끝)
  const lastRuns = useRef(runs);
  useEffect(() => {
    if (runs === lastRuns.current) return;
    lastRuns.current = runs;
    const sc = bestScore(metrics);
    if (sc != null) best.current = Math.max(best.current ?? 0, sc);
    // 기준은 엔진 v0.9.6 SIGNAL_THRESHOLDS 와 같다 (분류 틈 0.10/0.20, 회귀 손실비 2/4, 집단 차 0.10/0.20)
    const train = metrics.trainAccuracy, test = metrics.testAccuracy ?? metrics.valAccuracy;
    const gap = train != null && test != null ? train - test : undefined;
    const ratio = metrics.trainMse && metrics.testMse != null ? metrics.testMse / metrics.trainMse : undefined;
    const of: 'mild' | 'strong' | undefined = (gap ?? 0) >= 0.2 || (ratio ?? 0) >= 4 ? 'strong' : (gap ?? 0) >= 0.1 || (ratio ?? 0) >= 2 ? 'mild' : undefined;
    const gg = metrics.groupGap ?? 0;
    const bs: 'mild' | 'strong' | undefined = gg >= 0.2 ? 'strong' : gg >= 0.1 ? 'mild' : undefined;
    if (metrics.diverged) fire('diverged', { strength: 'strong' });
    else if (of) fire('overfit', { strength: of });
    else if (bs) fire('bias', { strength: bs });
    else if ((stage?.moments ?? []).some((m) => m.on === 'runEnd')) fire('runEnd');
    else if (blocks.some((b) => /^train_/.test(b.type))) fire('trainEnd');
    else fire('runEnd');
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runs]);

  useEffect(() => {
    if (!flash) return;
    const t = window.setTimeout(() => setFlash(null), Math.max(0, flash.until - Date.now()));
    return () => window.clearTimeout(t);
  }, [flash]);

  const shape = useMemo<CharShape>(() => {
    const base = shapeFromBlocks(blocks);
    const take = blocks.find((b) => b.type === 'data_take');
    const data = take ? Math.min(rows || Number(take.fields.N) || 0, Number(take.fields.N) || 0) : rows;
    const b = best.current;
    const growth: CharShape['growth'] = runs === 0 && b == null ? 0 : b == null ? 2 : b < 0.7 ? 1 : b < 0.9 ? 2 : 3;
    const total = totalSteps(blocks);
    const running = status === 'running' || status === 'stepping';
    const progress = running && total > 0 ? Math.min(1, result.history.length / total) : undefined;
    return { ...base, data, growth, biased: (metrics.groupGap ?? 0) >= 0.1, progress, item: prefs.equipped };
  }, [blocks, rows, result.history.length, status, runs, metrics, prefs.equipped]);

  if (prefs.off) {
    return <button className={`char-dock off lv-${lv}`} onClick={() => setPrefs({ off: false })} title="캐릭터 켜기" aria-label="캐릭터 켜기">🤖</button>;
  }
  const running = status === 'running' || status === 'stepping';
  let state: CharState = flash?.state ?? sticky?.state ?? (running ? 'think' : 'idle');
  if (running && !flash) {
    const h = result.history;
    const l0 = h[0]?.loss, l1 = h[h.length - 1]?.loss;
    if (l0 && l1 != null && l1 < l0 * 0.4) state = 'joy';
    if (h[h.length - 1]?.diverged) state = 'dizzy';
  }
  const say = flash?.say ?? (running ? undefined : sticky?.say);
  const still = prefs.reduceMotion || systemReducedMotion();
  return (
    <div className={`char-dock lv-${lv} ${still ? 'ch-still' : ''}`} aria-live="polite">
      {say && (huge
        ? <button className="char-bubble" onClick={() => speak(say)} title="눌러서 듣기">{say} <span aria-hidden>🔊</span></button>
        : <div className="char-bubble">{say}</div>)}
      <button className="char-btn" onClick={() => setOpen(!open)} aria-label="캐릭터 설정 열기" title={`블록이 · ${GROWTH_NAMES[shape.growth]} 단계`}>
        <Robot state={state} shape={shape} size={huge ? 176 : big ? 132 : 72} />
      </button>
      {open && (
        <div className="char-menu" role="dialog" aria-label="캐릭터 설정">
          <b>블록이 · {GROWTH_NAMES[shape.growth]} 단계</b>
          <p className="small muted">정확도가 오를수록 알 → 아기 → 학생 → 전문가로 자라요. 머리 위 고리·친구·카드·렌즈·가방은 지금 블록 설정을 그대로 보여 줘요.</p>
          <label><input type="checkbox" checked={prefs.reduceMotion} onChange={(e) => setPrefs({ reduceMotion: e.target.checked })} /> 움직임 줄이기</label>
          <label><input type="checkbox" checked={prefs.sound} onChange={(e) => setPrefs({ sound: e.target.checked })} /> 소리 켜기</label>
          <div className="char-items">
            <span className="small">꾸미기 ({prefs.unlocked.length}/{ITEMS.length})</span>
            <div>
              <button className={`chip ${!prefs.equipped ? 'on' : ''}`} onClick={() => setPrefs({ equipped: null })}>없음</button>
              {ITEMS.map((i) => <button key={i.id} className={`chip ${prefs.equipped === i.id ? 'on' : ''}`} disabled={!prefs.unlocked.includes(i.id)} title={prefs.unlocked.includes(i.id) ? '' : '도전 카드를 통과하면 열려요'} onClick={() => setPrefs({ equipped: i.id })}>{prefs.unlocked.includes(i.id) ? i.name : '🔒'}</button>)}
            </div>
          </div>
          <button className="btn ghost" onClick={() => { setPrefs({ off: true }); setOpen(false); }}>캐릭터 끄기</button>
        </div>
      )}
    </div>
  );
}
