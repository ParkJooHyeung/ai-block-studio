import { useEffect, useRef, useState } from 'react';
import { getEngine } from '../engine';
import type { ImageInput } from '../engine/types';
import type { ResultState } from '../runner/runner';

function Pix({ img }: { img: ImageInput }) {
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = cv.current; if (!c) return;
    c.width = img.width; c.height = img.height;
    c.getContext('2d')!.putImageData(new ImageData(new Uint8ClampedArray(img.data), img.width, img.height), 0, 0);
  }, [img]);
  return <canvas ref={cv} className="card-pix" />;
}

const EMOJI: Record<string, string> = { 라임: '🍋', 강아지: '🐶', 새: '🐦', 개구리: '🐸', 물고기: '🐟', 고양이: '🐱', 사과: '🍎', 바나나: '🍌', 포도: '🍇', 공: '⚽', 동그라미: '⚪', 세모: '🔺', 네모: '⬛', 손뼉: '👏', 휘파람: '🎵', 조용함: '🤫' };

/** 초등 그림 카드: 예시마다 맞힘 ⭕ / 틀림 ❌, 개수로 말하기 */
export function CardsView({ c }: { c: NonNullable<ResultState['cards']> }) {
  return (
    <div className="cards-view">
      <h4>{c.on} {c.total}개 중 <b className="right-text">{c.right}개</b> 맞혔어요 {c.right === c.total ? '🎉' : ''}</h4>
      {c.mistakesOnly && <p className="small">{c.items.length ? `헷갈린 그림 ${c.items.length}장이에요. 왜 헷갈렸을까요?` : '틀린 그림이 하나도 없어요!'}</p>}
      <div className="pic-cards">
        {c.items.map((it, k) => (
          <div key={k} className={`pic-card ${it.ok ? 'ok' : 'no'}`} title={it.text}>
            <span className="pc-mark" aria-label={it.ok ? '맞힘' : '틀림'}>{it.ok ? '⭕' : '❌'}</span>
            {it.img ? <Pix img={it.img} /> : <span className="pc-emoji" aria-hidden>{it.card?.includes('초록') && it.truth === '사과' ? '🍏' : EMOJI[it.truth] ?? '🃏'}</span>}
            {it.card && <span className="pc-card small">{it.card}</span>}
            <span className="small">정답 <b>{it.truth}</b></span>
            <span className="small">블록이 <b>{it.pred}</b></span>
          </div>
        ))}
      </div>
    </div>
  );
}

/** E10 노이즈 그림판: 밝기 0~1 → 회색 칸 */
export function NoiseView({ n }: { n: NonNullable<ResultState['noisePic']> }) {
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = cv.current; if (!c) return;
    c.width = n.size; c.height = n.size;
    const img = new ImageData(n.size, n.size);
    n.frame.forEach((v, i) => { const g = Math.round(255 * (1 - Math.max(0, Math.min(1, v)))); img.data.set([g, g, g, 255], i * 4); });
    c.getContext('2d')!.putImageData(img, 0, 0);
  }, [n]);
  const left = Math.round((1 - n.step / Math.max(n.total, 1)) * 100);
  return (
    <div className="noise-view">
      <h4>{n.step === 0 ? '지지직 그림판이에요' : n.step >= n.total ? `다 지웠어요! '${n.name}' 그림이 나왔어요 🎉` : `${n.step}번 지웠어요`}</h4>
      <canvas ref={cv} className="noise-canvas" aria-label="잡음 그림판" />
      <div className="noise-bar"><span style={{ width: `${100 - left}%` }} /></div>
      <p className="small muted">남은 잡음 {left}% · 실제 AI 화가가 그린 것이 아니라 "잡음을 조금씩 지운다"는 생각을 보여 주는 그림이에요.</p>
    </div>
  );
}

export interface CardSortDef { bins: string[]; cards: { text: string; picture?: string; bin: string }[]; note?: string }
/** E11 정보 카드 나누기: 카드를 누르고 칸을 눌러 옮긴다 (터치 우선) */
export function CardSort({ def }: { def: CardSortDef }) {
  const [place, setPlace] = useState<Record<number, string>>({});
  const [sel, setSel] = useState<number | null>(null);
  const [checked, setChecked] = useState(false);
  const strict = def.bins[0];
  const ok = (i: number) => (place[i] === strict) === (def.cards[i].bin === strict);
  const all = def.cards.every((_, i) => place[i]);
  const right = def.cards.filter((_, i) => place[i] && ok(i)).length;
  const put = (bin: string) => { if (sel === null) return; setPlace({ ...place, [sel]: bin }); setSel(null); setChecked(false); };
  const Card = ({ i }: { i: number }) => (
    <button className={`sort-card ${sel === i ? 'on' : ''} ${checked && place[i] ? (ok(i) ? 'ok' : 'no') : ''}`} onClick={() => setSel(sel === i ? null : i)}>
      <span className="pc-emoji">{def.cards[i].picture}</span><span>{def.cards[i].text}</span>
      {checked && place[i] && <span className="pc-mark">{ok(i) ? '⭕' : '❌'}</span>}
    </button>
  );
  return (
    <div className="card-sort">
      <p className="small">카드를 누른 다음, 넣을 칸을 눌러요.</p>
      <div className="sort-pool">{def.cards.map((_, i) => !place[i] && <Card key={i} i={i} />)}</div>
      <div className="sort-bins">
        {def.bins.map((b) => (
          <div key={b} className={`sort-bin ${sel !== null ? 'ready' : ''}`} onClick={() => put(b)} role="button" tabIndex={0} onKeyDown={(e) => { if (e.key === 'Enter') put(b); }}>
            <b>{b}</b>
            <div className="sort-in">{def.cards.map((_, i) => place[i] === b && <Card key={i} i={i} />)}</div>
          </div>
        ))}
      </div>
      <div className="step-nav">
        <button className="btn ghost" onClick={() => { setPlace({}); setChecked(false); }}>처음부터</button>
        <button className="btn run big" disabled={!all} onClick={() => setChecked(true)}>다 나눴어요, 확인!</button>
      </div>
      {checked && <p className="draw-guess">{def.cards.length}장 중 <b>{right}장</b> 알맞게 나눴어요 {right === def.cards.length ? '🎉' : ''}</p>}
      {checked && <p className="small muted">'{def.bins[def.bins.length - 1]}' 칸은 정답이 하나가 아니에요. 왜 그렇게 나눴는지 친구와 이야기해 봐요.</p>}
    </div>
  );
}

/** E5 선 긋기 놀이: 점 그래프 위에 손가락으로 선을 긋고, AI의 선과 겹쳐 본다 */
export function LineGame({ ai }: { ai?: { w: number; b: number } }) {
  const [pts, setPts] = useState<{ x: number; y: number }[]>([]);
  const [line, setLine] = useState<[{ x: number; y: number }, { x: number; y: number }] | null>(null);
  const start = useRef<{ x: number; y: number } | null>(null);
  const [drag, setDrag] = useState<{ x: number; y: number } | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const [names, setNames] = useState(['기온(℃)', '아이스크림(개)']);
  useEffect(() => {
    getEngine().loadSample('icecream_days' as 'fruit').then((d) => { setPts(d.rows.map((r) => ({ x: r.x[0], y: r.y }))); setNames([d.features[0], d.label]); }).catch(() => {});
  }, []);
  const W = 360, H = 280, P = 36, X0 = 0, X1 = 36, Y0 = 0, Y1 = Math.max(80, ...pts.map((p) => p.y + 5));
  const sx = (x: number) => P + (x - X0) / (X1 - X0) * (W - P - 10);
  const sy = (y: number) => H - P - (y - Y0) / (Y1 - Y0) * (H - P - 10);
  const inv = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const px = (e.clientX - r.left) * W / r.width, py = (e.clientY - r.top) * H / r.height;
    return { x: X0 + (px - P) / (W - P - 10) * (X1 - X0), y: Y0 + (H - P - py) / (H - P - 10) * (Y1 - Y0) };
  };
  const mine = line && Math.abs(line[1].x - line[0].x) > 1 ? { w: (line[1].y - line[0].y) / (line[1].x - line[0].x), b: line[0].y - (line[1].y - line[0].y) / (line[1].x - line[0].x) * line[0].x } : null;
  const at = (l: { w: number; b: number }, x: number) => Math.round(l.w * x + l.b);
  const seg = (l: { w: number; b: number }) => ({ x1: sx(X0), y1: sy(l.b + l.w * X0), x2: sx(X1), y2: sy(l.b + l.w * X1) });
  return (
    <div className="line-game">
      <p className="small">점들 사이를 지나가게 손가락으로 선을 그어 봐요. 다시 그으면 새 선이 돼요.</p>
      <svg ref={svg} viewBox={`0 0 ${W} ${H}`} className="lg-svg" style={{ touchAction: 'none' }}
        onPointerDown={(e) => { (e.target as Element).setPointerCapture?.(e.pointerId); start.current = inv(e); setDrag(inv(e)); }}
        onPointerMove={(e) => { if (start.current) setDrag(inv(e)); }}
        onPointerUp={(e) => { if (start.current) { const a = start.current, b = inv(e); setLine(a.x <= b.x ? [a, b] : [b, a]); } start.current = null; setDrag(null); }}>
        <rect x={P} y={10} width={W - P - 10} height={H - P - 10} fill="#fbfcfe" stroke="#dde3ec" />
        {[0, 10, 20, 30].map((t) => <g key={t}><line x1={sx(t)} x2={sx(t)} y1={10} y2={H - P} stroke="#eef1f6" /><text x={sx(t)} y={H - P + 16} fontSize={12} textAnchor="middle">{t}</text></g>)}
        <line x1={sx(30)} x2={sx(30)} y1={10} y2={H - P} stroke="#e67e22" strokeDasharray="4 3" />
        <text x={W / 2} y={H - 4} fontSize={12} textAnchor="middle" fill="#555">{names[0]}</text>
        <text x={12} y={H / 2} fontSize={12} textAnchor="middle" fill="#555" transform={`rotate(-90 12 ${H / 2})`}>{names[1]}</text>
        {pts.map((p, i) => <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={5} fill="#3a6fd8" opacity={0.8} />)}
        {ai && <line {...seg(ai)} stroke="#2f9e64" strokeWidth={3} strokeDasharray="8 5" />}
        {mine && <line {...seg(mine)} stroke="#e74c3c" strokeWidth={4} strokeLinecap="round" />}
        {start.current && drag && <line x1={sx(start.current.x)} y1={sy(start.current.y)} x2={sx(drag.x)} y2={sy(drag.y)} stroke="#e74c3c" strokeWidth={4} opacity={0.6} />}
      </svg>
      <div className="lg-read">
        {mine ? <p>🔴 내 선: 30도면 약 <b>{at(mine, 30)}개</b> · 10도면 약 <b>{at(mine, 10)}개</b></p> : <p className="muted">아직 내 선이 없어요.</p>}
        {ai ? <p>🟢 AI의 선: 30도면 약 <b>{at(ai, 30)}개</b> · 10도면 약 <b>{at(ai, 10)}개</b></p> : <p className="muted small">'공부하기'와 'AI의 선 그리기'를 붙여 실행하면 AI의 선이 겹쳐 보여요.</p>}
      </div>
    </div>
  );
}
