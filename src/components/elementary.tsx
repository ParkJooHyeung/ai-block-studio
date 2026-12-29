import { useEffect, useRef } from 'react';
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
