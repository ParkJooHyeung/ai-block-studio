import type { ResultState } from '../runner/runner';

/** 중학교 M6: 오차 언덕 게임. 공(지금 모델)이 기울기 축 위 언덕을 따라 아래로 굴러간다. */
export function HillView({ h }: { h: NonNullable<ResultState['hill']> }) {
  const W = 460, H = 240, P = 34;
  const ws = h.curve.map((p) => p.w);
  const wMin = Math.min(...ws), wMax = Math.max(...ws);
  const losses = [...h.curve.map((p) => p.loss), ...h.trail.map((p) => p.loss)];
  const lMax = Math.max(...losses, 1e-9);
  const cap = Math.min(lMax, Math.max(...h.curve.map((p) => p.loss)) * 1.05);
  const x = (w: number) => P + ((w - wMin) / (wMax - wMin || 1)) * (W - 2 * P);
  const y = (l: number) => H - P - (Math.min(l, cap) / (cap || 1)) * (H - 2 * P);
  const line = h.curve.map((p, i) => `${i ? 'L' : 'M'}${x(p.w).toFixed(1)},${y(p.loss).toFixed(1)}`).join(' ');
  const fill = `${line} L${x(wMax)},${H - P} L${x(wMin)},${H - P} Z`;
  const near = Math.abs(h.ball.w - h.best.w) <= (wMax - wMin) * 0.03;
  const jumpy = h.trail.length > 3 && h.trail.slice(-4).some((p, i, a) => i > 0 && Math.sign(p.w - h.best.w) !== Math.sign(a[i - 1].w - h.best.w));
  const steps = Math.max(0, h.trail.length - 1);
  const msg = near ? '🎉 골짜기 바닥에 거의 다 왔어요! 오차가 가장 작은 곳이에요.'
    : jumpy ? '공이 골짜기를 건너뛰며 왔다 갔다 해요. 보폭(학습률)을 작게 해 보세요.'
      : steps === 0 ? '공이 아직 출발하지 않았어요. 한 걸음 학습을 반복하면 굴러가요.'
        : '공이 언덕 아래로 굴러가는 중이에요. 더 학습하면 바닥에 가까워져요.';
  return (
    <figure className="chart hill">
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: W, height: 'auto' }} role="img" aria-label="오차 언덕">
        <defs><linearGradient id="hillfill" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#bfe3b4" /><stop offset="1" stopColor="#eef8ea" /></linearGradient></defs>
        <path d={fill} fill="url(#hillfill)" />
        <path d={line} fill="none" stroke="#3b8a3a" strokeWidth={2.5} />
        <line x1={x(h.best.w)} x2={x(h.best.w)} y1={y(h.best.loss)} y2={y(h.best.loss) - 26} stroke="#c0392b" strokeWidth={2} />
        <path d={`M${x(h.best.w)},${y(h.best.loss) - 26} l14,5 l-14,5 Z`} fill="#e74c3c" />
        <text x={x(h.best.w) + 4} y={y(h.best.loss) + 16} fontSize={11} fill="#555">바닥</text>
        {h.trail.slice(0, -1).map((p, i) => <circle key={i} cx={x(p.w)} cy={y(p.loss) - 7} r={3} fill="#f39c12" opacity={0.25 + (0.6 * i) / Math.max(1, h.trail.length)} />)}
        <circle cx={x(h.ball.w)} cy={y(h.ball.loss) - 9} r={9} fill="#f39c12" stroke="#b9770e" strokeWidth={2} style={{ transition: 'cx .3s, cy .3s' }} />
        <text x={W / 2} y={H - 8} fontSize={12} textAnchor="middle" fill="#555">← 기울기 작게 · · · 기울기 크게 →</text>
        <text x={10} y={P - 12} fontSize={12} fill="#555">오차 ↑</text>
      </svg>
      <figcaption>{msg}<br /><span className="muted small">걸음 {steps}번{h.lr != null ? ` · 보폭(학습률) ${h.lr}` : ''} · 지금 오차 {h.ball.loss.toFixed(1)}</span></figcaption>
    </figure>
  );
}
