/**
 * 이 도구만의 로봇 학생 "블록이". 둥근 머리 화면, 안테나, 작은 몸통.
 * 표정 8종(state)과 모델 설정에 따른 모양(shape)을 SVG 부품으로 그린다.
 */
export type CharState = 'idle' | 'receive' | 'think' | 'joy' | 'puzzled' | 'dizzy' | 'panic' | 'celebrate';
export interface CharShape {
  /** 신경망 층: 뉴런 수, 활성화 */
  rings: { units: number; act: string }[];
  dropout: boolean;
  normalize: boolean;
  /** KNN 의 K */
  friends: number;
  /** 결정트리 깊이 */
  cards: number;
  /** CNN 필터 수 */
  lenses: number;
  /** 데이터 행 수 (가방 크기) */
  data: number;
  /** 0 알 · 1 아기 · 2 학생 · 3 전문가 */
  growth: 0 | 1 | 2 | 3;
  /** 치우친 데이터 (한쪽 색 안경) */
  biased: boolean;
  /** 학습 중 진행률 0~1 */
  progress?: number;
  /** 소품 */
  item?: string | null;
}
export const EMPTY_SHAPE: CharShape = { rings: [], dropout: false, normalize: false, friends: 0, cards: 0, lenses: 0, data: 0, growth: 1, biased: false };

const C = { body: '#7fb3f5', bodyDark: '#4d88d9', screen: '#1f2b45', glow: '#7ff0c8', cheek: '#ff9bb0', ink: '#1f2836' };

function Eyes({ s, lenses }: { s: CharState; lenses: number }) {
  const L = 62, R = 98, Y = 58;
  if (lenses > 0 && s !== 'dizzy' && s !== 'celebrate') {
    const n = Math.min(lenses, 5);
    return <g>{[L, R].map((x) => <g key={x}>{Array.from({ length: n }, (_, i) => <circle key={i} cx={x} cy={Y} r={4 + i * 2.2} fill="none" stroke={C.glow} strokeWidth={1.4} opacity={1 - i * 0.14} />)}<circle cx={x} cy={Y} r={2.5} fill={C.glow} /></g>)}</g>;
  }
  switch (s) {
    case 'joy': return <g stroke={C.glow} strokeWidth={4} fill="none" strokeLinecap="round"><path d={`M${L - 7},${Y + 3} Q${L},${Y - 7} ${L + 7},${Y + 3}`} /><path d={`M${R - 7},${Y + 3} Q${R},${Y - 7} ${R + 7},${Y + 3}`} /></g>;
    case 'celebrate': return <g fill={C.glow}>{[L, R].map((x) => <path key={x} d={`M${x},${Y - 9} L${x + 3},${Y - 2} L${x + 10},${Y - 2} L${x + 4},${Y + 3} L${x + 6},${Y + 10} L${x},${Y + 6} L${x - 6},${Y + 10} L${x - 4},${Y + 3} L${x - 10},${Y - 2} L${x - 3},${Y - 2} Z`} />)}</g>;
    case 'dizzy': return <g stroke={C.glow} strokeWidth={2.2} fill="none">{[L, R].map((x) => <path key={x} d={`M${x},${Y} m-1,0 a1,1 0 1,1 2,0 a3,3 0 1,1 -5,0 a5,5 0 1,1 9,0 a7,7 0 1,1 -13,0`} />)}</g>;
    case 'puzzled': return <g fill={C.glow}><circle cx={L} cy={Y} r={4} /><circle cx={R} cy={Y - 1} r={6.5} /></g>;
    case 'panic': return <g fill="none" stroke={C.glow} strokeWidth={2.5}><circle cx={L} cy={Y} r={7} /><circle cx={R} cy={Y} r={7} /><circle cx={L} cy={Y} r={2} fill={C.glow} /><circle cx={R} cy={Y} r={2} fill={C.glow} /></g>;
    case 'think': return <g fill={C.glow}><circle cx={L + 3} cy={Y - 4} r={5} /><circle cx={R + 3} cy={Y - 4} r={5} /></g>;
    case 'receive': return <g fill={C.glow}><circle cx={L - 3} cy={Y + 1} r={5.5} /><circle cx={R - 3} cy={Y + 1} r={5.5} /></g>;
    default: return <g fill={C.glow}><rect x={L - 5} y={Y - 6} width={10} height={12} rx={5} /><rect x={R - 5} y={Y - 6} width={10} height={12} rx={5} /></g>;
  }
}

function Mouth({ s }: { s: CharState }) {
  const Y = 74;
  switch (s) {
    case 'joy': case 'celebrate': return <path d={`M70,${Y} Q80,${Y + 10} 90,${Y}`} stroke={C.glow} strokeWidth={3} fill="none" strokeLinecap="round" />;
    case 'puzzled': return <path d={`M72,${Y + 3} Q78,${Y - 1} 84,${Y + 3} T94,${Y + 2}`} stroke={C.glow} strokeWidth={2.5} fill="none" />;
    case 'dizzy': return <path d={`M70,${Y + 2} q5,-5 10,0 t10,0`} stroke={C.glow} strokeWidth={2.5} fill="none" />;
    case 'panic': return <ellipse cx={80} cy={Y + 2} rx={5} ry={4} fill="none" stroke={C.glow} strokeWidth={2.5} />;
    case 'think': return <line x1={74} x2={86} y1={Y + 1} y2={Y + 1} stroke={C.glow} strokeWidth={3} strokeLinecap="round" />;
    default: return <path d={`M73,${Y} Q80,${Y + 5} 87,${Y}`} stroke={C.glow} strokeWidth={3} fill="none" strokeLinecap="round" />;
  }
}

/** 머리 위 빛나는 고리: 층마다 하나, 뉴런 수만큼 점. ReLU 는 꺾인 고리, 시그모이드·tanh 는 둥근 고리 */
function Rings({ rings, dropout }: { rings: CharShape['rings']; dropout: boolean }) {
  return (
    <g className="ch-rings">
      {rings.slice(0, 4).map((r, i) => {
        const y = 18 - i * 9, w = 34 + i * 6, dots = Math.max(1, Math.min(r.units, 10));
        const zig = r.act === 'relu';
        const path = zig ? `M${80 - w},${y} L${80 - w / 2},${y + 4} L80,${y - 2} L${80 + w / 2},${y + 4} L${80 + w},${y}` : `M${80 - w},${y} Q80,${y + 9} ${80 + w},${y}`;
        return (
          <g key={i}>
            <path d={path} fill="none" stroke="#ffd36b" strokeWidth={2} opacity={0.85} />
            {Array.from({ length: dots }, (_, k) => {
              const t = dots === 1 ? 0.5 : k / (dots - 1);
              const x = 80 - w + t * 2 * w;
              const yy = zig ? y + (Math.abs(((t * 4) % 2) - 1) * 6 - 2) : y + 9 * 2 * t * (1 - t) * 0.5 * 2 / 1;
              const off = dropout && k % 2 === 1;
              return <circle key={k} cx={x} cy={zig ? yy : y + 4.5 * 4 * t * (1 - t)} r={2.3} fill={off ? '#8a8a8a' : '#fff2b3'} opacity={off ? 0.35 : 1} className={off ? '' : 'ch-dot'} style={{ animationDelay: `${(k * 0.13 + i * 0.2).toFixed(2)}s` }} />;
            })}
          </g>
        );
      })}
    </g>
  );
}

function Item({ id }: { id?: string | null }) {
  switch (id) {
    case 'cap': return <g><path d="M48,34 Q80,6 112,34 Z" fill="#e74c3c" /><rect x={100} y={30} width={22} height={6} rx={3} fill="#c0392b" /></g>;
    case 'scarf': return <g><rect x={52} y={92} width={56} height={9} rx={4} fill="#e67e22" /><rect x={92} y={98} width={9} height={18} rx={3} fill="#d35400" /></g>;
    case 'star': return <path d="M108,112 l3,6 7,1 -5,5 1,7 -6,-3 -6,3 1,-7 -5,-5 7,-1 Z" fill="#f1c40f" stroke="#b7950b" />;
    case 'bow': return <g fill="#ff6fa8"><path d="M96,30 l-12,-8 0,16 Z" /><path d="M96,30 l12,-8 0,16 Z" /><circle cx={96} cy={30} r={3} /></g>;
    case 'headset': return <g fill="none" stroke="#34495e" strokeWidth={4}><path d="M44,56 Q44,22 80,22 Q116,22 116,56" /><rect x={38} y={50} width={10} height={16} rx={4} fill="#34495e" /><rect x={112} y={50} width={10} height={16} rx={4} fill="#34495e" /></g>;
    case 'cape': return <path d="M54,96 L40,150 L120,150 L106,96 Z" fill="#8e44ad" opacity={0.85} />;
    case 'flower': return <g><circle cx={80} cy={6} r={4} fill="#f1c40f" />{[0, 72, 144, 216, 288].map((a) => <circle key={a} cx={80 + 6 * Math.cos((a * Math.PI) / 180)} cy={6 + 6 * Math.sin((a * Math.PI) / 180)} r={3.5} fill="#ff8fb1" />)}</g>;
    case 'crown': return <path d="M58,30 L64,14 L72,26 L80,10 L88,26 L96,14 L102,30 Z" fill="#f4c542" stroke="#b7950b" />;
    default: return null;
  }
}

export function Robot({ state, shape, size = 120 }: { state: CharState; shape: CharShape; size?: number }) {
  const g = shape.growth;
  const scale = g === 0 ? 0.8 : g === 1 ? 0.88 : 1;
  const bag = shape.data > 0 ? Math.min(26, 8 + Math.log10(shape.data + 1) * 6) : 0;
  return (
    <svg className={`robot st-${state}`} viewBox="0 0 160 170" width={size} height={size * 170 / 160} role="img" aria-label={`로봇 블록이 (${STATE_NAMES[state]})`}>
      {/* 친구들 (KNN 의 K) */}
      {shape.friends > 0 && <g className="ch-friends">{Array.from({ length: Math.min(shape.friends, 10) }, (_, i) => {
        const a = Math.PI * (0.95 + (1.1 * i) / Math.max(1, Math.min(shape.friends, 10) - 1 || 1));
        return <g key={i}><circle cx={80 + 70 * Math.cos(a)} cy={140 + 22 * Math.sin(a)} r={7} fill="#c8d9f5" stroke={C.bodyDark} /><circle cx={80 + 70 * Math.cos(a) - 2} cy={139 + 22 * Math.sin(a)} r={1.2} fill={C.ink} /><circle cx={80 + 70 * Math.cos(a) + 2} cy={139 + 22 * Math.sin(a)} r={1.2} fill={C.ink} /></g>;
      })}{shape.friends > 10 && <text x={150} y={130} fontSize={11} textAnchor="end" fill={C.ink}>+{shape.friends - 10}</text>}</g>}
      <g className="ch-body" transform={`translate(${80 - 80 * scale},${170 - 170 * scale}) scale(${scale})`}>
        {shape.item === 'cape' && <Item id="cape" />}
        {/* 안테나 */}
        {g > 0 && <g className="ch-antenna"><line x1={80} y1={26} x2={80} y2={12} stroke={C.bodyDark} strokeWidth={3} /><circle cx={80} cy={10} r={5} fill={state === 'think' ? '#ffd36b' : '#ff7a7a'} /></g>}
        <Rings rings={shape.rings} dropout={shape.dropout} />
        {/* 몸통 */}
        <rect x={54} y={96} width={52} height={44} rx={16} fill={C.body} stroke={C.bodyDark} strokeWidth={2} />
        <circle cx={80} cy={116} r={6} fill={state === 'celebrate' || state === 'joy' ? '#7ff0c8' : '#d7ecff'} />
        {/* 팔 */}
        <path className="ch-arm-l" d="M54,104 Q40,112 42,124" stroke={C.bodyDark} strokeWidth={5} fill="none" strokeLinecap="round" />
        <path className="ch-arm-r" d={state === 'celebrate' ? 'M106,104 Q122,92 124,80' : 'M106,104 Q120,112 118,124'} stroke={C.bodyDark} strokeWidth={5} fill="none" strokeLinecap="round" />
        {/* 다리 */}
        <rect x={62} y={138} width={10} height={12} rx={4} fill={C.bodyDark} /><rect x={88} y={138} width={10} height={12} rx={4} fill={C.bodyDark} />
        {/* 질문 카드 (트리 깊이) */}
        {shape.cards > 0 && <g className="ch-cards">{Array.from({ length: Math.min(shape.cards, 8) }, (_, i) => <rect key={i} x={118 - i * 0.5} y={118 - i * 3.2} width={18} height={13} rx={2} fill="#fffbe6" stroke="#c9a227" />)}<text x={127} y={127 - Math.min(shape.cards, 8) * 3.2 + 3} fontSize={8} textAnchor="middle" fill="#8a6d00">?</text></g>}
        {/* 가방 (데이터 양) */}
        {bag > 0 && <g className="ch-bag"><rect x={30 - bag / 2} y={124 - bag * 0.6} width={bag} height={bag * 0.9} rx={4} fill="#c98b4f" stroke="#8d5a2b" /><path d={`M${30 - bag / 4},${124 - bag * 0.6} q${bag / 4},-6 ${bag / 2},0`} stroke="#8d5a2b" fill="none" strokeWidth={2} /></g>}
        {/* 머리 */}
        <rect x={40} y={28} width={80} height={66} rx={28} fill={C.body} stroke={C.bodyDark} strokeWidth={2} />
        <rect x={50} y={38} width={60} height={46} rx={18} fill={C.screen} />
        {shape.normalize && <rect x={42} y={36} width={76} height={6} rx={3} fill="#2ecc71" opacity={0.9} />}
        <Eyes s={state} lenses={shape.lenses} />
        <Mouth s={state} />
        {(state === 'joy' || state === 'celebrate') && <g fill={C.cheek} opacity={0.7}><circle cx={54} cy={74} r={4} /><circle cx={106} cy={74} r={4} /></g>}
        {state === 'panic' && <path d="M116,44 q4,8 0,10 q-4,-2 0,-10" fill="#8fd3ff" />}
        {state === 'puzzled' && <text x={124} y={38} fontSize={22} fontWeight={700} fill="#e67e22">?</text>}
        {shape.biased && <g><rect x={52} y={50} width={22} height={16} rx={5} fill="#ff6b6b" opacity={0.55} /><rect x={86} y={50} width={22} height={16} rx={5} fill="#ff6b6b" opacity={0.55} /><line x1={74} x2={86} y1={56} y2={56} stroke={C.ink} strokeWidth={2} /></g>}
        {g === 0 && <path d="M34,112 L46,100 L58,114 L70,100 L80,112 L90,100 L102,114 L114,100 L126,112 L126,160 Q80,176 34,160 Z" fill="#fff8e7" stroke="#d9c49a" strokeWidth={2} />}
        {g === 3 && <g><path d="M52,30 L80,18 L108,30 L80,42 Z" fill="#2c3e50" /><line x1={104} y1={31} x2={108} y2={44} stroke="#f1c40f" strokeWidth={2} /></g>}
        {g === 2 && !shape.item && <rect x={62} y={98} width={36} height={6} rx={3} fill="#3a6fd8" />}
        {shape.item && shape.item !== 'cape' && <Item id={shape.item} />}
        {/* 진행 막대 */}
        {shape.progress != null && <g><rect x={46} y={0} width={68} height={7} rx={3.5} fill="#e5eaf2" /><rect x={46} y={0} width={68 * Math.max(0, Math.min(1, shape.progress))} height={7} rx={3.5} fill="#2f9e64" /></g>}
      </g>
    </svg>
  );
}

export const STATE_NAMES: Record<CharState, string> = { idle: '기다리는 중', receive: '받는 중', think: '생각하는 중', joy: '기뻐요', puzzled: '갸웃', dizzy: '어지러워요', panic: '당황했어요', celebrate: '축하해요' };
export const GROWTH_NAMES = ['알', '아기', '학생', '전문가'];
