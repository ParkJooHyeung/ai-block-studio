/**
 * 5단원 강화학습 블록 (엔진 v0.9.1 rl*). 학습 결과(Q, 정책 가중치, 가치 표)는 ctx 에 두고 다음 블록에 넘긴다.
 */
import { rawEngine } from '../engine';
import type { PlanStep } from './plan';
import type { TrackCtx, TrackHooks } from './track';

/* eslint-disable @typescript-eslint/no-explicit-any */
type AnyEngine = Record<string, (...a: any[]) => Promise<any>>;

export type GridFrame = { state: [number, number]; action: number; reward: number };
export type PoleFrame = { state: number[]; action: number; reward: number; probs: number[] };
export type TttFrame = { board: number[]; move: number; player: number };

/** 결과 칸: 강화학습 무대 */
export interface RLView {
  kind: 'bandit' | 'grid' | 'cartpole' | 'ttt';
  // 밴딧
  arms?: number[];
  eps?: number;
  bandit?: {
    values: number[]; counts: number[]; totalReward: number; bestArmRate: number; regret: number;
    frames: { step: number; action: number; reward: number; explore: boolean; total: number }[];
    valueHistory: { step: number; values: number[] }[];
  };
  // 격자
  map?: string[];
  reward?: { step: number; goal: number; coin: number };
  Q?: number[][][];
  gridHistory?: { episode: number; reached: boolean; steps: number; coins: number; return: number }[];
  gridEval?: { successRate: number; avgSteps: number | null; coinsPerRun: number; return: number; path: [number, number][]; frames: GridFrame[] };
  // 막대
  poleHistory?: { episode: number; return: number }[];
  recentReturn?: number;
  poleEval?: { avgReturn: number; returns: number[]; frames: PoleFrame[] };
  // 틱택토
  V?: Record<string, number>;
  tttHistory?: { games: number; xWin: number; oWin: number; draw: number }[];
  states?: number;
  tttEval?: { winRate: number; lossRate: number; drawRate: number; games: number; side: 'first' | 'second'; frames: TttFrame[] };
  /** 어떤 그림을 보일지 */
  show: { rewards?: boolean; values?: boolean; q?: boolean; episode?: boolean; returns?: boolean; play?: boolean };
}

interface RLCtx {
  kind?: RLView['kind'];
  arms?: number;
  agent?: Record<string, number | string>;
  grid?: { map: string; step: number; goal: number; coin: number };
  trained?: boolean;
  evaluated?: boolean;
  Q?: number[][][];
  weights?: unknown;
  V?: Record<string, number>;
}

const MAPS: Record<string, string[]> = {
  maze7: ['S..#...', '.#.#.#.', '.#...#.', '.####..', '...#.#.', '##.#.#.', '...#..G'],
  coin5: ['S.#.C', '.##.#', '....#', '#.#..', '..#.G'],
};
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function eng(h: TrackHooks, s: PlanStep): AnyEngine {
  const e = rawEngine() as AnyEngine | null;
  if (!e || typeof e.rlBandit !== 'function') h.fail(s, '이 블록은 새 엔진에서만 돌아가요. 주소에서 ?engine=mock 을 지우고 다시 열어 주세요.');
  return e as AnyEngine;
}

export async function execRL(s: PlanStep, t: TrackCtx & { rl?: RLCtx }, h: TrackHooks): Promise<boolean> {
  const a = s.args;
  const r = (t.rl ??= {});
  const m = t.trackMetrics;
  const view = (fn: (v: RLView) => Partial<RLView>) =>
    h.panel((p) => {
      const cur = (p as { rl?: RLView }).rl;
      const base: RLView = cur && cur.kind === r.kind ? cur : { kind: r.kind!, show: {} };
      const next = { ...base, ...fn(base) };
      return { ...p, rl: next, focus: 'chart' };
    });
  const needKind = (k: RLView['kind'], what: string) => {
    if (r.kind !== k) h.fail(s, `먼저 ${what} 블록이 있어야 해요.`);
  };
  const needTrained = () => {
    if (!r.trained) h.fail(s, '먼저 학습(해 보기) 블록이 있어야 해요.');
  };
  const show = (k: keyof RLView['show']) => view((v) => ({ show: { ...v.show, [k]: true } }));

  switch (s.op) {
    // ---------- 환경 ----------
    case 'env_bandit': {
      Object.assign(r, { kind: 'bandit', arms: Number(a.ARMS), agent: undefined, trained: false });
      h.preview(s.id, `머신 ${r.arms}대`);
      view(() => ({ arms: undefined, bandit: undefined, show: {} }));
      return true;
    }
    case 'env_grid': {
      const g = { map: String(a.MAP), step: Number(a.STEP), goal: Number(a.GOAL), coin: Number(a.COIN) };
      Object.assign(r, { kind: 'grid', grid: g, agent: undefined, trained: false });
      const mp = MAPS[g.map] ?? MAPS.maze7;
      h.preview(s.id, `${mp.length}×${mp[0].length} · 벽 ${mp.join('').split('#').length - 1}칸`);
      view(() => ({ map: mp, reward: { step: g.step, goal: g.goal, coin: g.coin }, Q: undefined, gridHistory: undefined, gridEval: undefined, show: {} }));
      m.coinReward = g.coin;
      return true;
    }
    case 'env_cartpole': {
      Object.assign(r, { kind: 'cartpole', agent: undefined, trained: false });
      h.preview(s.id, '최대 200점');
      view(() => ({ poleHistory: undefined, poleEval: undefined, show: {} }));
      return true;
    }
    case 'env_tictactoe': {
      Object.assign(r, { kind: 'ttt', agent: undefined, trained: false });
      h.preview(s.id, '3×3 판');
      view(() => ({ V: undefined, tttHistory: undefined, tttEval: undefined, show: {} }));
      return true;
    }
    // ---------- 에이전트 ----------
    case 'agent_epsilon':
      needKind('bandit', '슬롯머신');
      r.agent = { eps: Number(a.EPS), init: Number(a.INIT) };
      return true;
    case 'agent_q':
      needKind('grid', '미로');
      r.agent = { alpha: Number(a.ALPHA), gamma: Number(a.GAMMA), eps: Number(a.EPS) };
      return true;
    case 'agent_policy':
      needKind('cartpole', '막대 세우기');
      r.agent = { units: Number(a.UNITS) };
      return true;
    case 'agent_value':
      needKind('ttt', '틱택토');
      r.agent = { alpha: Number(a.ALPHA), eps: Number(a.EPS) };
      return true;
    // ---------- 학습 ----------
    case 'run_steps': {
      needKind('bandit', '슬롯머신');
      if (!r.agent) h.fail(s, '먼저 에이전트 블록이 있어야 해요.');
      const o = await eng(h, s).rlBandit({ arms: r.arms, eps: r.agent.eps, init: r.agent.init, steps: Number(a.STEPS), seed: h.seed });
      r.trained = true;
      Object.assign(m, { totalReward: o.totalReward, bestArmRate: o.bestArmRate, regret: o.regret });
      h.preview(s.id, `보상 ${o.totalReward} · 최고 머신 ${pct(o.bestArmRate)}`);
      view(() => ({ arms: o.arms, eps: Number(r.agent!.eps), bandit: o }));
      return true;
    }
    case 'train_episodes': {
      needKind('grid', '미로');
      if (!r.agent) h.fail(s, '먼저 Q-러닝 에이전트 블록이 있어야 해요.');
      const o = await eng(h, s).rlGridTrain({ ...r.grid, ...r.agent, episodes: Number(a.EPISODES), seed: h.seed });
      Object.assign(r, { trained: true, evaluated: false, Q: o.Q });
      m.episodes = o.episodes;
      const last = o.history.slice(-10);
      h.preview(s.id, `마지막 10판 도착 ${last.filter((x: { reached: boolean }) => x.reached).length}/${last.length}`);
      view(() => ({ map: o.map, Q: o.Q, gridHistory: o.history, gridEval: undefined }));
      return true;
    }
    case 'train_policy_gradient': {
      needKind('cartpole', '막대 세우기');
      if (!r.agent) h.fail(s, '먼저 정책 신경망 블록이 있어야 해요.');
      const o = await eng(h, s).rlCartpoleTrain({ units: r.agent.units, episodes: Number(a.EPISODES), learningRate: Number(a.LR), baseline: a.BASELINE === 'on', seed: h.seed });
      Object.assign(r, { trained: true, evaluated: false, weights: o.weights });
      m.episodes = o.episodes;
      h.preview(s.id, `마지막 20판 평균 ${o.recentReturn.toFixed(0)}점`);
      view(() => ({ poleHistory: o.history, recentReturn: o.recentReturn, poleEval: undefined }));
      return true;
    }
    case 'train_selfplay': {
      needKind('ttt', '틱택토');
      if (!r.agent) h.fail(s, '먼저 상태 가치 에이전트 블록이 있어야 해요.');
      const o = await eng(h, s).rlTicTacToeTrain({ games: Number(a.GAMES), alpha: r.agent.alpha, eps: r.agent.eps, seed: h.seed });
      Object.assign(r, { trained: true, V: o.V });
      m.games = o.games;
      h.preview(s.id, `판 모양 ${o.states.toLocaleString()}개 기억`);
      view(() => ({ V: o.V, tttHistory: o.history, states: o.states, tttEval: undefined }));
      return true;
    }
    // ---------- 평가 ----------
    case 'eval_policy': {
      needTrained();
      if (r.kind === 'grid') {
        const o = await gridEval(h, s, r);
        Object.assign(m, { successRate: o.successRate, goalRate: o.goalRate, coinsPerRun: o.coinsPerRun });
        if (o.avgSteps !== null) m.avgSteps = o.avgSteps;
        h.preview(s.id, o.successRate ? `도착 · ${o.avgSteps}걸음 · 동전 ${o.coinsPerRun}` : '출구에 못 갔어요');
        return true;
      }
      if (r.kind === 'cartpole') {
        const o = await poleEval(h, s, r);
        m.avgReturn = o.avgReturn;
        h.preview(s.id, `10판 평균 ${o.avgReturn.toFixed(0)}점`);
        return true;
      }
      h.fail(s, '정책 시험하기는 미로나 막대 세우기에서 써요.');
      return true;
    }
    case 'eval_vs': {
      needKind('ttt', '틱택토');
      needTrained();
      const side = a.SIDE === 'first' ? 'first' : 'second';
      const o = await eng(h, s).rlTicTacToeEval({ V: r.V, opp: String(a.OPP), side, games: Number(a.GAMES), seed: h.seed + 1 });
      Object.assign(m, { winRate: o.winRate, lossRate: o.lossRate, drawRate: o.drawRate });
      h.preview(s.id, `승 ${pct(o.winRate)} · 패 ${pct(o.lossRate)} · 무 ${pct(o.drawRate)}`);
      view(() => ({ tttEval: { ...o, side } }));
      return true;
    }
    // ---------- 보기 ----------
    case 'vis_rewards':
      needKind('bandit', '슬롯머신');
      needTrained();
      show('rewards');
      return true;
    case 'vis_values':
      needTrained();
      show(r.kind === 'grid' ? 'q' : 'values');
      return true;
    case 'vis_qtable':
      needKind('grid', '미로');
      needTrained();
      show('q');
      return true;
    case 'vis_returns':
      needKind('cartpole', '막대 세우기');
      needTrained();
      show('returns');
      return true;
    case 'vis_episode': {
      needTrained();
      if (r.kind === 'grid' && !r.evaluated) await gridEval(h, s, r);
      if (r.kind === 'cartpole' && !r.evaluated) await poleEval(h, s, r);
      show('episode');
      return true;
    }
    case 'play_human':
      needKind('ttt', '틱택토');
      needTrained();
      show('play');
      return true;
  }
  return false;
}

async function gridEval(h: TrackHooks, s: PlanStep, r: RLCtx) {
  const o = (await eng(h, s).rlGridEval({ ...r.grid, Q: r.Q })) as NonNullable<RLView['gridEval']> & { goalRate: number };
  r.evaluated = true;
  h.panel((p) => ({ ...p, rl: { ...(p as { rl?: RLView }).rl!, gridEval: o } }));
  return o;
}
async function poleEval(h: TrackHooks, s: PlanStep, r: RLCtx) {
  const o = (await eng(h, s).rlCartpoleEval({ weights: r.weights, episodes: 10 })) as NonNullable<RLView['poleEval']>;
  r.evaluated = true;
  h.panel((p) => ({ ...p, rl: { ...(p as { rl?: RLView }).rl!, poleEval: o } }));
  return o;
}
