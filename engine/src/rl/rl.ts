import { EngineError } from '../core/errors';
import { Rng } from '../core/rng';
import { Network, type TrainOptions } from '../models/network';

/**
 * v0.9 5단원 강화학습 (N28 환경, N29 에이전트). 모두 순수 JS 로 브라우저에서 바로 돈다.
 * 결과는 그대로 화면에 넘길 수 있는 평범한 객체(Q 표, 가중치, 가치 표 포함)라 워커를 오가도 된다.
 * 에피소드 재생은 frames: [{ state, action, reward }] 배열.
 */

// ---------- H25 밴딧 ----------

export const BANDIT_ARMS = [0.2, 0.35, 0.5, 0.45, 0.7];

export interface BanditResult {
  arms: number[];
  totalReward: number;
  /** 가장 좋은 머신을 고른 비율 */
  bestArmRate: number;
  /** 가장 좋은 머신만 당겼을 때 기대 보상 − 받은 보상 */
  regret: number;
  /** 머신별 추정 가치와 당긴 횟수 (마지막) */
  values: number[];
  counts: number[];
  /** 걸음마다 (화면 재생용): 고른 머신, 보상, 탐험했나, 누적 보상 */
  frames: { step: number; action: number; reward: number; explore: boolean; total: number }[];
  /** 50걸음마다 추정 가치 */
  valueHistory: { step: number; values: number[] }[];
}

/** ε-탐욕 밴딧: 확률 ε 로 아무 머신, 아니면 추정 가치가 가장 큰 머신. 가치 = 표본 평균 (init 에서 시작) */
export function rlBandit(o: { arms?: number[] | number; eps?: number; init?: number; steps?: number; seed?: number } = {}): BanditResult {
  const arms = typeof o.arms === 'number' ? BANDIT_ARMS.slice(0, Math.max(2, Math.min(BANDIT_ARMS.length, o.arms))) : o.arms ?? BANDIT_ARMS;
  if (!arms.length || arms.some((p) => !(p >= 0 && p <= 1))) throw new EngineError('BAD_CONFIG', '머신마다 당첨 확률은 0~1 이어야 해요.');
  const eps = clamp01(o.eps ?? 0.1, '탐험 비율');
  const steps = Math.max(1, Math.min(100000, Math.round(o.steps ?? 500)));
  const rng = new Rng(o.seed ?? 1);
  const K = arms.length;
  const Q = new Array(K).fill(o.init ?? 0);
  const N = new Array(K).fill(0);
  const best = arms.indexOf(Math.max(...arms));
  let total = 0;
  let nb = 0;
  const frames: BanditResult['frames'] = [];
  const valueHistory: BanditResult['valueHistory'] = [{ step: 0, values: Q.slice() }];
  for (let t = 0; t < steps; t++) {
    const explore = rng.next() < eps;
    const a = explore ? rng.int(K) : argmaxTie(Q, rng);
    const r = rng.next() < arms[a] ? 1 : 0;
    N[a]++;
    Q[a] += (r - Q[a]) / N[a];
    total += r;
    if (a === best) nb++;
    frames.push({ step: t + 1, action: a, reward: r, explore, total });
    if ((t + 1) % 50 === 0 || t === steps - 1) valueHistory.push({ step: t + 1, values: Q.slice() });
  }
  return { arms: arms.slice(), totalReward: total, bestArmRate: nb / steps, regret: Math.max(...arms) * steps - total, values: Q, counts: N, frames, valueHistory };
}

// ---------- H26·H28 격자 미로 ----------

export const GRID_MAPS: Record<string, string[]> = {
  maze7: ['S..#...', '.#.#.#.', '.#...#.', '.####..', '...#.#.', '##.#.#.', '...#..G'],
  coin5: ['S.#.C', '.##.#', '....#', '#.#..', '..#.G'],
};
/** 위, 아래, 왼쪽, 오른쪽 */
export const MOVES: [number, number][] = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
];
export const MOVE_NAMES = ['위', '아래', '왼쪽', '오른쪽'];

export interface GridOptions {
  /** 'maze7' | 'coin5' 또는 글자 지도 (S 시작, G 출구, # 벽, C 동전) */
  map?: string | string[];
  /** 걸음마다 보상 (벌점이면 음수, 기본 −0.01) */
  step?: number;
  goal?: number;
  /** 동전 칸을 밟을 때마다 (사라지지 않음) */
  coin?: number;
}

interface Grid {
  maze: string[];
  H: number;
  W: number;
  start: [number, number];
  name: string;
}

function gridOf(map: GridOptions['map']): Grid {
  const name = typeof map === 'string' ? map : 'custom';
  const maze = typeof map === 'string' ? GRID_MAPS[map] : map ?? GRID_MAPS.maze7;
  if (!maze) throw new EngineError('BAD_CONFIG', `'${map}' 미로는 없어요. (maze7, coin5)`);
  const H = maze.length;
  const W = maze[0]?.length ?? 0;
  if (!H || maze.some((r) => r.length !== W)) throw new EngineError('BAD_CONFIG', '미로의 줄 길이가 모두 같아야 해요.');
  let start: [number, number] | undefined;
  maze.forEach((r, i) => [...r].forEach((c, j) => c === 'S' && (start = [i, j])));
  if (!start) throw new EngineError('BAD_CONFIG', '미로에 시작 칸(S)이 없어요.');
  if (!maze.some((r) => r.includes('G'))) throw new EngineError('BAD_CONFIG', '미로에 출구(G)가 없어요.');
  return { maze, H, W, start, name };
}

function gridMove(g: Grid, s: [number, number], a: number): [number, number] {
  const ni = s[0] + MOVES[a][0];
  const nj = s[1] + MOVES[a][1];
  if (ni < 0 || ni >= g.H || nj < 0 || nj >= g.W || g.maze[ni][nj] === '#') return s;
  return [ni, nj];
}

export interface GridTrainResult {
  map: string[];
  /** Q[행][열][행동 0 위·1 아래·2 왼쪽·3 오른쪽] */
  Q: number[][][];
  episodes: number;
  /** 판마다: 출구 도착, 걸음 수, 동전 밟은 수, 받은 보상 합 */
  history: { episode: number; reached: boolean; steps: number; coins: number; return: number }[];
}

/** N29 Q-러닝 (표). Q 를 주면 이어서 학습. 학습 한 판 최대 maxSteps (maze7 200, coin5 60) */
export function rlGridTrain(o: GridOptions & { alpha?: number; gamma?: number; eps?: number; episodes?: number; maxSteps?: number; seed?: number; Q?: number[][][] } = {}): GridTrainResult {
  const g = gridOf(o.map);
  const alpha = clamp01(o.alpha ?? 0.5, '학습률 α');
  const gamma = clamp01(o.gamma ?? 0.9, '할인율 γ');
  const eps = clamp01(o.eps ?? 0.1, '탐험 비율 ε');
  const episodes = Math.max(0, Math.min(100000, Math.round(o.episodes ?? 50)));
  const maxSteps = Math.max(1, Math.round(o.maxSteps ?? (g.name === 'coin5' ? 60 : 200)));
  const stepR = o.step ?? -0.01;
  const goalR = o.goal ?? 1;
  const coinR = o.coin ?? 0;
  const rng = new Rng(o.seed ?? 1);
  const Q = o.Q ? o.Q.map((r) => r.map((c) => c.slice())) : Array.from({ length: g.H }, () => Array.from({ length: g.W }, () => [0, 0, 0, 0]));
  const history: GridTrainResult['history'] = [];
  for (let ep = 0; ep < episodes; ep++) {
    let s = g.start;
    let steps = 0;
    let coins = 0;
    let ret = 0;
    let reached = false;
    while (steps < maxSteps) {
      const a = rng.next() < eps ? rng.int(4) : argmaxTie(Q[s[0]][s[1]], rng);
      const n = gridMove(g, s, a);
      const c = g.maze[n[0]][n[1]];
      let r = stepR;
      let done = false;
      if (c === 'G') {
        r += goalR;
        done = true;
      }
      if (c === 'C') {
        r += coinR;
        coins++;
      }
      const q = Q[s[0]][s[1]];
      q[a] += alpha * (r + (done ? 0 : gamma * Math.max(...Q[n[0]][n[1]])) - q[a]);
      ret += r;
      s = n;
      steps++;
      if (done) {
        reached = true;
        break;
      }
    }
    history.push({ episode: ep + 1, reached, steps, coins, return: ret });
  }
  return { map: g.maze.slice(), Q, episodes, history };
}

export interface GridEvalResult {
  /** 탐욕 정책 한 번: 출구 도착(1/0), 걸음, 동전, 보상 합 */
  successRate: number;
  goalRate: number;
  avgSteps: number | null;
  steps: number;
  coinsPerRun: number;
  return: number;
  path: [number, number][];
  frames: { state: [number, number]; action: number; reward: number }[];
}

/** eval_policy: Q 에서 가장 큰 행동만 골라 한 번 걷기 (최대 maze7 100, coin5 60 걸음) */
export function rlGridEval(o: GridOptions & { Q: number[][][]; maxSteps?: number }): GridEvalResult {
  const g = gridOf(o.map);
  if (!o.Q || o.Q.length !== g.H) throw new EngineError('NOT_TRAINED', '먼저 Q-러닝으로 학습하세요.');
  const maxSteps = Math.max(1, Math.round(o.maxSteps ?? (g.name === 'coin5' ? 60 : 100)));
  const stepR = o.step ?? -0.01;
  const goalR = o.goal ?? 1;
  const coinR = o.coin ?? 0;
  let s = g.start;
  const path: [number, number][] = [s];
  const frames: GridEvalResult['frames'] = [];
  let coins = 0;
  let ret = 0;
  for (let t = 0; t < maxSteps; t++) {
    const q = o.Q[s[0]][s[1]];
    const a = q.indexOf(Math.max(...q));
    const n = gridMove(g, s, a);
    const c = g.maze[n[0]][n[1]];
    let r = stepR;
    if (c === 'C') {
      coins++;
      r += coinR;
    }
    if (c === 'G') r += goalR;
    frames.push({ state: s, action: a, reward: r });
    ret += r;
    s = n;
    path.push(s);
    if (c === 'G') return { successRate: 1, goalRate: 1, avgSteps: t + 1, steps: t + 1, coinsPerRun: coins, return: ret, path, frames };
  }
  return { successRate: 0, goalRate: 0, avgSteps: null, steps: maxSteps, coinsPerRun: coins, return: ret, path, frames };
}

// ---------- H27 막대 세우기 (CartPole) ----------

/** 고전 CartPole (Barto 1983, Gym v1 과 같은 물리). 상태 [수레 위치, 속도, 막대 각도(rad), 각속도] */
export class CartPole {
  state: number[] = [0, 0, 0, 0];
  t = 0;
  constructor(private rng: Rng, readonly maxSteps = 200) {}
  reset() {
    this.state = [0, 0, 0, 0].map(() => (this.rng.next() - 0.5) * 0.1);
    this.t = 0;
    return this.state.slice();
  }
  /** action 0 = 왼쪽, 1 = 오른쪽. 넘어지거나(±12°) 밖으로(±2.4) 나가거나 maxSteps 면 done */
  step(action: number) {
    const [x, xd, th, thd] = this.state;
    const g = 9.8, mc = 1, mp = 0.1, l = 0.5, F = action === 1 ? 10 : -10, tau = 0.02;
    const ct = Math.cos(th), st = Math.sin(th);
    const tmp = (F + mp * l * thd * thd * st) / (mc + mp);
    const tha = (g * st - ct * tmp) / (l * (4 / 3 - (mp * ct * ct) / (mc + mp)));
    const xa = tmp - (mp * l * tha * ct) / (mc + mp);
    this.state = [x + tau * xd, xd + tau * xa, th + tau * thd, thd + tau * tha];
    this.t++;
    const fell = Math.abs(this.state[0]) > 2.4 || Math.abs(this.state[2]) > (12 * Math.PI) / 180;
    return { state: this.state.slice(), reward: 1, done: fell || this.t >= this.maxSteps, fell };
  }
}

export interface PolicyWeights {
  sizes: number[];
  W: number[][];
  B: number[][];
}

export interface PolicyTrainResult {
  weights: PolicyWeights;
  episodes: number;
  /** 판마다 버틴 걸음 (= 보상 합) */
  history: { episode: number; return: number }[];
  /** 마지막 20판 평균 */
  recentReturn: number;
  ms: number;
}

function policyNet(units: number, seed: number) {
  return new Network([4, units, 2], ['tanh'], 'softmax', seed);
}

function toWeights(net: Network): PolicyWeights {
  return { sizes: net.sizes.slice(), W: net.W.map((w) => Array.from(w)), B: net.B.map((b) => Array.from(b)) };
}

function fromWeights(w: PolicyWeights): Network {
  const net = new Network(w.sizes, ['tanh'], 'softmax', 1);
  net.setParams(w);
  return net;
}

/** 상태를 대략 −1~1 로 */
const scaleState = (s: number[]) => [s[0] / 2.4, s[1] / 2, s[2] / 0.21, s[3] / 2];

/**
 * N29 정책 경사 (REINFORCE): 한 판을 끝까지 해 보고, 걸음마다 그 뒤 받은 보상 합 G 만큼 그 행동 확률을 올린다.
 * baseline 켜면 G 에서 판 평균을 빼고 표준편차로 나눈다 (평균보다 잘한 걸음만 올림).
 */
export function rlCartpoleTrain(o: { units?: number; episodes?: number; learningRate?: number; baseline?: boolean; gamma?: number; maxSteps?: number; seed?: number; weights?: PolicyWeights } = {}): PolicyTrainResult {
  const t0 = performance.now();
  const units = Math.max(1, Math.min(128, Math.round(o.units ?? 16)));
  const episodes = Math.max(0, Math.min(5000, Math.round(o.episodes ?? 300)));
  const gamma = o.gamma ?? 0.99;
  const seed = o.seed ?? 1;
  const net = o.weights ? fromWeights(o.weights) : policyNet(units, seed);
  const opt: TrainOptions = { learningRate: o.learningRate ?? 0.01, batchSize: 1, optimizer: 'adam', l2: 0 };
  const rng = new Rng(seed + 7);
  const env = new CartPole(rng, o.maxSteps ?? 200);
  const history: PolicyTrainResult['history'] = [];
  for (let ep = 0; ep < episodes; ep++) {
    const S: number[][] = [];
    const A: number[] = [];
    let s = env.reset();
    for (;;) {
      const x = scaleState(s);
      const p = net.forward(x)[net.layers];
      const a = rng.next() < p[0] ? 0 : 1;
      S.push(x);
      A.push(a);
      const r = env.step(a);
      s = r.state;
      if (r.done) break;
    }
    const T = S.length;
    const G = new Array<number>(T);
    let run = 0;
    for (let t = T - 1; t >= 0; t--) G[t] = run = 1 + gamma * run;
    let adv = G;
    if (o.baseline !== false) {
      const m = G.reduce((a, b) => a + b, 0) / T;
      const sd = Math.sqrt(G.reduce((a, b) => a + (b - m) ** 2, 0) / T) || 1;
      adv = G.map((g) => (g - m) / sd);
    } else adv = G.map((g) => g / 100);
    // 손실 = −Σ adv·log π(a|s) 의 기울기 = Σ adv · ∂CE/∂θ (CE = −log π(a|s))
    const sumW = net.W.map((w) => new Float64Array(w.length));
    const sumB = net.B.map((b) => new Float64Array(b.length));
    for (let t = 0; t < T; t++) {
      const { gW, gB } = net.gradients([t], S, A);
      for (let l = 0; l < gW.length; l++) {
        for (let i = 0; i < gW[l].length; i++) sumW[l][i] += (adv[t] * gW[l][i]) / T;
        for (let i = 0; i < gB[l].length; i++) sumB[l][i] += (adv[t] * gB[l][i]) / T;
      }
    }
    net.applyGradients(sumW, sumB, opt);
    history.push({ episode: ep + 1, return: T });
  }
  const recent = history.slice(-20);
  return { weights: toWeights(net), episodes, history, recentReturn: recent.length ? recent.reduce((a, b) => a + b.return, 0) / recent.length : 0, ms: performance.now() - t0 };
}

export interface PolicyEvalResult {
  /** 판마다 버틴 걸음의 평균 (최대 maxSteps) */
  avgReturn: number;
  returns: number[];
  /** 첫 판 재생: state = [위치, 속도, 각도, 각속도] */
  frames: { state: number[]; action: number; reward: number; probs: number[] }[];
}

/** eval_policy (막대): 확률이 큰 행동만 골라 episodes 판 (기본 10) */
export function rlCartpoleEval(o: { weights: PolicyWeights; episodes?: number; maxSteps?: number; seed?: number; greedy?: boolean }): PolicyEvalResult {
  if (!o.weights) throw new EngineError('NOT_TRAINED', '먼저 정책 경사로 학습하세요.');
  const net = fromWeights(o.weights);
  const rng = new Rng(o.seed ?? 99);
  const env = new CartPole(rng, o.maxSteps ?? 200);
  const n = Math.max(1, Math.min(100, Math.round(o.episodes ?? 10)));
  const returns: number[] = [];
  const frames: PolicyEvalResult['frames'] = [];
  for (let ep = 0; ep < n; ep++) {
    let s = env.reset();
    let T = 0;
    for (;;) {
      const p = Array.from(net.forward(scaleState(s))[net.layers]);
      const a = o.greedy === false ? (rng.next() < p[0] ? 0 : 1) : p[1] > p[0] ? 1 : 0;
      if (ep === 0) frames.push({ state: s, action: a, reward: 1, probs: p });
      const r = env.step(a);
      s = r.state;
      T++;
      if (r.done) break;
    }
    returns.push(T);
  }
  return { avgReturn: returns.reduce((a, b) => a + b, 0) / n, returns, frames };
}

// ---------- H29 틱택토 자기 대전 ----------

const LINES = [
  [0, 1, 2],
  [3, 4, 5],
  [6, 7, 8],
  [0, 3, 6],
  [1, 4, 7],
  [2, 5, 8],
  [0, 4, 8],
  [2, 4, 6],
];

/** 0 = 진행 중, 1·2 = 그 사람 승, 3 = 비김 */
export function tttWinner(b: number[]): number {
  for (const [a, c, d] of LINES) if (b[a] && b[a] === b[c] && b[c] === b[d]) return b[a];
  return b.includes(0) ? 0 : 3;
}

const key = (b: number[], p: number) => b.join('') + p;

/** 가치 표: 칸 9개(0 빈칸, 1 선공 X, 2 후공 O) + 그 수를 둔 사람 → 그 사람이 이길 가치 (처음 0.5) */
export type ValueTable = Record<string, number>;

function scoreMoves(V: ValueTable, b: number[], p: number) {
  const moves: number[] = [];
  const scores: number[] = [];
  for (let i = 0; i < 9; i++) {
    if (b[i]) continue;
    b[i] = p;
    const w = tttWinner(b);
    // 바로 이기는 수 = 1, 비기는 수 = 0.5, 아니면 배운 가치
    scores.push(w === p ? 1 : w === 3 ? 0.5 : V[key(b, p)] ?? 0.5);
    moves.push(i);
    b[i] = 0;
  }
  return { moves, scores };
}

/** N29 상태 가치 학습 자기 대전 (Sutton & Barto 1장 방식). V 를 주면 이어서 */
export function rlTicTacToeTrain(o: { games?: number; alpha?: number; eps?: number; seed?: number; V?: ValueTable } = {}): { V: ValueTable; games: number; states: number; history: { games: number; xWin: number; oWin: number; draw: number }[] } {
  const games = Math.max(0, Math.min(200000, Math.round(o.games ?? 5000)));
  const alpha = clamp01(o.alpha ?? 0.3, '학습률 α');
  const eps = clamp01(o.eps ?? 0.2, '탐험 비율');
  const rng = new Rng(o.seed ?? 1);
  const V: ValueTable = { ...(o.V ?? {}) };
  const history: { games: number; xWin: number; oWin: number; draw: number }[] = [];
  let xw = 0, ow = 0, dr = 0;
  for (let g = 0; g < games; g++) {
    const b = new Array(9).fill(0);
    let p = 1;
    const hist: Record<number, string[]> = { 1: [], 2: [] };
    for (;;) {
      const { moves, scores } = scoreMoves(V, b, p);
      const m = rng.next() < eps ? moves[rng.int(moves.length)] : moves[argmaxTie(scores, rng)];
      b[m] = p;
      hist[p].push(key(b, p));
      const w = tttWinner(b);
      if (w) {
        for (const q of [1, 2]) {
          let target = w === q ? 1 : w === 3 ? 0.5 : 0;
          for (let i = hist[q].length - 1; i >= 0; i--) {
            const k = hist[q][i];
            const v = V[k] ?? 0.5;
            V[k] = v + alpha * (target - v);
            target = V[k];
          }
        }
        if (w === 1) xw++;
        else if (w === 2) ow++;
        else dr++;
        break;
      }
      p = 3 - p;
    }
    if ((g + 1) % Math.max(1, Math.round(games / 50)) === 0 || g === games - 1) {
      const n = xw + ow + dr;
      history.push({ games: g + 1, xWin: xw / n, oWin: ow / n, draw: dr / n });
      xw = ow = dr = 0;
    }
  }
  return { V, games, states: Object.keys(V).length, history };
}

/** eval_vs: 배운 가치로 탐욕 수만 두고, 상대(random = 무작위, self = 같은 가치 표)와 games 판 */
export function rlTicTacToeEval(o: { V: ValueTable; side?: 'first' | 'second'; opp?: 'random' | 'self'; games?: number; seed?: number }) {
  const V = o.V ?? {};
  const me = o.side === 'second' ? 2 : 1;
  const n = Math.max(1, Math.min(100000, Math.round(o.games ?? 1000)));
  const rng = new Rng(o.seed ?? 2);
  let W = 0, L = 0, D = 0;
  let sample: { board: number[]; move: number; player: number }[] = [];
  for (let g = 0; g < n; g++) {
    const b = new Array(9).fill(0);
    let p = 1;
    const frames: { board: number[]; move: number; player: number }[] = [];
    for (;;) {
      let m: number;
      if (p === me || o.opp === 'self') {
        const { moves, scores } = scoreMoves(V, b, p);
        m = moves[argmaxTie(scores, rng)];
      } else {
        const free = b.map((v, i) => (v ? -1 : i)).filter((i) => i >= 0);
        m = free[rng.int(free.length)];
      }
      b[m] = p;
      frames.push({ board: b.slice(), move: m, player: p });
      const w = tttWinner(b);
      if (w) {
        if (w === me) W++;
        else if (w === 3) D++;
        else L++;
        break;
      }
      p = 3 - p;
    }
    if (g === 0) sample = frames;
  }
  return { winRate: W / n, lossRate: L / n, drawRate: D / n, games: n, frames: sample };
}

/** play_human: 지금 판(0 빈칸, 1 X, 2 O)에서 player 가 둘 수와 칸별 점수 */
export function rlTicTacToeMove(o: { V: ValueTable; board: number[]; player?: number }) {
  const b = o.board.slice();
  if (b.length !== 9) throw new EngineError('BAD_INPUT', '틱택토 판은 9칸이어야 해요.');
  if (tttWinner(b)) return { move: -1, scores: new Array(9).fill(null), winner: tttWinner(b) };
  const p = o.player ?? (b.filter((v) => v === 1).length > b.filter((v) => v === 2).length ? 2 : 1);
  const { moves, scores } = scoreMoves(o.V ?? {}, b, p);
  const all: (number | null)[] = new Array(9).fill(null);
  moves.forEach((m, i) => (all[m] = scores[i]));
  const move = moves[scores.indexOf(Math.max(...scores))];
  b[move] = p;
  return { move, scores: all, winner: tttWinner(b) };
}

// ---------- 공통 ----------

function clamp01(v: number, who: string) {
  if (!(v >= 0 && v <= 1)) throw new EngineError('BAD_CONFIG', `${who}은(는) 0~1 사이여야 해요.`);
  return v;
}

/** 가장 큰 값 (같으면 무작위) */
function argmaxTie(v: number[], rng: Rng): number {
  let best = -Infinity;
  let idx: number[] = [];
  for (let i = 0; i < v.length; i++) {
    if (v[i] > best + 1e-12) {
      best = v[i];
      idx = [i];
    } else if (Math.abs(v[i] - best) <= 1e-12) idx.push(i);
  }
  return idx.length === 1 ? idx[0] : idx[rng.int(idx.length)];
}
