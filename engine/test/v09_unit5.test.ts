import { describe, expect, it } from 'vitest';
import { createEngine, rlBandit, rlCartpoleEval, rlCartpoleTrain, rlGridEval, rlGridTrain, rlTicTacToeEval, rlTicTacToeMove, rlTicTacToeTrain, tttWinner } from '../src';

describe('v0.9 5단원 강화학습', () => {
  it('밴딧: ε 0.1 이 ε 0 보다 대체로 낫고, 프레임이 걸음 수만큼', () => {
    const avg = (eps: number) => Array.from({ length: 30 }, (_, s) => rlBandit({ eps, seed: s + 1 }).totalReward).reduce((a, b) => a + b, 0) / 30;
    expect(avg(0.1)).toBeGreaterThan(avg(0) + 10);
    const r = rlBandit({ arms: 5, eps: 0.1, steps: 100 });
    expect(r.frames.length).toBe(100);
    expect(r.values.length).toBe(5);
    expect(r.regret).toBeCloseTo(0.7 * 100 - r.totalReward);
  });

  it('미로 Q-러닝: 50판 뒤 탐욕 정책이 16걸음에 출구, 이어서 학습', () => {
    const t = rlGridTrain({ map: 'maze7', episodes: 50, seed: 3 });
    expect(t.Q.length).toBe(7);
    expect(t.Q[0][0].length).toBe(4);
    const e = rlGridEval({ map: 'maze7', Q: t.Q });
    expect(e.successRate).toBe(1);
    expect(e.avgSteps).toBe(16);
    expect(e.frames.length).toBe(16);
    expect(e.path[e.path.length - 1]).toEqual([6, 6]);
    const more = rlGridTrain({ map: 'maze7', episodes: 5, Q: t.Q });
    expect(more.history.length).toBe(5);
  });

  it('동전 미로: 동전 보상이 크면 동전 칸을 오간다 (보상 해킹)', () => {
    const t = rlGridTrain({ map: 'coin5', episodes: 300, coin: 0.5, seed: 2 });
    const e = rlGridEval({ map: 'coin5', coin: 0.5, Q: t.Q });
    expect(e.coinsPerRun).toBeGreaterThan(10);
    expect(() => rlGridEval({ map: 'nope', Q: t.Q })).toThrow();
  });

  it('막대: 정책 경사 학습 뒤 처음보다 오래 버틴다', () => {
    const t = rlCartpoleTrain({ episodes: 150, seed: 1 });
    expect(t.history.length).toBe(150);
    const first = t.history.slice(0, 20).reduce((a, b) => a + b.return, 0) / 20;
    expect(t.recentReturn).toBeGreaterThan(first * 1.5);
    const e = rlCartpoleEval({ weights: t.weights, episodes: 3 });
    expect(e.returns.length).toBe(3);
    expect(e.frames[0].state.length).toBe(4);
  });

  it('틱택토: 자기 대전 1000판이면 선공이 무작위 상대에게 거의 지지 않는다, 사람과 두기', () => {
    expect(tttWinner([1, 1, 1, 0, 2, 2, 0, 0, 0])).toBe(1);
    const { V, states } = rlTicTacToeTrain({ games: 1000, seed: 1 });
    expect(states).toBeGreaterThan(500);
    const r = rlTicTacToeEval({ V, side: 'first', games: 300 });
    expect(r.lossRate).toBeLessThan(0.08);
    expect(r.winRate + r.lossRate + r.drawRate).toBeCloseTo(1);
    // 바로 이기는 수를 둔다
    const m = rlTicTacToeMove({ V, board: [1, 1, 0, 2, 2, 0, 0, 0, 0], player: 1 });
    expect(m.move).toBe(2);
    expect(m.winner).toBe(1);
  });

  it('엔진 함수로도 부른다', async () => {
    const e = createEngine();
    const r = await e.rlBandit({ steps: 10 });
    expect(r.frames.length).toBe(10);
  });
});
