import { Rng } from '../core/rng';
import type { GeneratorKind, Row, TabularDataset } from '../types';

/** 예제용 합성 데이터 생성기 (신경망 놀이터 H6/H7). 좌표는 대략 -1~1. */
export interface GenOptions {
  n: number;
  noise: number;
  seed?: number;
}

const CLASS_NAMES = ['파랑', '주황', '초록', '보라'];

function table(rows: Row[], name: string, k = 2): TabularDataset {
  return {
    kind: 'table',
    name,
    features: ['x1', 'x2'],
    label: '색',
    task: 'classification',
    classNames: CLASS_NAMES.slice(0, k),
    rows,
  };
}

export function spiral({ n, noise, seed = 1 }: GenOptions): TabularDataset {
  const rng = new Rng(seed);
  const rows: Row[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    const t = Math.floor(i / 2) / Math.ceil(n / 2);
    const r = 0.05 + 0.9 * t;
    const a = 1.5 * 2 * Math.PI * t + c * Math.PI;
    rows.push({ x: [r * Math.sin(a) + rng.normal() * noise, r * Math.cos(a) + rng.normal() * noise], y: c });
  }
  return table(rng.shuffle(rows), '나선 데이터');
}

export function circles({ n, noise, seed = 2 }: GenOptions): TabularDataset {
  const rng = new Rng(seed);
  const rows: Row[] = [];
  for (let i = 0; i < n; i++) {
    const outer = i % 2; // 0 = 바깥(파랑), 1 = 안쪽(주황): 콘텐츠 circles_300 과 같은 규칙
    const r = outer === 0 ? 1 : 0.5;
    const a = rng.next() * 2 * Math.PI;
    rows.push({ x: [r * Math.cos(a) + rng.normal() * noise, r * Math.sin(a) + rng.normal() * noise], y: outer });
  }
  return table(rng.shuffle(rows), '동심원 데이터');
}

export function xor({ n, noise, seed = 3 }: GenOptions): TabularDataset {
  const rng = new Rng(seed);
  const rows: Row[] = [];
  for (let i = 0; i < n; i++) {
    let a = rng.next() * 2 - 1;
    let b = rng.next() * 2 - 1;
    a += a > 0 ? 0.05 : -0.05;
    b += b > 0 ? 0.05 : -0.05;
    rows.push({ x: [a + rng.normal() * noise, b + rng.normal() * noise], y: a * b > 0 ? 0 : 1 });
  }
  return table(rows, 'XOR 데이터');
}

export function blobs({ n, noise, seed = 4, k = 2 }: GenOptions & { k?: number }): TabularDataset {
  const rng = new Rng(seed);
  const rows: Row[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % k;
    const t = (2 * Math.PI * c) / k + Math.PI / 4;
    rows.push({ x: [0.5 * Math.cos(t) + rng.normal() * noise, 0.5 * Math.sin(t) + rng.normal() * noise], y: c });
  }
  return table(rng.shuffle(rows), '덩어리 데이터', k);
}

/** 맞물린 반달 두 개 (scikit-learn make_moons 와 같은 모양) */
export function moons({ n, noise, seed = 5 }: GenOptions): TabularDataset {
  const rng = new Rng(seed);
  const rows: Row[] = [];
  const half = Math.ceil(n / 2);
  for (let i = 0; i < n; i++) {
    const c = i < half ? 0 : 1;
    const j = c === 0 ? i : i - half;
    const m = c === 0 ? half : n - half;
    const t = (Math.PI * j) / Math.max(1, m - 1);
    const x = c === 0 ? Math.cos(t) : 1 - Math.cos(t);
    const y = c === 0 ? Math.sin(t) : 0.5 - Math.sin(t);
    rows.push({ x: [x + rng.normal() * noise, y + rng.normal() * noise], y: c });
  }
  return table(rng.shuffle(rows), '반달 데이터');
}

/** 논리 게이트 진리표 (H5 퍼셉트론). 4점, 잡음 없음. 클래스 0 = 거짓, 1 = 참 */
export function logicGate(op: 'and' | 'or' | 'xor' | 'nand'): TabularDataset {
  const f = { and: (a: number, b: number) => a & b, or: (a: number, b: number) => a | b, xor: (a: number, b: number) => a ^ b, nand: (a: number, b: number) => 1 - (a & b) }[op];
  const rows: Row[] = [[0, 0], [0, 1], [1, 0], [1, 1]].map(([a, b]) => ({ x: [a, b], y: f(a, b) }));
  return {
    kind: 'table',
    name: `${op.toUpperCase()} 진리표`,
    features: ['입력1', '입력2'],
    label: '출력',
    task: 'classification',
    classNames: ['0', '1'],
    rows,
  };
}

/**
 * v0.5 T17·T18: 반지름 2인 원 위 8개 덩어리 (σ = noise, 콘텐츠 기본 0.05). 생성 모델이 덩어리를 몇 개나 따라 하는지(mode collapse) 본다.
 * 정답 열(y)은 덩어리 번호. modes = 덩어리 중심.
 */
export function ring8({ n, noise, seed = 8 }: GenOptions): TabularDataset {
  const rng = new Rng(seed);
  const sigma = noise > 0 ? noise : 0.05;
  const modes = Array.from({ length: 8 }, (_, k) => [2 * Math.cos((2 * Math.PI * k) / 8), 2 * Math.sin((2 * Math.PI * k) / 8)]);
  const rows: Row[] = [];
  for (let i = 0; i < n; i++) {
    const k = i % 8;
    rows.push({ x: [modes[k][0] + rng.normal() * sigma, modes[k][1] + rng.normal() * sigma], y: k });
  }
  return { ...table(rng.shuffle(rows), '고리 8덩어리'), label: '덩어리', classNames: modes.map((_, k) => `덩어리${k + 1}`), modes, modeSigma: sigma };
}

export const generators: Record<GeneratorKind, (o: GenOptions) => TabularDataset> = {
  ring8,
  spiral,
  circles,
  xor,
  blobs,
  moons,
  gate_and: () => logicGate('and'),
  gate_or: () => logicGate('or'),
  gate_xor: () => logicGate('xor'),
  gate_nand: () => logicGate('nand'),
};

/** 직선 관계 회귀 데이터: y = slope*x + intercept + 잡음 */
export function linearData({
  n,
  noise,
  seed = 6,
  slope = 8,
  intercept = 20,
  xMin = 0,
  xMax = 10,
}: GenOptions & { slope?: number; intercept?: number; xMin?: number; xMax?: number }): TabularDataset {
  const rng = new Rng(seed);
  const rows: Row[] = [];
  for (let i = 0; i < n; i++) {
    const x = xMin + rng.next() * (xMax - xMin);
    rows.push({ x: [x], y: slope * x + intercept + rng.normal() * noise });
  }
  return { kind: 'table', name: '직선 데이터', features: ['x'], label: 'y', task: 'regression', rows };
}
