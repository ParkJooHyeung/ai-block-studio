import { describe, expect, it } from 'vitest';
import { createEngine, parseCSV, resampleGroups, split, subsample, take } from '../src';
import { sample } from './helpers';

const CSV = `이름,무게,색,"설명, 메모",과일,집단
a,120,빨강,"둥글고, 단단함",사과,A
b,80,주황,,귤,B
c,,빨강,x,사과,A
d,200,초록,"말 ""큰"" 배",배,B
e,90,주황,y,귤,A
`;

describe('N11 CSV 로더와 전처리', () => {
  it('따옴표·결측치·타입 추론', () => {
    const t = parseCSV(CSV);
    expect(t.columns.map((c) => c.type)).toEqual(['category', 'number', 'category', 'category', 'category', 'category']);
    expect(t.columns[1].missing).toBe(1);
    expect(t.rows[3][3]).toBe('말 "큰" 배');
  });

  it('특징 고르기, 원-핫, 결측 행 삭제, 클래스 번호', async () => {
    const e = createEngine();
    const d = await e.parseCSV(CSV, { name: '과일', label: '과일' });
    const s = await e.selectFeatures(d, ['무게', '색']);
    expect(s.features).toEqual(['무게', '색=빨강', '색=주황', '색=초록']);
    expect(s.rows.length).toBe(4);
    expect(s.classNames).toEqual(['귤', '배', '사과']);
    expect(s.rows[0]).toMatchObject({ x: [120, 1, 0, 0], y: 2 });
  });

  it('label 생략 시 마지막 열, groupBy 로 집단', async () => {
    const e = createEngine();
    const d = await e.parseCSV(CSV, { groupBy: '집단', label: '과일' });
    expect(d.rows.every((r) => r.group)).toBe(true);
    const d2 = await e.parseCSV('a,b\n1,x\n2,y\n');
    expect(d2.label).toBe('b');
  });

  it('숫자 정답 값이 많으면 회귀', async () => {
    const lines = ['x,y', ...Array.from({ length: 20 }, (_, i) => `${i},${i * 2.5}`)];
    expect((await createEngine().parseCSV(lines.join('\n'))).task).toBe('regression');
  });

  it('빈 CSV 는 한국어 오류', async () => {
    await expect(createEngine().parseCSV('')).rejects.toThrow(/비어/);
  });

  it('분할은 층화되고 겹치지 않으며 시드로 재현된다', () => {
    const f = sample('fruit');
    const a = split(f, 0.8, 1);
    const b = split(f, 80, 1);
    expect(a.train.rows.length).toBe(120);
    expect(a.test.rows.length).toBe(30);
    expect(a.train.rows).toEqual(b.train.rows);
    const set = new Set(a.train.rows);
    expect(a.test.rows.some((r) => set.has(r))).toBe(false);
    for (let c = 0; c < 3; c++) expect(a.test.rows.filter((r) => r.y === c).length).toBe(10);
  });

  it('take / subsample / resampleGroups', () => {
    const f = sample('fruit');
    expect(take(f, 30).rows.length).toBe(30);
    expect(subsample(f, 0.5).rows.length).toBe(75);
    const g = { ...f, rows: f.rows.map((r, i) => ({ ...r, group: i % 2 ? 'A' : 'B' })) };
    const r = resampleGroups(g, { B: 0 });
    expect(r.rows.every((x) => x.group === 'A')).toBe(true);
  });

  it('콘텐츠 데이터셋을 모두 읽는다', () => {
    expect(sample('fruit').classNames).toEqual(['사과', '귤', '배']);
    expect(sample('study_score').task).toBe('regression');
    expect(sample('spiral_300').classNames).toEqual(['파랑', '주황']);
    expect(sample('moons_noisy_400').rows.length).toBe(400);
  });

  it('loadSample 은 sampleLoader 를 쓰고 study → study_score', async () => {
    const asked: string[] = [];
    const e = createEngine({ sampleLoader: async (id) => (asked.push(id), { features: ['x'], label: 'y', task: 'regression', rows: [{ x: [1], y: 2 }] }) });
    await e.loadSample('study');
    expect(asked).toEqual(['study_score']);
  });

  it('생성기 5종', async () => {
    const e = createEngine();
    for (const k of ['spiral', 'circles', 'xor', 'blobs', 'moons'] as const) {
      const d = await e.generate(k, { n: 100, noise: 0.1, seed: 1 });
      expect(d.rows.length).toBe(100);
      expect(new Set(d.rows.map((r) => r.y)).size).toBe(2);
    }
  });
});
