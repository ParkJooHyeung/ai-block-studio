import { describe, expect, it } from 'vitest';
import { readFileSync } from 'fs';
import { join } from 'path';
import { anomalyAutoencoder, anomalyCombine, anomalyZScore, ForecastRNNModel, timeseriesFromJSON, tsAutoregress, tsBaseline, tsInterval, tsSplit, tsWindow, createEngine } from '../src';

const here = join(__dirname, 'fixtures');
const load = (n: string) => timeseriesFromJSON(JSON.parse(readFileSync(join(here, `${n}.json`), 'utf8')));
const canteen = load('canteen');
const sensor = load('sensor');

describe('v0.9 6단원 시계열 (콘텐츠 기준값과 같아야 함)', () => {
  const { train, test } = tsSplit(canteen, 80);
  it('나누기·기준선 (H30)', () => {
    expect(train.rows.length).toBe(584);
    expect(test.rows.length).toBe(146);
    expect(tsBaseline(test, { kind: 'mean' }).mae).toBeCloseTo(58.05, 1);
    expect(tsBaseline(test, { kind: 'last' }).mae).toBeCloseTo(33.87, 1);
    expect(tsBaseline(test, { kind: 'ma', k: 7 }).mae).toBeCloseTo(35.69, 1);
    expect(tsBaseline(test, { kind: 'seasonal', k: 7 }).mae).toBeCloseTo(12.38, 1);
  });
  it('자기회귀·예측 구간 (H31)', () => {
    const r = tsAutoregress(train, test, { lags: 14, calendar: true });
    expect(r.mae).toBeCloseTo(10.46, 1);
    const i = tsInterval(r, { level: 80 });
    expect(i.interval!.width).toBeCloseTo(17.5, 0);
    expect(i.interval!.coverage).toBeCloseTo(0.849, 2);
    const r7 = tsAutoregress(train, test, { lags: 7 });
    expect(r7.weights![6].value).toBeCloseTo(0.792, 2);
    expect(tsWindow(train, { size: 7 }).rows.length).toBe(584 - 7);
  });
  it('이상 탐지 (H33): 같은 시각 비교 0.909/0.714, 멈춤 찾기와 합치면 재현율 0.85 이상', () => {
    const a = anomalyZScore(sensor, { window: 72, th: 3, mode: 'sameHour' });
    expect(a.precision).toBeCloseTo(0.909, 2);
    expect(a.recall).toBeCloseTo(0.714, 2);
    const stuck = anomalyZScore(sensor, { mode: 'stuck', th: 3 });
    expect(stuck.segments!.find((s) => s.kind === '멈춤')!.found).toBe(6);
    const both = anomalyCombine(sensor, [a, stuck]);
    expect(both.recall!).toBeGreaterThanOrEqual(0.85);
    const ae = anomalyAutoencoder(sensor, { window: 24, top: 5, epochs: 5 });
    expect(ae.flagged).toBe(36);
    expect(ae.scores.length).toBe(720);
  });
  it('LSTM 예측 모델: 학습·거리별 MAE', async () => {
    const m = new ForecastRNNModel({ cell: 'gru', hidden: 4, lags: 7, horizon: 3, batchSize: 128 });
    const s = tsSplit({ ...canteen, rows: canteen.rows.slice(0, 200) }, 80);
    const st = await m.step(s.train);
    expect(st.loss).toBeGreaterThan(0);
    const f = await m.forecast(s.test);
    expect(f.maeByHorizon!.length).toBe(3);
    expect(f.predicted.length).toBe(40);
    const ev = await m.evaluate(s.test);
    expect(ev.mae).toBeCloseTo(f.mae);
  }, 60000);
  it('엔진 함수', async () => {
    const e = createEngine();
    const { test: t2 } = await e.tsSplit(canteen, 80);
    expect((await e.tsBaseline(t2, { kind: 'seasonal', k: 7 })).mae).toBeCloseTo(12.38, 1);
  });
});
