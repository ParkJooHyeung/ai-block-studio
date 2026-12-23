/** 6단원 시계열 블록 (엔진 v0.9.2 ts*, anomaly*) */
import { rawEngine } from '../engine';
import type { ModelHandle } from '../engine/types';
import type { SeriesViewData } from '../components/charts9';
import type { PlanStep } from './plan';
import type { TrackCtx, TrackHooks } from './track';

/* eslint-disable @typescript-eslint/no-explicit-any */
type AnyEngine = Record<string, (...a: any[]) => Promise<any>>;
type Row = { t: string | number; y: number; dow?: number; vacation?: boolean; anomaly?: boolean };
interface Series { kind: 'timeseries'; name: string; freq?: string; rows: Row[] }
interface Forecast { t: (string | number)[]; predicted: number[]; actual: number[]; mae: number; rmse: number; weights?: { name: string; value: number }[]; interval?: { level: number; width: number; lower: number[]; upper: number[]; coverage: number }; horizon?: number; maeByHorizon?: number[] }
interface Anom { flags: boolean[]; scores: number[]; flagged: number; precision?: number; recall?: number }

export interface Units6Result {
  series?: SeriesViewData[];
  tsWeights?: { name: string; value: number }[];
  horizonError?: number[];
}

interface TsCtx {
  s?: Series;
  train?: Series;
  test?: Series;
  cut?: number;
  pending?: { kind: 'ar'; lags: number; calendar: boolean } | { kind: 'rnn'; model: ModelHandle; label: string };
  fc?: Forecast;
  fcName?: string;
  anoms: Anom[];
}

const BASE = import.meta.env.BASE_URL;
const KNAME: Record<string, string> = { mean: '전체 평균', last: '어제 값', moving: '최근 K일 평균', seasonal: 'K일 전 같은 날' };

function eng(h: TrackHooks, s: PlanStep): AnyEngine {
  const e = rawEngine() as AnyEngine | null;
  if (!e || typeof e.tsSplit !== 'function') h.fail(s, '이 블록은 새 엔진에서만 돌아가요. 주소에서 ?engine=mock 을 지우고 다시 열어 주세요.');
  return e as AnyEngine;
}

export async function execTS(s: PlanStep, c: TrackCtx & { ts?: TsCtx }, h: TrackHooks): Promise<boolean> {
  const a = s.args;
  const m = c.trackMetrics;
  const t = c.ts;
  const need = () => t?.s ?? h.fail(s, "먼저 '시계열 데이터' 블록이 있어야 해요.");
  const needSplit = () => { need(); return t!.test ? t! : h.fail(s, "먼저 '앞 %로 학습, 뒤로 시험' 블록으로 나눠야 해요."); };
  const unit = () => (t?.s?.name.includes('온도') || t?.s?.freq === 'hour' ? '℃' : '개');
  const show = (d: SeriesViewData) => h.panel((p) => ({ ...p, series: [...(((p as Units6Result).series ?? []).filter((x) => x.title !== d.title)), d], focus: 'chart' }));
  const forecastView = (): SeriesViewData => {
    const tt = t!;
    const rows = [...tt.train!.rows, ...tt.test!.rows];
    const fc = tt.fc!;
    const off = rows.length - fc.predicted.length;
    const pad = (v: number[]) => [...new Array(off).fill(null), ...v];
    return {
      title: '예측 그래프', t: rows.map((r) => r.t), y: rows.map((r) => r.y), unit: unit(), split: tt.cut,
      forecast: { name: tt.fcName ?? '예측', values: pad(fc.predicted), lo: fc.interval ? pad(fc.interval.lower) : undefined, hi: fc.interval ? pad(fc.interval.upper) : undefined },
      caption: `시험 기간 평균 절대 오차 ${fc.mae.toFixed(2)}${fc.interval ? ` · ${fc.interval.level <= 1 ? Math.round(fc.interval.level * 100) : fc.interval.level}% 구간 ±${fc.interval.width.toFixed(1)}, 실제 값이 띠 안에 든 비율 ${(fc.interval.coverage * 100).toFixed(1)}%` : ''}`,
    };
  };

  switch (s.op) {
    case 'data_timeseries': {
      const name = String(a.NAME);
      const res = await fetch(`${BASE}content/high/datasets/${name}.json`);
      if (!res.ok) h.fail(s, `'${name}' 시계열 데이터를 불러오지 못했어요.`);
      const sr = (await eng(h, s).timeseriesFromJSON(await res.json(), name)) as Series;
      c.ts = { s: sr, anoms: [] };
      h.preview(s.id, `${sr.rows.length}${sr.freq === 'hour' ? '시간' : '일'}`);
      h.panel((p) => ({ ...p, series: [], tsWeights: undefined, horizonError: undefined }));
      return true;
    }
    case 'vis_series': {
      const sr = need();
      show({ title: sr.name, t: sr.rows.map((r) => r.t), y: sr.rows.map((r) => r.y), unit: unit(), split: t!.cut });
      return true;
    }
    case 'ts_split': {
      const sr = need();
      const r = await eng(h, s).tsSplit(sr, Number(a.RATIO));
      Object.assign(t!, { train: r.train, test: r.test, cut: r.cut, fc: undefined });
      h.preview(s.id, `훈련 ${r.train.rows.length} / 시험 ${r.test.rows.length}`);
      return true;
    }
    case 'ts_window': {
      const tt = t?.train ? t : undefined;
      const sr = tt?.train ?? need();
      const w = await eng(h, s).tsWindow(sr, { size: Number(a.SIZE) });
      h.preview(s.id, `예제 ${w.rows.length}개 · 입력 ${w.features.length}칸`);
      h.panel((p) => ({ ...p, dataset: w }));
      return true;
    }
    case 'ts_baseline': {
      const tt = needSplit();
      const kind = a.KIND === 'moving' ? 'ma' : String(a.KIND);
      tt.fc = await eng(h, s).tsBaseline(tt.test, { kind, k: Number(a.K) });
      tt.fcName = `기준선: ${KNAME[String(a.KIND)] ?? a.KIND}${a.KIND === 'moving' || a.KIND === 'seasonal' ? ` (K=${a.K})` : ''}`;
      tt.pending = undefined;
      h.preview(s.id, `MAE ${tt.fc!.mae.toFixed(2)}`);
      return true;
    }
    case 'model_ar': {
      const tt = needSplit();
      tt.pending = { kind: 'ar', lags: Number(a.LAGS), calendar: a.CAL === 'on' };
      tt.fc = undefined;
      return true;
    }
    case 'model_forecast_rnn': {
      const tt = needSplit();
      const cell = String(a.CELL);
      const model = await h.engine.createModel('forecast_rnn' as never, { cell, hidden: Number(a.HIDDEN), lags: Number(a.LAGS), horizon: Number(a.HORIZON) } as never);
      tt.pending = { kind: 'rnn', model, label: `${cell.toUpperCase()} (은닉 ${a.HIDDEN}, 창 ${a.LAGS}일, ${a.HORIZON}일 앞)` };
      tt.fc = undefined;
      return true;
    }
    case 'train_fit':
    case 'train_epochs': {
      const tt = t;
      if (!tt?.pending) return false;
      if (tt.pending.kind === 'ar') {
        tt.fc = await eng(h, s).tsAutoregress(tt.train, tt.test, { lags: tt.pending.lags, calendar: tt.pending.calendar });
        tt.fcName = `자기회귀 (지난 ${tt.pending.lags}일${tt.pending.calendar ? ' + 달력' : ''})`;
        h.preview(s.id, '✔ 완료');
        return true;
      }
      const mdl = tt.pending.model;
      const n = s.op === 'train_epochs' ? Number(a.EPOCHS) : 10;
      const hist: { epoch: number; step: number; loss: number }[] = [];
      for (let i = 1; i <= n; i++) {
        if (h.signal.aborted) break;
        const st = await mdl.step(tt.train as never);
        hist.push({ epoch: i, step: i, loss: st.loss ?? 0 });
        h.preview(s.id, `${i}/${n} 에폭 · 손실 ${(st.loss ?? 0).toFixed(4)}`);
        h.panel((p) => ({ ...p, history: hist.slice() }));
      }
      tt.fc = await (mdl as unknown as { forecast(d: unknown): Promise<Forecast> }).forecast(tt.test);
      tt.fcName = tt.pending.label;
      h.preview(s.id, `✔ ${n}에폭`);
      return true;
    }
    case 'eval_forecast': {
      const fc = t?.fc ?? h.fail(s, '먼저 기준선 예측이나 모델 학습이 있어야 해요.');
      m.mae = fc.mae;
      if (fc.horizon) m.horizon = fc.horizon;
      h.preview(s.id, `MAE ${fc.mae.toFixed(2)}${fc.horizon && fc.horizon > 1 ? ` (${fc.horizon}일 평균)` : ''}`);
      return true;
    }
    case 'ts_interval': {
      const fc = t?.fc ?? h.fail(s, '먼저 예측이 있어야 해요.');
      t!.fc = await eng(h, s).tsInterval(fc, { level: Number(a.LEVEL) });
      m.coverage = t!.fc!.interval!.coverage;
      h.preview(s.id, `±${t!.fc!.interval!.width.toFixed(1)} · 적중 ${(m.coverage * 100).toFixed(1)}%`);
      return true;
    }
    case 'vis_forecast':
      if (!t?.fc) h.fail(s, '먼저 예측이 있어야 해요.');
      show(forecastView());
      return true;
    case 'vis_weights': {
      const w = t?.fc?.weights ?? h.fail(s, '가중치는 자기회귀 모델을 학습한 뒤에 볼 수 있어요.');
      h.panel((p) => ({ ...p, tsWeights: w, focus: 'chart' }));
      return true;
    }
    case 'vis_horizon_error': {
      const e = t?.fc?.maeByHorizon ?? h.fail(s, '거리별 오차는 LSTM/RNN 예측 모델을 학습한 뒤에 볼 수 있어요.');
      h.panel((p) => ({ ...p, horizonError: e, focus: 'chart' }));
      return true;
    }
    case 'anomaly_zscore':
    case 'anomaly_autoencoder': {
      const sr = need();
      const e = eng(h, s);
      const r: Anom = s.op === 'anomaly_zscore'
        ? await e.anomalyZScore(sr, { window: Number(a.WINDOW), th: Number(a.TH), mode: a.MODE === 'window' ? 'rolling' : String(a.MODE) })
        : await e.anomalyAutoencoder(sr, { window: Number(a.WINDOW), top: Number(a.TOP), epochs: 20, seed: h.seed });
      t!.anoms.push(r);
      h.preview(s.id, `${r.flagged}개 표시`);
      return true;
    }
    case 'eval_anomaly':
    case 'vis_anomaly': {
      const sr = need();
      if (!t!.anoms.length) h.fail(s, '먼저 이상 찾기 블록이 있어야 해요.');
      const r: Anom = t!.anoms.length > 1 ? await eng(h, s).anomalyCombine(sr, t!.anoms) : t!.anoms[0];
      const has = sr.rows.some((x) => x.anomaly !== undefined);
      if (s.op === 'eval_anomaly') {
        if (!has) h.fail(s, '이 데이터에는 정답 이상 표시가 없어 채점할 수 없어요.');
        m.precision = r.precision ?? 0;
        m.recall = r.recall ?? 0;
        h.preview(s.id, `정밀도 ${((r.precision ?? 0) * 100).toFixed(1)}% · 재현율 ${((r.recall ?? 0) * 100).toFixed(1)}%${t!.anoms.length > 1 ? ` (${t!.anoms.length}가지 합침)` : ''}`);
      } else {
        const found = r.flags.map((f, i) => (f ? i : -1)).filter((i) => i >= 0);
        const truth = has ? sr.rows.map((x, i) => (x.anomaly ? i : -1)).filter((i) => i >= 0) : undefined;
        show({ title: '이상한 점 표시', t: sr.rows.map((x) => x.t), y: sr.rows.map((x) => x.y), unit: unit(), anomalies: { found, truth },
          caption: `${found.length}개 표시${r.precision !== undefined ? ` · 정밀도 ${(r.precision * 100).toFixed(1)}%, 재현율 ${((r.recall ?? 0) * 100).toFixed(1)}%` : ''}${t!.anoms.length > 1 ? ` · 이상 찾기 ${t!.anoms.length}가지를 합쳤어요(하나라도 이상이면 이상)` : ''}` });
      }
      return true;
    }
  }
  return false;
}
