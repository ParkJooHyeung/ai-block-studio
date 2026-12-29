import { EngineError } from '../core/errors';
import type { Row, TabularDataset } from '../types';

/**
 * 콘텐츠 예제 데이터 JSON (/content/high/datasets/*.json) → 엔진 데이터셋.
 * 콘텐츠 파일의 y 는 클래스 이름(fruit) 또는 번호 + classNames(spiral 등) 두 형식이 있어 둘 다 받는다.
 */
export function datasetFromJSON(obj: any, fallbackName = '예제 데이터'): TabularDataset {
  if (!obj || !Array.isArray(obj.rows) || !Array.isArray(obj.features))
    throw new EngineError('BAD_INPUT', '데이터 파일 형식이 맞지 않아요. (features, rows 가 필요해요)');
  const name = obj.title ?? obj.name ?? obj.id ?? fallbackName;
  const regression = obj.task === 'regression';
  // v0.9.5 중학교 sleep_habits: 정답 칸이 없는 군집용 데이터 → 모두 한 클래스(y 0)로 읽는다. hidden(교사용 정답)은 읽지 않는다
  if (obj.task === 'clustering' || obj.rows.every((r: any) => r.y === undefined)) {
    return {
      kind: 'table', name, features: obj.features.slice(), label: obj.label ?? '정답 없음', task: 'classification',
      classNames: ['정답 없음'], rows: obj.rows.map((r: any) => ({ x: r.x.map(Number), y: 0 })),
    };
  }
  const ys = obj.rows.map((r: any) => r.y);
  let classNames: string[] | undefined;
  let rows: Row[];
  if (regression) rows = obj.rows.map((r: any) => ({ x: r.x.map(Number), y: Number(r.y), ...(r.group ? { group: String(r.group) } : {}), ...extra(r) }));
  else {
    if (ys.every((y: any) => typeof y === 'number')) {
      classNames = (obj.classNames as string[] | undefined) ?? (obj.classes as any[] | undefined)?.map(String);
      const k = Math.max(...ys) + 1;
      classNames ??= Array.from({ length: k }, (_, i) => String(i));
    } else {
      classNames = (obj.classNames ?? obj.classes ?? Array.from(new Set(ys.map(String)))).map(String);
    }
    const idx = new Map(classNames!.map((c, i) => [c, i]));
    rows = obj.rows.map((r: any) => {
      const y = typeof r.y === 'number' ? r.y : idx.get(String(r.y));
      if (y === undefined) throw new EngineError('BAD_INPUT', `정답 '${r.y}'이(가) 클래스 목록에 없어요.`);
      const row: Row = { x: r.x.map(Number), y };
      if (r.group !== undefined) row.group = String(r.group);
      return Object.assign(row, extra(r));
    });
  }
  return {
    kind: 'table',
    name,
    features: obj.features.slice(),
    label: obj.label ?? '정답',
    task: regression ? 'regression' : 'classification',
    classNames,
    rows,
  };
}

/** v0.9.7 초등: 행의 split(train|test)·card 글을 남긴다 */
function extra(r: any): Partial<Row> {
  const o: Partial<Row> = {};
  if (r.split === 'train' || r.split === 'test') o.split = r.split;
  if (typeof r.card === 'string') o.card = r.card;
  return o;
}

/** loadSample 이름 → 콘텐츠 파일 id */
export const SAMPLE_IDS: Record<string, string> = { fruit: 'fruit', study: 'study_score' };

export type SampleLoader = (id: string) => Promise<unknown>;

/** v0.9.5 중학교 생활 데이터 (public/content/middle/datasets). samplesBaseUrl(…/high/datasets) 기준 상대 폴더 */
export const MIDDLE_SAMPLES = ['pets', 'foot_height', 'walk_steps', 'sleep_habits', 'lunch_waste', 'snack_weather', 'menu_survey'];

/** v0.9.7 초등 데이터 (public/content/elementary/datasets) */
export const ELEMENTARY_SAMPLES = ['fruit_cards', 'animal_cards', 'apples_red_only', 'apples_mixed', 'icecream_days', 'noise_story'];

export function fetchSampleLoader(baseUrl: string): SampleLoader {
  return async (id) => {
    const dir = MIDDLE_SAMPLES.includes(id) ? '/../../middle/datasets' : ELEMENTARY_SAMPLES.includes(id) ? '/../../elementary/datasets' : '';
    const url = `${baseUrl.replace(/\/$/, '')}${dir}/${encodeURIComponent(id)}.json`;
    const res = await fetch(url);
    if (!res.ok) throw new EngineError('NO_DATA', `예제 데이터 '${id}'를 불러오지 못했어요. (${res.status})`);
    return res.json();
  };
}
