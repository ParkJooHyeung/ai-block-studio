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
  const ys = obj.rows.map((r: any) => r.y);
  let classNames: string[] | undefined;
  let rows: Row[];
  if (regression) rows = obj.rows.map((r: any) => ({ x: r.x.map(Number), y: Number(r.y), ...(r.group ? { group: String(r.group) } : {}) }));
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
      return row;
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

/** loadSample 이름 → 콘텐츠 파일 id */
export const SAMPLE_IDS: Record<string, string> = { fruit: 'fruit', study: 'study_score' };

export type SampleLoader = (id: string) => Promise<unknown>;

export function fetchSampleLoader(baseUrl: string): SampleLoader {
  return async (id) => {
    const url = `${baseUrl.replace(/\/$/, '')}/${encodeURIComponent(id)}.json`;
    const res = await fetch(url);
    if (!res.ok) throw new EngineError('NO_DATA', `예제 데이터 '${id}'를 불러오지 못했어요. (${res.status})`);
    return res.json();
  };
}
