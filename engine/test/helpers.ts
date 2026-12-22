import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { datasetFromJSON } from '../src';

const here = dirname(fileURLToPath(import.meta.url));
/** 예제 데이터는 앱이 배포하는 파일을 그대로 읽는다 */
export const DATASETS = process.env.DATASETS_DIR ?? join(here, '../../public/content/high/datasets');
export const loadJSON = (p: string) => JSON.parse(readFileSync(p, 'utf8'));
export const loadDataset = (id: string) => loadJSON(join(DATASETS, `${id}.json`));
export const sample = (id: string) => datasetFromJSON(loadDataset(id), id);
/** 콘텐츠 쪽이 만든 Q1 기준값 (content/high/qa/engine-reference-values.json 사본) */
export const ref = () => loadJSON(join(here, 'fixtures/engine-reference-values.json'));
