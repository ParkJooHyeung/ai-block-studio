/**
 * 미리 학습된 작은 한국어 GPT (ko_gpt) 가중치 만들기. T24 LoRA · T25 DPO 가 불러 쓴다.
 * 실행: npx vite-node scripts/build-ko-gpt.ts  (빠르게 하려면 먼저 npm i --no-save @tensorflow/tfjs-node@4.22.0)
 *
 * 학습 문장 = ko_sentences 600 + ko_polite 앞 40 (존댓말을 "조금 본 적 있는" 상태로 만들어 둔다. 기본 말투 비율 약 5%).
 * 글자 사전 = 두 데이터의 글자 전부. 설정 depth 2, heads 2, dim 32, context 32, 8에폭, seed 1.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const local = join(here, '../../public/content/high/datasets/history');
// ko_polite 가 앱 폴더에 아직 없으면 콘텐츠 공유 폴더에서 읽는다
const DS = existsSync(join(local, 'ko_polite.json')) ? local : (process.env.DATASETS_HISTORY ?? '/mnt/project-files/content/high/datasets/history');
try {
  await import('@tensorflow/tfjs-node' as string);
} catch {
  console.log('tfjs-node 없음: 순수 JS 로 학습합니다 (몇 분 걸림)');
}
const E = await import('../src');
const ko = JSON.parse(readFileSync(join(DS, 'ko_sentences.json'), 'utf8')).sentences as string[];
const polite = JSON.parse(readFileSync(join(DS, 'ko_polite.json'), 'utf8')).sentences as string[];
const chars = new Set<string>();
for (const l of [...ko, ...polite]) for (const c of l) chars.add(c);
const vocab = [E.END, ...[...chars].filter((c) => c !== E.END).sort()];
const data = E.textToSequences([...ko, ...polite.slice(0, E.KO_GPT.politeInPretraining)], { vocab });
const m = new E.TransformerModel({ ...E.KO_GPT.config });
for (let e = 0; e < E.KO_GPT.epochs; e++) console.log('epoch', e + 1, (await m.step(data)).loss?.toFixed(3));
console.log('styleRate', (await m.styleRate()).rate);
const w = await m.exportWeights('ko_gpt');
const out = join(here, '../../public/models/ko_gpt.json');
writeFileSync(out, JSON.stringify(w));
console.log('saved', out, (JSON.stringify(w).length / 1024).toFixed(0), 'KB', m.totalParams(), 'params');
