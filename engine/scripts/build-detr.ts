/**
 * T33 DETR 미리 학습 체크포인트 만들기 (쿼리 3·5·8개). 앱은 '미리 학습한 상태' 에서 이어 학습한다.
 * 실행: npm i --no-save @tensorflow/tfjs-node@4.22.0 && npx vite-node scripts/build-detr.ts
 * 데이터는 앱과 같다: 도형 장면 600장 (seed 11), 훈련 80% (섞는 순서 42), 30에폭, seed 42. 쿼리 8: 시험 정밀도 0.42·재현율 0.58 (tfjs-node).
 */
import { writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
try {
  await import('@tensorflow/tfjs-node' as string);
} catch {
  console.log('tfjs-node 없음: 순수 JS 로 학습합니다 (오래 걸림)');
}
const E = await import('../src');
const EPOCHS = Number(process.env.EPOCHS ?? 30);
const d = E.generateDetection({ n: 600, size: 64, maxObjects: 3, seed: 11 });
const { train, test } = E.splitAny(d, 0.8, 42) as { train: typeof d; test: typeof d };
for (const q of (process.env.QUERIES ?? '3,5,8').split(',').map(Number)) {
  const m = new E.DETRModel({ queries: q, seed: 42 });
  for (let e = 0; e < EPOCHS; e++) {
    const st = await m.step(train);
    if ((e + 1) % 5 === 0) console.log(`q${q} epoch ${e + 1} loss ${st.loss?.toFixed(3)}`);
  }
  const r = await m.evaluate(test);
  console.log(`q${q} test precision ${r.precision?.toFixed(3)} recall ${r.recall?.toFixed(3)}`);
  const ck = await m.exportCheckpoint();
  const out = join(here, `../../public/models/detr_q${q}.json`);
  writeFileSync(out, JSON.stringify(ck));
  console.log('saved', out, (JSON.stringify(ck).length / 1024).toFixed(0), 'KB');
}
