import { defineConfig } from 'vitest/config';

// 상위 폴더(앱)의 vite.config.ts 를 읽지 않도록 엔진 전용 설정을 둔다
export default defineConfig({ test: { include: ['test/**/*.test.ts'] } });
