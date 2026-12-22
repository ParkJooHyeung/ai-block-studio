import { describe, expect, it } from 'vitest';
import { HF_MODELS, maskIoU } from '../src';

// 사전학습 모델은 내려받기가 필요해 자동 테스트에서는 불러오지 않는다 (실측은 README·측정 문서)
describe('v0.8 사전학습 시연', () => {
  it('모델 목록: 라이선스는 MIT·Apache-2.0 만, 20MB 넘으면 교사 시연', () => {
    for (const m of Object.values(HF_MODELS)) {
      expect(['MIT', 'Apache-2.0']).toContain(m.license);
      expect(m.teacherOnly).toBe(m.downloadMB > 20);
    }
  });
  it('마스크 IoU', () => {
    expect(maskIoU([[1, 1], [0, 0]], [[1, 0], [0, 0]])).toBe(0.5);
    expect(maskIoU([[0]], [[0]])).toBe(1);
  });
});
