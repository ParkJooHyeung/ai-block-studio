/**
 * 중학교용 3단계 매개변수: 숫자 칸을 '작게 / 보통 / 크게' 고르기로 바꾼다. 숫자는 옆에 보기로만 보인다.
 * 콘텐츠는 startBlocks·solution 에 아래 숫자 중 하나를 쓴다.
 */
import * as Blockly from 'blockly/core';
import { getLevel } from '../level';

export const THREE_STEPS: Record<string, Record<string, [number, number, number]>> = {
  model_knn: { K: [1, 5, 25] },
  model_tree: { DEPTH: [1, 3, 8] },
  model_kmeans: { K: [2, 3, 5] },
  data_split: { RATIO: [50, 80, 95] },
  data_take: { N: [10, 30, 100] },
  train_epochs: { EPOCHS: [5, 20, 80] },
  train_config: { LR: [0.005, 0.05, 0.5] },
  model_layer: { UNITS: [2, 8, 32] },
  layer_conv: { FILTERS: [2, 6, 16] },
  diff_noise: { STEPS: [10, 50, 200] },
  model_denoiser: { UNITS: [16, 64, 128] },
  flow_repeat: { TIMES: [5, 20, 100] },
  gen_text: { TEMP: [0.3, 0.7, 1.5] },
};
/** 중학교에서도 숫자를 직접 바꾸는 칸 (M9 뉴런 스위치, M12 필터) */
export const EDITABLE_NUMBERS: Record<string, string[]> = {
  filter_edit: ['W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'W8', 'W9'],
  model_perceptron: ['W1', 'W2', 'B'],
};
const WORDS = ['작게', '보통', '크게'];

function simplify(block: Blockly.Block) {
  const steps = THREE_STEPS[block.type] ?? {};
  const keep = EDITABLE_NUMBERS[block.type] ?? [];
  for (const input of block.inputList) {
    for (let i = 0; i < input.fieldRow.length; i++) {
      const f = input.fieldRow[i];
      if (!(f instanceof Blockly.FieldNumber) || !f.name) continue;
      const vals = steps[f.name];
      if (vals) {
        const name = f.name;
        const opts: [string, string][] = vals.map((v, k) => [`${WORDS[k]} (${v})`, String(v)]);
        const dd = new Blockly.FieldDropdown(opts);
        input.removeField(name, true);
        input.insertFieldAt(i, dd, name);
        dd.setValue(String(vals[1]));
      } else if (block.type === 'data_split' && f.name === 'SEED') {
        // 중학교는 섞는 순서를 숨긴다 (기본 42로 고정)
        f.setVisible(false);
        const prev = input.fieldRow[i - 1];
        if (prev instanceof Blockly.FieldLabel && String(prev.getValue()).includes('섞는 순서')) prev.setVisible(false);
      } else if (!keep.includes(f.name)) {
        f.setEnabled(false);
      }
    }
  }
}

/** 등록된 블록 init 을 감싸, 중학교 활동에서만 칸을 바꾼다 */
export function installMiddleFields() {
  for (const type of Object.keys(Blockly.Blocks)) {
    const def = Blockly.Blocks[type] as { init?: () => void };
    if (!def?.init) continue;
    const orig = def.init;
    def.init = function (this: Blockly.Block) {
      orig.call(this);
      if (getLevel() === 'middle') simplify(this);
    };
  }
}
