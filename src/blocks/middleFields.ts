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

// ---------- 초등: '적게 / 많이' 2단계, 그림 아이콘 ----------
export const TWO_STEPS: Record<string, Record<string, [number, number]>> = {
  model_knn: { K: [1, 7] },
  model_tree: { DEPTH: [1, 4] },
  data_take: { N: [5, 50] },
  data_split: { RATIO: [50, 80] },
  train_epochs: { EPOCHS: [5, 50] },
  flow_repeat: { TIMES: [5, 50] },
  model_layer: { UNITS: [2, 16] },
};
const TWO_WORDS = ['적게', '많이'];
/** 블록 종류별 그림 아이콘 (없으면 묶음 아이콘) */
export const BLOCK_ICONS: Record<string, string> = {
  flow_start: '🚩', data_sample: '📦', data_doodle: '✏️', data_draw: '✏️', data_sound: '🎤', data_webcam: '📷', data_take: '✂️', data_split: '🔀', data_view: '📋',
  data_group_count: '📊', model_knn: '👫', model_tree: '🌳', model_linear: '📈', model_transfer: '🧠', model_nn: '🧠', model_layer: '🧱',
  train_fit: '🏋️', train_epochs: '🏋️', train_rl: '🧭', eval_accuracy: '✅', eval_group: '⚖️', vis_cards: '🃏', vis_mistakes: '🔍', vis_live: '🔴',
  vis_tree: '🌳', vis_scatter: '🔵', flow_repeat: '🔁',
};
const CAT_ICONS: Record<string, string> = { data: '📦', model: '🤖', train: '🏋️', eval: '✅', vis: '👀', flow: '🔁' };
let elemOverrides: { twoSteps?: Record<string, [number, number]>; blockIcons?: Record<string, string>; blockNames?: Record<string, string> } = {};
/** 활동 화면이 블록을 만들기 전에 그 활동의 바꾸기 값을 알려 준다 */
export function setElemOverrides(o: typeof elemOverrides) { elemOverrides = o ?? {}; }

function elementary(block: Blockly.Block) {
  const steps = TWO_STEPS[block.type] ?? {};
  for (const input of block.inputList) {
    for (let i = 0; i < input.fieldRow.length; i++) {
      const f = input.fieldRow[i];
      if (!(f instanceof Blockly.FieldNumber) || !f.name) continue;
      const vals = elemOverrides.twoSteps?.[`${block.type}.${f.name}`] ?? steps[f.name];
      const keep = EDITABLE_NUMBERS[block.type]?.includes(f.name);
      if (vals) {
        const name = f.name;
        const dd = new Blockly.FieldDropdown(vals.map((v, k) => [TWO_WORDS[k], String(v)] as [string, string]));
        input.removeField(name, true);
        input.insertFieldAt(i, dd, name);
        dd.setValue(String(vals[0]));
      } else if (!keep) {
        // 숫자 칸과 그 앞 설명 글자를 숨긴다 (기본값 사용)
        f.setVisible(false);
        const prev = input.fieldRow[i - 1];
        if (prev instanceof Blockly.FieldLabel) prev.setVisible(false);
      }
    }
  }
  // 나누기는 늘 '시험용'으로 (초등은 검증을 쓰지 않는다)
  if (block.type === 'data_split') block.getField('AS')?.setVisible(false);
  const first = block.inputList[0];
  if (!first) return;
  const rename = elemOverrides.blockNames?.[block.type];
  if (rename) {
    // 원래 글자는 모두 숨기고, 이름의 [ ] 자리에 첫 고르기 칸을 둔다: "[적게/많이] 되풀이하기" → [많이▾] 되풀이하기
    for (const f of first.fieldRow) if (f instanceof Blockly.FieldLabel && !f.name) f.setVisible(false);
    const m = rename.match(/^(.*?)\[[^\]]*\](.*)$/);
    const at = first.fieldRow.findIndex((f) => !(f instanceof Blockly.FieldLabel) && f.isVisible());
    if (m && at >= 0) {
      if (m[2].trim()) first.insertFieldAt(at + 1, new Blockly.FieldLabel(m[2].trim()));
      if (m[1].trim()) first.insertFieldAt(at, new Blockly.FieldLabel(m[1].trim()));
    } else first.insertFieldAt(0, new Blockly.FieldLabel(rename));
  }
  const cat = (block.type.split('_')[0]);
  const icon = elemOverrides.blockIcons?.[block.type] ?? BLOCK_ICONS[block.type] ?? CAT_ICONS[cat];
  if (icon) first.insertFieldAt(0, new Blockly.FieldLabel(icon, 'elem-icon'));
}

/** 등록된 블록 init 을 감싸, 중학교 활동에서만 칸을 바꾼다 */
export function installMiddleFields() {
  for (const type of Object.keys(Blockly.Blocks)) {
    const def = Blockly.Blocks[type] as { init?: () => void };
    if (!def?.init) continue;
    const orig = def.init;
    def.init = function (this: Blockly.Block) {
      orig.call(this);
      const lv = getLevel();
      if (lv === 'middle') simplify(this);
      else if (lv === 'elementary') elementary(this);
    };
  }
}
