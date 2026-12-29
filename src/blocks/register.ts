/**
 * 블록 사전(catalog.ts)을 Blockly에 등록한다: 블록 정의, 이 도구만의 테마, 종류 맞춤 연결 규칙, 툴박스.
 */
import * as Blockly from 'blockly/core';
import * as Ko from 'blockly/msg/ko';
import { installMiddleFields } from './middleFields';
import { BLOCKS, BLOCK_MAP, CAPABILITY_NAMES, CATEGORIES, CATEGORY_MAP, type Capability } from './catalog';

let registered = false;

function shade(hex: string, amt: number) {
  const n = parseInt(hex.slice(1), 16);
  const c = (v: number) => Math.max(0, Math.min(255, Math.round(v + amt * 255)));
  return '#' + [c(n >> 16), c((n >> 8) & 255), c(n & 255)].map((v) => v.toString(16).padStart(2, '0')).join('');
}

export function registerBlocks() {
  if (registered) return;
  registered = true;
  Blockly.setLocale(Ko as unknown as Record<string, string>);

  const defs = BLOCKS.map((b) => {
    let message0 = b.message;
    const args0: unknown[] = [...(b.args ?? [])];
    // 미니 미리보기 칸이 없으면 첫 줄 끝에 붙인다
    if (b.preview && !args0.some((x) => (x as { name?: string }).name === b.preview)) {
      args0.push({ type: 'field_label', name: b.preview, text: '', class: 'mlb-preview' });
      message0 += ` %${args0.length}`;
    }
    const def: Record<string, unknown> = {
      type: b.type,
      message0,
      args0,
      style: b.hat ? 'flow_hat' : `${b.category}_blocks`,
      tooltip: b.help,
    };
    if (b.message1) { def.message1 = b.message1; def.args1 = b.args1 ?? []; }
    if (b.message2) { def.message2 = b.message2; def.args2 = b.args2 ?? []; }
    if (!b.hat) def.previousStatement = null;
    def.nextStatement = null;
    return def;
  });
  Blockly.common.defineBlocksWithJsonArray(defs);
  installMiddleFields();

  Blockly.registry.register(Blockly.registry.Type.CONNECTION_CHECKER, 'ml_checker', MLConnectionChecker, true);
  registerContextMenu();
}

export function makeTheme() {
  const blockStyles: Record<string, Blockly.Theme.BlockStyle> = {};
  const categoryStyles: Record<string, Blockly.Theme.CategoryStyle> = {};
  for (const c of CATEGORIES) {
    blockStyles[`${c.id}_blocks`] = { colourPrimary: c.colour, colourSecondary: shade(c.colour, 0.18), colourTertiary: shade(c.colour, -0.15), hat: '' };
    categoryStyles[`${c.id}_category`] = { colour: c.colour };
  }
  blockStyles.flow_hat = { ...blockStyles.flow_blocks, hat: 'cap' };
  return Blockly.Theme.defineTheme('mlblocks', {
    name: 'mlblocks',
    base: Blockly.Themes.Classic,
    blockStyles,
    categoryStyles,
    componentStyles: {
      workspaceBackgroundColour: '#f4f6fa',
      toolboxBackgroundColour: '#ffffff',
      toolboxForegroundColour: '#2b3445',
      flyoutBackgroundColour: '#e9eef6',
      flyoutOpacity: 0.96,
      scrollbarColour: '#c3cad6',
      insertionMarkerColour: '#1e2a3a',
      insertionMarkerOpacity: 0.25,
    },
    fontStyle: { family: '"Pretendard", "Noto Sans KR", system-ui, sans-serif', weight: '600', size: 12 },
    startHats: true,
  });
}

/** 활동이 허용한 블록만 묶음별로 보여 주는 툴박스 */
export function makeToolbox(allowed: string[]): Blockly.utils.toolbox.ToolboxDefinition {
  const set = new Set(allowed);
  set.add('flow_start');
  return {
    kind: 'categoryToolbox',
    contents: CATEGORIES.map((c) => ({
      kind: 'category',
      name: c.name,
      categorystyle: `${c.id}_category`,
      contents: BLOCKS.filter((b) => b.category === c.id && set.has(b.type)).map((b) => ({ kind: 'block', type: b.type })),
    })).filter((c) => c.contents.length > 0),
  };
}

// ---------- 종류 맞춤 연결 규칙 ----------

function capsOf(block: Blockly.Block, out = new Set<Capability>()) {
  const spec = BLOCK_MAP[block.type];
  spec?.provides?.forEach((c) => out.add(c));
  // 반복 블록처럼 안쪽에 블록이 있으면 그 블록들의 능력도 바깥으로 이어진다
  for (const input of block.inputList) {
    let child = input.connection?.type === Blockly.ConnectionType.NEXT_STATEMENT ? input.connection.targetBlock() : null;
    while (child) { capsOf(child, out); child = child.getNextBlock(); }
  }
  return out;
}

/** block 앞(위쪽, 바깥쪽)에서 이미 생긴 능력 */
export function capsBefore(block: Blockly.Block, includeSelf: boolean) {
  const caps = new Set<Capability>();
  if (includeSelf) capsOf(block, caps);
  let cur: Blockly.Block = block;
  for (let guard = 0; guard < 500; guard++) {
    const prev = cur.getPreviousBlock();
    if (!prev) break;
    if (prev.getNextBlock() === cur) capsOf(prev, caps);
    else BLOCK_MAP[prev.type]?.providesInside?.forEach((c) => caps.add(c));
    cur = prev;
  }
  return caps;
}

export let lastRejectReason: { text: string; at: number; cap?: string } | null = null;
let lastMissCap: string | undefined;

function missingFor(chainTop: Blockly.Block, caps: Set<Capability>): string | null {
  let b: Blockly.Block | null = chainTop;
  const have = new Set(caps);
  while (b) {
    const spec = BLOCK_MAP[b.type];
    const miss = spec?.requires?.find((r) => !have.has(r));
    if (miss) {
      lastMissCap = miss;
      return miss === 'net'
        ? `'${b.toString()}' 블록은 신경망 만들기 블록 안에만 들어가요.`
        : `'${b.toString()}' 블록 앞에 ${CAPABILITY_NAMES[miss]} 블록이 먼저 있어야 해요.`;
    }
    capsOf(b, have);
    b = b.getNextBlock();
  }
  return null;
}

class MLConnectionChecker extends Blockly.ConnectionChecker {
  override doTypeChecks(a: Blockly.Connection, b: Blockly.Connection): boolean {
    if (!super.doTypeChecks(a, b)) return false;
    const sup = a.isSuperior() ? a : b;
    const inf = sup === a ? b : a;
    if (sup.type !== Blockly.ConnectionType.NEXT_STATEMENT) return true;
    const upper = sup.getSourceBlock();
    const lower = inf.getSourceBlock();
    const isNext = upper.nextConnection === sup;
    const caps = capsBefore(upper, isNext);
    if (!isNext) BLOCK_MAP[upper.type]?.providesInside?.forEach((c) => caps.add(c));
    const reason = missingFor(lower, caps);
    if (reason) { lastRejectReason = { text: reason, at: Date.now(), cap: lastMissCap }; return false; }
    return true;
  }
}

// ---------- 블록 열어보기 ----------
export let onOpenBlock: ((type: string) => void) | null = null;
export function setOpenBlockHandler(fn: (type: string) => void) { onOpenBlock = fn; }

function registerContextMenu() {
  const reg = Blockly.ContextMenuRegistry.registry;
  if (reg.getItem('ml_open_block')) return;
  reg.register({
    id: 'ml_open_block',
    scopeType: Blockly.ContextMenuRegistry.ScopeType.BLOCK,
    displayText: '블록 열어보기 / 도움말',
    weight: -10,
    preconditionFn: () => 'enabled',
    callback: (scope) => { if (scope.block) onOpenBlock?.(scope.block.type); },
  });
}

export { CATEGORY_MAP };
