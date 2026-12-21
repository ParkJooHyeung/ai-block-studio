/**
 * 블록 배치 → 실행 계획 JSON.
 * 실행 계획은 블록 id 를 그대로 들고 있어서, 실행 중 강조·오류 말풍선을 해당 블록에 붙일 수 있다.
 */
import * as Blockly from 'blockly/core';
import { BLOCK_MAP } from '../blocks/catalog';

export interface PlanStep {
  id: string;
  op: string;
  args: Record<string, string | number>;
  body?: Record<string, PlanStep[]>;
}

export interface Plan {
  version: 1;
  steps: PlanStep[];
}

function blockToStep(block: Blockly.Block): PlanStep {
  const args: Record<string, string | number> = {};
  const body: Record<string, PlanStep[]> = {};
  for (const input of block.inputList) {
    for (const field of input.fieldRow) {
      if (!field.name || field.name === 'PREVIEW') continue;
      args[field.name] = field.getValue() as string | number;
    }
    if (input.connection?.type === Blockly.ConnectionType.NEXT_STATEMENT) {
      body[input.name] = chain(input.connection.targetBlock());
    }
  }
  const step: PlanStep = { id: block.id, op: block.type, args };
  if (Object.keys(body).length) step.body = body;
  return step;
}

function chain(first: Blockly.Block | null): PlanStep[] {
  const out: PlanStep[] = [];
  for (let b = first; b; b = b.getNextBlock()) {
    if (!b.isEnabled() || !BLOCK_MAP[b.type]) continue;
    out.push(blockToStep(b));
  }
  return out;
}

export class PlanError extends Error {}

export function workspaceToPlan(ws: Blockly.Workspace): Plan {
  const starts = ws.getTopBlocks(true).filter((b) => b.type === 'flow_start');
  if (!starts.length) throw new PlanError("'▶ 실행하면' 블록이 없어요. 흐름 묶음에서 꺼내 맨 위에 놓아 주세요.");
  return { version: 1, steps: chain(starts[0].getNextBlock()) };
}

/** 단계 수 세기 (진행 표시용) */
export function countSteps(steps: PlanStep[]): number {
  return steps.reduce((n, s) => n + 1 + Object.values(s.body ?? {}).reduce((m, b) => m + countSteps(b), 0), 0);
}
