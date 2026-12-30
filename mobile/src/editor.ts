/** 작은 화면용 작업대: 손가락 확대, 화면 폭에 맞춘 처음 배율 */
import * as Blockly from 'blockly/core';
import { getLevel } from '../../src/level';
import { setPlatform } from '../../src/platform';

export function setupEditor() {
  Blockly.Scrollbar.scrollbarThickness = 8;
  setPlatform({
    editorOptions: {
      zoom: { controls: false, wheel: true, pinch: true, startScale: 0.85, maxScale: 1.8, minScale: 0.4 },
    },
    onEditorReady: (w) => {
      const ws = w as Blockly.WorkspaceSvg;
      // 손가락은 마우스보다 덜 정확하다: 가까이만 놓아도 끼워지게
      Blockly.config.snapRadius = Math.max(Blockly.config.snapRadius, 48);
      Blockly.config.connectingSnapRadius = Math.max(Blockly.config.connectingSnapRadius, 60);
      requestAnimationFrame(() => fitWidth(ws));
    },
  });
}

/** 가장 넓은 블록이 화면 폭에 들어오게 하되, 손가락으로 잡을 수 있는 크기는 지킨다 (넘치면 옆으로 민다) */
export function fitWidth(ws: Blockly.WorkspaceSvg) {
  if (!ws.rendered) return;
  const m = ws.getMetrics();
  const box = ws.getBlocksBoundingBox();
  const width = box.right - box.left;
  if (!width || !m.viewWidth) return;
  const min = getLevel() === 'high' ? 0.8 : 0.9;
  ws.setScale(Math.max(min, Math.min(1.15, (m.viewWidth - 20) / width)));
  ws.scroll(10 - box.left * ws.scale, 12 - box.top * ws.scale);
}
