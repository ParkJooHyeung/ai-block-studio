/** 화면 위에 열린 것(메뉴, 도움말 창, 지도안, 블록 꾸러미)을 하나 닫는다. 닫은 것이 있으면 true */
import * as Blockly from 'blockly/core';

export function closeTopLayer(): boolean {
  const root = document.documentElement;
  if (root.dataset.menu) { delete root.dataset.menu; return true; }
  const click = (sel: string) => { const el = document.querySelector<HTMLElement>(sel); el?.click(); return !!el; };
  if (click('.demo-close') || click('.modal-back')) return true;
  const guide = [...document.querySelectorAll<HTMLElement>('.file-controls .btn.on')].find((b) => b.textContent?.includes('지도안'));
  if (guide) { guide.click(); return true; }
  if (document.querySelector('.char-menu')) return click('.char-btn');
  const ws = document.querySelector('.blockly-host') ? (Blockly.getMainWorkspace() as Blockly.WorkspaceSvg | null) : null;
  if (ws?.getFlyout()?.isVisible()) { ws.hideChaff(); ws.getToolbox()?.clearSelection(); return true; }
  return false;
}
