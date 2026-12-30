import { useEffect, useRef } from 'react';
import { getLevel } from '../level';
import { platform } from '../platform';
import { charEmit } from '../character/bus';
import * as Blockly from 'blockly/core';
import { lastRejectReason, makeTheme, makeToolbox, registerBlocks } from '../blocks/register';

interface Props {
  toolbox: string[];
  initial: unknown;
  onReady(ws: Blockly.WorkspaceSvg): void;
  onChange(ws: Blockly.WorkspaceSvg): void;
  onToast(text: string): void;
}

/** Blockly 작업대 (F8). 툴박스는 활동이 허용한 블록만 보여 준다 */
export function BlockEditor({ toolbox, initial, onReady, onChange, onToast }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const cb = useRef({ onChange, onToast });
  cb.current = { onChange, onToast };

  useEffect(() => {
    registerBlocks();
    // 초등: 터치로 대충 가까이 놓아도 끼워지게 판정 거리를 넓힌다 (기본 28)
    const elem = getLevel() === 'elementary';
    Blockly.config.snapRadius = elem ? 56 : 28;
    Blockly.config.connectingSnapRadius = elem ? 68 : 48;
    const ws = Blockly.inject(host.current!, {
      toolbox: makeToolbox(toolbox),
      theme: makeTheme(),
      renderer: 'thrasos',
      plugins: { connectionChecker: 'ml_checker' },
      grid: { spacing: 24, length: 2, colour: '#dde3ec', snap: true },
      zoom: { controls: true, wheel: true, startScale: getLevel() === 'elementary' ? 1.3 : getLevel() === 'middle' ? 1.1 : 0.95, maxScale: 2, minScale: 0.5 },
      trashcan: true,
      move: { scrollbars: true, drag: true, wheel: false },
      sounds: false,
      media: `${import.meta.env.BASE_URL}blockly-media/`,
      ...platform.editorOptions,
    });
    try {
      Blockly.serialization.workspaces.load(initial as Record<string, unknown>, ws);
    } catch (e) {
      console.warn('작업대를 불러오지 못했어요', e);
    }
    platform.onEditorReady?.(ws);
    onReady(ws);

    // ▶ 실행하면 블록에 붙지 않은 블록은 흐리게(비활성) 표시해 실행되지 않는다는 것을 보여 준다
    const ORPHAN = 'ml_orphan';
    const updateOrphans = () => {
      for (const b of ws.getAllBlocks(false)) {
        const root = b.getRootBlock();
        const orphan = root.type !== 'flow_start';
        if (b.hasDisabledReason(ORPHAN) !== orphan) b.setDisabledReason(orphan, ORPHAN);
      }
    };
    updateOrphans();

    let timer = 0;
    const listener = (e: Blockly.Events.Abstract) => {
      if (e.isUiEvent) {
        // 끼워지지 않은 블록을 놓았을 때 이유를 알려 준다
        if (e.type === Blockly.Events.BLOCK_DRAG && !(e as Blockly.Events.BlockDrag).isStart && lastRejectReason && Date.now() - lastRejectReason.at < 2500) {
          cb.current.onToast(lastRejectReason.text);
          charEmit({ kind: 'badDrop', block: '', reason: lastRejectReason.text, cap: lastRejectReason.cap });
          lastRejectReason.at = 0;
        }
        return;
      }
      if (e.type === Blockly.Events.BLOCK_CHANGE && (e as Blockly.Events.BlockChange).name === 'PREVIEW') return;
      if (e.type === Blockly.Events.BLOCK_MOVE) {
        const mv = e as Blockly.Events.BlockMove;
        if (mv.newParentId && mv.newParentId !== mv.oldParentId && !ws.isDragging()) {
          const blk = ws.getBlockById(mv.blockId ?? '');
          if (blk && blk.getRootBlock().type === 'flow_start') charEmit({ kind: 'connect', block: blk.type });
        }
      }
      if (e.type === Blockly.Events.BLOCK_MOVE || e.type === Blockly.Events.BLOCK_CREATE) {
        if (!ws.isDragging()) updateOrphans();
      }
      clearTimeout(timer);
      timer = window.setTimeout(() => cb.current.onChange(ws), 300);
    };
    ws.addChangeListener(listener);
    const ro = new ResizeObserver(() => Blockly.svgResize(ws));
    ro.observe(host.current!);
    return () => { ro.disconnect(); clearTimeout(timer); ws.dispose(); };
    // 활동이 바뀔 때만 다시 만든다
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [toolbox.join(',')]);

  return <div className="blockly-host" ref={host} />;
}
