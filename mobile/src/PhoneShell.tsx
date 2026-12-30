import { useEffect, useState } from 'react';
import * as Blockly from 'blockly/core';
import { getActivity } from '../../src/activities';
import type { ActivityDef } from '../../src/activities/schema';
import { getProblem, problemToActivity } from '../../src/problems';
import { charOn } from '../../src/character/bus';
import { fitWidth } from './editor';
import { CameraSwitch } from './CameraSwitch';

type Pane = 'guide' | 'blocks' | 'result';

/** App.tsx 와 같은 주소 규칙으로 지금 열린 활동을 찾는다 */
function activityOf(hash: string): ActivityDef | null {
  const a = hash.match(/^#(?:\/a\/)?([HTME]\d+)(\?solution|-solution)?$/i);
  if (a) return getActivity(a[1].toUpperCase()) ?? null;
  const p = hash.match(/^#([ME]?P\d+)(-solution)?$/i);
  const prob = p && getProblem(p[1].toUpperCase());
  return prob && prob.kind === 'build' ? problemToActivity(prob) : null;
}

function resultLabel(a: ActivityDef) {
  if (a.toolbox.includes('data_webcam')) return '카메라·결과';
  if (a.toolbox.includes('data_doodle')) return '그리기·결과';
  if (a.toolbox.includes('data_sound')) return '소리·결과';
  return '결과';
}

/** 휴대폰 화면 틀: 안내 · 블록 · 결과를 한 번에 하나씩 보여 준다. 활동 화면 자체는 웹사이트와 같은 것을 쓴다 */
export function PhoneShell() {
  const [hash, setHash] = useState(location.hash);
  const [pane, setPane] = useState<Pane>('guide');
  const activity = activityOf(hash);

  useEffect(() => {
    const f = () => { setHash(location.hash); setPane('guide'); delete document.documentElement.dataset.menu; window.scrollTo(0, 0); };
    window.addEventListener('hashchange', f);
    return () => window.removeEventListener('hashchange', f);
  }, []);

  const inActivity = !!activity;
  useEffect(() => {
    const d = document.documentElement.dataset;
    if (inActivity) d.pane = pane; else delete d.pane;
  }, [inActivity, pane]);

  useEffect(() => {
    // ▶ 실행을 누르면 결과로, 실행 중 오류가 나면 그 블록이 보이게 블록으로 옮긴다. '한 칸'은 블록에 머문다
    let pressedRun = false;
    const onClick = (e: MouseEvent) => {
      const t = e.target as Element;
      const run = t.closest?.('.run-controls .btn');
      if (run) {
        pressedRun = run.classList.contains('run');
        if (pressedRun && run.textContent?.includes('이어서')) setPane('result');
      }
      if (t.closest?.('.file-controls') && t.closest('.btn')) {
        delete document.documentElement.dataset.menu;
        if (t.textContent?.includes('코드')) setPane('result');
        if (t.textContent?.includes('처음 상태로')) document.documentElement.dataset.menu = '1'; // 두 번 눌러 확인한다
      } else if (!t.closest?.('.file-controls, .ph-more')) delete document.documentElement.dataset.menu;
      // 블록 화면 위쪽의 안내 줄: 글을 누르면 전체 안내로
      if (document.documentElement.dataset.pane === 'blocks' && t.closest?.('.guide') && !t.closest('button, details')) setPane('guide');
    };
    document.addEventListener('click', onClick, true);
    const off = charOn((e) => {
      if (e.kind === 'runStart' && pressedRun) setPane('result');
      if (e.kind === 'error') setPane('blocks');
    });
    return () => { document.removeEventListener('click', onClick, true); off(); };
  }, []);

  if (!activity) return null;
  const tab = (p: Pane, icon: string, name: string) => (
    <button role="tab" aria-selected={pane === p} className={pane === p ? 'on' : ''} onClick={() => setPane(p)}><span aria-hidden>{icon}</span>{name}</button>
  );
  const toggleMenu = () => { const d = document.documentElement.dataset; if (d.menu) delete d.menu; else d.menu = '1'; };
  return (
    <>
      <button className="ph-more" aria-label="더 보기" onClick={toggleMenu}>⋯</button>
      {pane === 'blocks' && <button className="ph-fit" aria-label="블록을 화면에 맞추기" onClick={() => fitWidth(Blockly.getMainWorkspace() as Blockly.WorkspaceSvg)}>⛶</button>}
      {pane === 'result' && activity.toolbox.includes('data_webcam') && <CameraSwitch />}
      <nav className="ph-tabs" role="tablist" aria-label="활동 화면">
        {tab('guide', '📖', '안내')}
        {tab('blocks', '🧩', '블록')}
        {tab('result', '📊', resultLabel(activity))}
      </nav>
    </>
  );
}
