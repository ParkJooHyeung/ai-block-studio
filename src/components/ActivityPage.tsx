import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as Blockly from 'blockly/core';
import type { ActivityDef, BlockNode, StepCheck } from '../activities/schema';
import { startJson, toWorkspaceJson } from '../activities/schema';
import { BLOCK_MAP, CATEGORY_MAP } from '../blocks/catalog';
import { setOpenBlockHandler } from '../blocks/register';
import { getEngine, preloadImageModel } from '../engine';
import { planToCode } from '../runner/codegen';
import { workspaceToPlan } from '../runner/plan';
import { emptyResult, Runner, type ResultState, type RunStatus } from '../runner/runner';
import { downloadProject, getStore, parseProjectFile, type ProgressRecord, type SavedProject, type UploadedFile } from '../storage/store';
import { grade, type GradeResult } from '../challenges/grade';
import type { StepInfo } from '../engine/types';
import { BlockEditor } from './BlockEditor';
import { GuidePanel } from './GuidePanel';
import { photoStore } from './photos';
import { soundStore } from './sounds';
import type { CardSortDef } from './elementary';
import { ResultPanel, type Tab } from './ResultPanel';
import { TeacherPanel } from './Teacher';
import { setElemOverrides } from '../blocks/middleFields';
import { HOME, PROBLEMS_HASH, setLevel, type Level } from '../level';
import { charEmit } from '../character/bus';
import { unlockNext } from '../character/prefs';
import { CharacterDock, type BlockInfo } from '../character/Dock';
import type { Stage } from '../character/events';

type Progress = SavedProject['progress'];

export function ActivityPage({ activity, useSolution }: { activity: ActivityDef; useSolution: boolean }) {
  const lv: Level = activity.level ?? 'high';
  const middle = lv !== 'high'; // 중학교·초등: 쉬운 칸, 코드 숨김
  const elem = lv === 'elementary';
  setElemOverrides({ twoSteps: activity.twoSteps, blockIcons: activity.blockIcons, blockNames: activity.blockNames });
  setLevel(lv); // 블록을 만들기 전에 정해야 3단계·2단계 칸이 적용된다
  const store = getStore();
  const ws = useRef<Blockly.WorkspaceSvg | null>(null);
  const runner = useRef<Runner | null>(null);
  const [initial, setInitial] = useState<unknown>(null);
  const [result, setResult] = useState<ResultState>(emptyResult);
  const [status, setStatus] = useState<RunStatus>('idle');
  const [tab, setTab] = useState<Tab>('chart');
  const [progress, setProgress] = useState<Progress>({ step: 0, completed: [], quiz: {} });
  const [runs, setRuns] = useState(0);
  const [runsAtStep, setRunsAtStep] = useState(0);
  const [files, setFiles] = useState<UploadedFile[]>([]);
  const [toast, setToast] = useState('');
  const [savedAt, setSavedAt] = useState('');
  const [blockInfo, setBlockInfo] = useState<string | null>(null);
  const [wsVersion, setWsVersion] = useState(0);
  const [showCode, setShowCode] = useState(false);
  const [teacher, setTeacher] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  // 교사 진행 모드 (초등 기본 수업 형태: 교사가 큰 화면에서 단계를 넘긴다)
  const [pace, setPace] = useState(false);
  useEffect(() => { store.getSettings().then((x) => setTeacher(!!x.teacherMode)); }, [store]);
  const [record, setRecord] = useState<ProgressRecord | null>(null);
  const [grades, setGrades] = useState<Record<string, GradeResult>>({});

  const usesWebcam = activity.toolbox.includes('data_webcam');
  const usesDraw = activity.toolbox.includes('data_doodle');
  const usesSound = activity.toolbox.includes('data_sound');
  const widgets = new Set(activity.steps.map((x) => x.widget));
  const cardSort = (activity as { cardSort?: CardSortDef }).cardSort;
  const tabs: Tab[] = useMemo(() => {
    const t: Tab[] = ['chart', 'data'];
    if (usesWebcam) t.splice(0, 2, 'webcam', 'chart');
    if (usesDraw) t.splice(0, 2, 'draw', 'chart');
    if (usesSound) t.splice(0, 2, 'sound', 'chart');
    if (widgets.has('line_game')) t.push('line');
    if (cardSort || widgets.has('card_sort')) t.unshift('sort');
    if (elem && !activity.toolbox.some((b) => b.startsWith('data_sample') || b === 'data_csv')) { const k = t.indexOf('data'); if (k >= 0) t.splice(k, 1); }
    if (!middle) t.push('code'); // 중학교는 수식·코드를 숨긴다 // 읽기 전용 코드 보기는 모든 단원에서 열어 둔다 (교사 판단으로 숨길 수 있게 showCode 예약)
    return t;
  }, [activity, usesWebcam]);

  // ---------- 불러오기 ----------
  useEffect(() => {
    let alive = true;
    (async () => {
      const saved = useSolution ? null : await store.load(activity.id);
      if (!alive) return;
      // 예전(블록이 미리 맞춰진 채 시작) 저장본은 작업대를 쓰지 않고, 흩어진 블록에서 다시 시작한다
      const keep = saved?.layout === 'parts' ? saved.workspace : undefined;
      setInitial(keep ?? (useSolution && activity.solution ? toWorkspaceJson(activity.solution) : startJson(activity)));
      if (saved) { setProgress(saved.progress); setSavedAt(saved.updatedAt); }
      setFiles(await store.listFiles());
      setRecord(await store.getRecord());
      setTab(usesWebcam ? 'webcam' : usesDraw ? 'draw' : usesSound ? 'sound' : 'chart');
      if (usesWebcam) preloadImageModel();
    })();
    return () => { alive = false; runner.current?.stop(); };
  }, [activity.id, useSolution]); // eslint-disable-line react-hooks/exhaustive-deps

  const showToast = useCallback((t: string) => { setToast(t); window.setTimeout(() => setToast((x) => (x === t ? '' : x)), 3500); }, []);

  useEffect(() => { setOpenBlockHandler((type) => setBlockInfo(type)); }, []);

  // ---------- 저장 ----------
  const save = useCallback(async (p: Progress) => {
    if (!ws.current || useSolution) return;
    const project: SavedProject = {
      format: 'mlblocks-project', version: 1, activityId: activity.id,
      workspace: Blockly.serialization.workspaces.save(ws.current), progress: p, updatedAt: new Date().toISOString(), layout: 'parts',
    };
    try { await store.save(project); setSavedAt(project.updatedAt); } catch { showToast('기기 저장 공간이 부족해 저장하지 못했어요.'); }
  }, [activity.id, store, useSolution, showToast]);

  const progressRef = useRef(progress);
  /** 다음에 붙일 블록 하나만 알려 준다: 작업대에 있으면 깜빡이고, 없으면 꾸러미 이름을 말한다 */
  const assembleHint = useCallback((): string => {
    const w = ws.current; const guide = activity.assembleGuide ?? activity.solution;
    if (!w || !guide) return '';
    const order: string[] = [];
    const walk = (ns: BlockNode[]) => ns.forEach((n) => { if (n.type !== 'flow_start') order.push(n.type); Object.values(n.inputs ?? {}).forEach(walk); });
    walk(guide);
    const all = w.getAllBlocks(false);
    const have: Record<string, number> = {};
    all.filter((b) => b.getRootBlock().type === 'flow_start' && b.type !== 'flow_start').forEach((b) => { have[b.type] = (have[b.type] ?? 0) + 1; });
    const need: Record<string, number> = {};
    const next = order.find((t) => { need[t] = (need[t] ?? 0) + 1; return need[t] > (have[t] ?? 0); });
    if (!next) return '필요한 블록이 모두 붙어 있어요. ▶ 실행을 눌러 보세요.';
    const spec = BLOCK_MAP[next];
    const name = (spec?.message ?? next).replace(/%\d/g, '…').replace(/\s+/g, ' ').trim();
    const loose = all.find((b) => b.type === next && b.getRootBlock().type !== 'flow_start');
    charEmit({ kind: 'hint', group: spec ? CATEGORY_MAP[spec.category].name : undefined });
    if (loose) {
      (loose as Blockly.BlockSvg).select();
      w.centerOnBlock(loose.id);
      const el = (loose as Blockly.BlockSvg).getSvgRoot();
      el.classList.add('ml-hint'); setTimeout(() => el.classList.remove('ml-hint'), 2400);
      return `다음은 깜빡이는 '${name}' 블록이에요. 알맞은 자리에 끌어다 붙여 보세요.`;
    }
    return `다음은 왼쪽 '${spec ? CATEGORY_MAP[spec.category].name : ''}' 묶음의 '${name}' 블록이에요.`;
  }, [activity]);
  progressRef.current = progress;

  // ---------- 실행 ----------
  const clearMarks = () => {
    for (const b of ws.current?.getAllBlocks(false) ?? []) {
      if (b.getField('PREVIEW')) b.setFieldValue('', 'PREVIEW');
      b.setWarningText(null);
    }
  };

  const makeRunner = () => new Runner(getEngine(), {
    highlight: (id) => ws.current?.highlightBlock(id),
    warn: (id, msg) => {
      const b = ws.current?.getBlockById(id);
      if (!b) return;
      b.setWarningText(msg);
      const icon = b.getIcon(Blockly.icons.IconType.WARNING);
      if (icon && 'setBubbleVisible' in icon) (icon as unknown as { setBubbleVisible(v: boolean): void }).setBubbleVisible(true);
    },
    preview: (id, text) => { const b = ws.current?.getBlockById(id); if (b?.getField('PREVIEW')) b.setFieldValue(text, 'PREVIEW'); },
    error: (id, msg) => {
      const b = id ? ws.current?.getBlockById(id) : null;
      if (b) {
        b.setWarningText(msg);
        const icon = b.getIcon(Blockly.icons.IconType.WARNING);
        if (icon && 'setBubbleVisible' in icon) (icon as unknown as { setBubbleVisible(v: boolean): void }).setBubbleVisible(true);
        b.select();
      }
      showToast(msg);
      charEmit({ kind: 'error', message: msg });
    },
    panel: (u) => setResult((prev) => {
      const next = u(prev);
      if (next.focus && next.focus !== prev.focus) setTab(next.focus);
      return { ...next, focus: undefined };
    }),
    status: setStatus,
  }, {
    getPhotos: (n) => photoStore.get(n),
    getSounds: (k) => soundStore.get(k),
    getCsv: (name) => (name ? files.find((f) => f.name === name || f.name === `${name}.csv`) : files[files.length - 1]),
  });

  const usedBlocks = () => (ws.current?.getAllBlocks(false) ?? []).filter((b) => b.isEnabled() && b.getRootBlock().type === 'flow_start' && b.type !== 'flow_start');

  async function gradeRun(metrics: Record<string, number>, history: StepInfo[]) {
    if (!activity.challenges?.length) return;
    const blocks = usedBlocks();
    const m = { ...metrics, blocks: blocks.length };
    const out: Record<string, GradeResult> = {};
    const rec = record ? { ...record, challenges: { ...record.challenges } } : null;
    for (const card of activity.challenges) {
      const g = grade(card, m, history, blocks.map((b) => b.type));
      out[card.id] = g;
      if (g.passed && rec && !useSolution) {
        const first = !rec.challenges[`${activity.id}/${card.id}`];
        rec.challenges[`${activity.id}/${card.id}`] = { passedAt: new Date().toISOString(), values: m };
        charEmit({ kind: 'pass', card: card.id, unlocked: first ? unlockNext() : undefined });
      } else if (g.passed) charEmit({ kind: 'pass', card: card.id });
    }
    setGrades(out);
    if (rec && !useSolution) { setRecord(rec); await store.saveRecord(rec); }
    const passedNow = activity.challenges.filter((c) => out[c.id].passed);
    if (passedNow.length && !useSolution) showToast(`🏅 도전 통과: ${passedNow.map((c) => c.title).join(', ')}`);
  }

  async function completeActivity() {
    if (!record || useSolution) return;
    const rec = { ...record, activities: { ...record.activities, [activity.id]: { completedAt: new Date().toISOString() } } };
    setRecord(rec); await store.saveRecord(rec);
    showToast(activity.track === 'history' ? '활동을 마쳤어요! 연표에서 다음 모델로 넘어가 보세요.' : '활동을 마쳤어요! 단계 지도에서 다음 활동이 열렸는지 확인해 보세요.');
  }

  async function run(stepMode = false, seed?: number) {
    if (!ws.current) return;
    const r = runner.current;
    if (r?.running) { if (stepMode) r.stepOnce(); else r.resume(); return; }
    let plan;
    try { plan = workspaceToPlan(ws.current); } catch (e) { showToast((e as Error).message); return; }
    clearMarks();
    const nr = makeRunner();
    runner.current = nr;
    charEmit({ kind: 'runStart' });
    const res = await nr.run(plan, { stepMode, seed: seed ?? (useSolution ? 42 : undefined) });
    const loose = ws.current.getTopBlocks(false).filter((b) => b.type !== 'flow_start' && !b.isShadow()).length;
    if (loose) showToast(`'실행하면' 아래에 붙지 않은 블록 묶음 ${loose}개는 실행되지 않았어요. 흐리게 보이는 블록을 이어 붙여 보세요.`);
    if (res.ok) {
      setRuns((n) => n + 1);
      lastMetrics.current = res.metrics;
      await gradeRun(res.metrics, res.ctx.history);
    }
  }
  const lastMetrics = useRef<Record<string, number>>({});
  const charBlocks = useMemo<BlockInfo[]>(() => {
    void wsVersion;
    const w = ws.current; if (!w) return [];
    return w.getAllBlocks(true).filter((b) => b.isEnabled() && b.getRootBlock().type === 'flow_start' && b.type !== 'flow_start').map((b) => {
      const fields: Record<string, unknown> = {};
      for (const inp of b.inputList) for (const f of inp.fieldRow) if (f.name) fields[f.name] = f.getValue();
      return { type: b.type, fields };
    });
  }, [wsVersion]);
  const pause = () => runner.current?.pause();
  const reset = () => { runner.current?.stop(); clearMarks(); setResult((p) => ({ ...emptyResult(), dataset: p.dataset, kHistory: p.kHistory, kInertia: p.kInertia })); setStatus('idle'); };

  // 자동 테스트(Q2)용 훅: window.__mlblocks.run() 은 실행이 끝나면 결과를 돌려준다
  const resultRef = useRef(result);
  resultRef.current = result;
  const gradesRef = useRef(grades);
  gradesRef.current = grades;
  useEffect(() => {
    (window as unknown as Record<string, unknown>).__mlblocks = {
      activity: activity.id,
      run: async (seed = 42) => { await run(false, seed); await new Promise((r) => setTimeout(r, 50)); return resultRef.current; },
      metrics: () => lastMetrics.current,
      grades: () => gradesRef.current,
      result: () => resultRef.current,
      workspace: () => ws.current && Blockly.serialization.workspaces.save(ws.current),
      ws: () => ws.current,
      // QA: 작업대의 그림·소리·사진 블록에 시험용 예시를 넣는다
      fixtures: async () => {
        const { seedFixtures } = await import('./fixtures');
        seedFixtures((ws.current?.getAllBlocks(true) ?? []).filter((b) => ['data_doodle', 'data_sound', 'data_webcam'].includes(b.type)).map((b) => ({ type: b.type, cls: String(b.getFieldValue('CLASS')).trim() })));
      },
    };
  });

  // ---------- 단계 확인 ----------
  const checkOk = useCallback((c: StepCheck | null | undefined): boolean => {
    if (!c) return true;
    const blocks = ws.current?.getAllBlocks(false) ?? [];
    void wsVersion;
    switch (c.type) {
      case 'hasBlock': return blocks.some((b) => b.type === c.block && b.isEnabled() && b.getRootBlock().type === 'flow_start');
      case 'ran': return runs > runsAtStep;
      case 'runs': return runs - runsAtStep >= c.count;
      case 'accuracyAtLeast': return (result.accuracy?.value ?? 0) >= c.value;
      default: return true;
    }
  }, [runs, runsAtStep, result.accuracy, wsVersion]);

  const goStep = (i: number) => {
    const p = { ...progress, step: i, completed: [...new Set([...progress.completed, progress.step])] };
    setProgress(p); setRunsAtStep(runs); save(p);
    const w = activity.steps[i]?.widget;
    const map: Record<string, Tab> = { data: 'data', chart: 'chart', webcam: 'webcam', code: 'code', draw: 'draw', sound: 'sound', line_game: 'line', card_sort: 'sort' };
    if (w && map[w] && tabs.includes(map[w])) setTab(map[w]);
  };
  const answerQuiz = (i: number, choice: number) => {
    const p = { ...progress, quiz: { ...progress.quiz, [i]: choice } };
    setProgress(p); save(p);
  };

  // ---------- 파일 ----------
  async function upload(f: File) {
    if (f.size > 2_000_000) { showToast('2MB보다 작은 CSV만 올릴 수 있어요.'); return; }
    const text = await f.text();
    try {
      await getEngine().parseCSV(text, { name: f.name });
    } catch (e) { showToast(`CSV를 읽지 못했어요: ${(e as Error).message}`); return; }
    await store.saveFile({ name: f.name, text, uploadedAt: new Date().toISOString() });
    setFiles(await store.listFiles());
    showToast(`'${f.name}'을 올렸어요. CSV 불러오기 블록의 파일 칸에 이름을 적으세요.`);
  }

  function exportProject() {
    if (!ws.current) return;
    downloadProject({ format: 'mlblocks-project', version: 1, activityId: activity.id, workspace: Blockly.serialization.workspaces.save(ws.current), progress, updatedAt: new Date().toISOString() });
  }
  async function importProject(f: File) {
    try {
      const p = parseProjectFile(await f.text());
      if (p.activityId !== activity.id) { showToast(`이 파일은 ${p.activityId} 활동의 작품이에요.`); return; }
      const backup = Blockly.serialization.workspaces.save(ws.current!);
      try {
        ws.current?.clear();
        Blockly.serialization.workspaces.load(p.workspace as Record<string, unknown>, ws.current!);
      } catch {
        ws.current?.clear();
        Blockly.serialization.workspaces.load(backup, ws.current!);
        throw new Error('작품 파일의 블록을 읽지 못했어요. 지금 블록은 그대로 두었어요.');
      }
      setProgress(p.progress); save(p.progress);
      showToast('작품을 불러왔어요.');
    } catch (e) { showToast((e as Error).message); }
  }
  function restoreStart() {
    if (!ws.current || !confirmReset()) return;
    ws.current.clear();
    Blockly.serialization.workspaces.load(startJson(activity), ws.current);
  }
  const [confirming, setConfirming] = useState(false);
  function confirmReset() { if (!confirming) { setConfirming(true); showToast('한 번 더 누르면 처음 상태(흩어진 블록)로 되돌려요.'); setTimeout(() => setConfirming(false), 3000); return false; } setConfirming(false); return true; }

  const webcamClasses = useMemo(() => {
    void wsVersion;
    return [...new Set((ws.current?.getAllBlocks(false) ?? []).filter((b) => b.type === 'data_webcam').map((b) => String(b.getFieldValue('CLASS')).trim()).filter(Boolean))];
  }, [wsVersion]);

  const soundClasses = useMemo(() => {
    void wsVersion;
    return [...new Set((ws.current?.getAllBlocks(true) ?? []).filter((b) => b.type === 'data_sound').map((b) => String(b.getFieldValue('CLASS')).trim()).filter(Boolean))];
  }, [wsVersion]);
  const drawClasses = useMemo(() => {
    void wsVersion;
    return [...new Set((ws.current?.getAllBlocks(true) ?? []).filter((b) => b.type === 'data_doodle').map((b) => String(b.getFieldValue('CLASS')).trim()).filter(Boolean))];
  }, [wsVersion]);

  const code = useMemo(() => {
    void wsVersion;
    if (!ws.current) return '';
    try { return planToCode(workspaceToPlan(ws.current)); } catch (e) { return `# ${(e as Error).message}`; }
  }, [wsVersion]);

  const running = status === 'running' || status === 'stepping' || status === 'paused';
  const info = blockInfo ? BLOCK_MAP[blockInfo] : null;

  return (
    <div className={`activity ${pace ? 'pace' : ''}`}>
      <header className="toolbar">
        <a href={activity.problem ? PROBLEMS_HASH[lv] : activity.track === 'history' ? '#history' : HOME[lv]} className="back" aria-label="활동 목록으로">←</a>
        <div className="title"><span className="aid">{activity.id}</span> {activity.title}</div>
        <div className="run-controls" role="group" aria-label="실행">
          <button className="btn run" onClick={() => run(false)} disabled={status === 'running'} title="실행 (Ctrl+Enter)">▶ {status === 'paused' || status === 'stepping' ? '이어서' : '실행'}</button>
          <button className="btn" onClick={() => run(true)} title="한 블록씩 실행">⏭ 한 칸</button>
          <button className="btn" onClick={pause} disabled={status !== 'running'}>⏸ 멈춤</button>
          <button className="btn" onClick={reset} disabled={!running && status === 'idle'}>⟲ 처음부터</button>
          <span className={`status s-${status}`}>{STATUS_TEXT[status]}</span>
        </div>
        <div className="file-controls">
          {teacher && !activity.problem && <button className={`btn ghost ${showGuide ? 'on' : ''}`} onClick={() => setShowGuide(!showGuide)}>📋 지도안</button>}
          {teacher && !activity.problem && <button className={`btn ghost ${pace ? 'on' : ''}`} onClick={() => setPace(!pace)} title="교사가 넘길 때까지 다음 단계를 잠그고 글씨를 크게 해요">🧑‍🏫 진행 모드</button>}
          {!middle && <button className={`btn ghost ${showCode ? 'on' : ''}`} onClick={() => { setShowCode(!showCode); setTab(showCode ? 'chart' : 'code'); }}>{'</>'} 코드</button>}
          <button className="btn ghost" onClick={exportProject}>내보내기</button>
          <label className="btn ghost">가져오기<input type="file" accept=".json" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) importProject(f); e.target.value = ''; }} /></label>
          <button className="btn ghost" onClick={restoreStart}>처음 상태로</button>
          <span className="muted small">{useSolution ? '모범 답안 (저장 안 함)' : savedAt ? `기기에 저장됨 ${new Date(savedAt).toLocaleTimeString('ko-KR', { hour: '2-digit', minute: '2-digit' })}` : ''}</span>
        </div>
      </header>
      {showGuide && <TeacherPanel id={activity.id} onClose={() => setShowGuide(false)} />}
      <div className="workspace-row">
        <GuidePanel activity={activity} progress={progress} canNext={checkOk(activity.steps[progress.step]?.check)} onStep={goStep} onQuiz={answerQuiz} onAssembleHint={assembleHint}
          grades={grades} record={record} onComplete={completeActivity} elem={elem} pace={pace} ranThisStep={runs > runsAtStep} />
        <main className="editor" onKeyDown={(e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) run(false); }}>
          {initial !== null && (
            <BlockEditor
              key={activity.id + (useSolution ? ':s' : '')}
              toolbox={activity.toolbox}
              initial={initial}
              onReady={(w) => { ws.current = w; setWsVersion((v) => v + 1); }}
              onChange={() => { setWsVersion((v) => v + 1); save(progressRef.current); }}
              onToast={showToast}
            />
          )}
        </main>
        <ResultPanel result={result} tab={tab} onTab={setTab} tabs={tabs} webcamClasses={webcamClasses} drawClasses={drawClasses} soundClasses={soundClasses} cardSort={cardSort} code={code}
          files={files} onUpload={upload} onRemoveFile={async (n) => { await store.removeFile(n); setFiles(await store.listFiles()); }} />
      </div>
      {toast && <div className="toast" role="status">{toast}</div>}
      <CharacterDock level={lv} status={status} result={result} metrics={lastMetrics.current} blocks={charBlocks} runs={runs} stage={(activity as { stage?: Stage }).stage} />
      {info && (
        <div className="modal-back" onClick={() => setBlockInfo(null)}>
          <div className="modal" role="dialog" aria-label="블록 열어보기" onClick={(e) => e.stopPropagation()}>
            <div className="chip" style={{ background: CATEGORY_MAP[info.category].colour }}>{CATEGORY_MAP[info.category].name}</div>
            <h3>{info.message.replace(/%\d/g, '[ ]')}</h3>
            <p>{info.help}</p>
            {info.inside && (
              <>
                <h4>블록 안을 열어 보면</h4>
                <ol className="inside">{info.inside.map((t) => <li key={t}>{t}</li>)}</ol>
              </>
            )}
            <button className="btn" onClick={() => setBlockInfo(null)}>닫기</button>
          </div>
        </div>
      )}
    </div>
  );
}

const STATUS_TEXT: Record<RunStatus, string> = {
  idle: '', running: '실행 중…', paused: '멈춤', stepping: '한 칸씩 실행 중', done: '✔ 실행 끝', error: '⚠ 오류', stopped: '중단됨',
};
