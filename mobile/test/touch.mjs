/** 손가락 조작: 묶음 열기 → 블록 꺼내기 → 이어 붙이기 → 다음 단계 → 실행 → 뒤로 가기. 먼저 npm run build */
import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';
import { mkdirSync } from 'node:fs';
const { chromium } = createRequire(import.meta.url)('playwright');
const here = import.meta.dirname;
mkdirSync(`${here}/../shots`, { recursive: true });
const srv = spawn('npx', ['vite', 'preview', '--port', '4199', '--strictPort', '--outDir', 'www'], { cwd: `${here}/..`, stdio: 'ignore', detached: true });
const done = (c) => { try { process.kill(-srv.pid); } catch { /* 이미 끝남 */ } process.exit(c); };
const check = (ok, name) => { console.log(ok ? '✔' : '✘', name); if (!ok) process.exitCode = 1; };
try {
  await new Promise((r) => setTimeout(r, 2500));
  const b = await chromium.launch();
  const page = await (await b.newContext({ viewport: { width: 390, height: 780 }, hasTouch: true, isMobile: true, locale: 'ko-KR' })).newPage();
  const cdp = await page.context().newCDPSession(page);
  const touch = (type, x, y) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y }] });
  const drag = async (x0, y0, x1, y1) => { await touch('touchStart', x0, y0); await page.waitForTimeout(60); for (let i = 1; i <= 14; i++) { await touch('touchMove', x0 + (x1 - x0) * i / 14, y0 + (y1 - y0) * i / 14); await page.waitForTimeout(16); } await touch('touchEnd'); await page.waitForTimeout(450); };
  const snap = (n) => page.screenshot({ path: `${here}/../shots/touch-${n}.png` });
  const state = () => page.evaluate(() => { const w = window.__mlblocks.ws(); const start = w.getAllBlocks(false).find((x) => x.type === 'flow_start'); return { all: w.getAllBlocks(false).length, chain: start.getDescendants(false).map((x) => x.type), scale: w.scale }; });
  /** 블록의 잡을 곳(왼쪽 위)과, 마지막으로 붙은 블록의 아래 */
  const at = (type) => page.evaluate((t) => { const w = window.__mlblocks.ws(); const k = w.getAllBlocks(false).find((x) => x.type === t && x.getRootBlock().type !== 'flow_start') ?? w.getAllBlocks(false).find((x) => x.type === t); const r = k.pathObject.svgPath.getBoundingClientRect(); return { x: r.left, y: r.top, h: r.height }; }, type);

  await page.goto('http://localhost:4199/#H2'); await page.waitForSelector('.ph-tabs');
  await page.tap('.step-nav .btn:last-child');
  await page.tap('.ph-tabs button:nth-child(2)'); await page.waitForTimeout(400);
  await snap('1step');
  const before = await state();
  // 흩어진 '예제 데이터 불러오기'를 '실행하면' 아래로
  const s = await at('flow_start'), d = await at('data_sample');
  await drag(d.x + 14, d.y + d.h / 2, s.x + 16, s.y + s.h + 10);
  const one = await state();
  check(one.chain.includes('data_sample'), '손가락으로 끌어 블록을 이어 붙인다');
  // 묶음에서 새 블록 꺼내기
  await page.locator('.blocklyToolboxCategory').nth(1).tap(); await page.waitForTimeout(400);
  await snap('2flyout');
  const f = await page.evaluate(() => { const r = window.__mlblocks.ws().getFlyout().getWorkspace().getTopBlocks(true)[0].pathObject.svgPath.getBoundingClientRect(); return { x: r.left, y: r.top, h: r.height, w: r.width }; });
  await drag(f.x + 16, f.y + f.h / 2, 150, 560);
  const two = await state();
  check(two.all === one.all + 1, `묶음에서 블록을 꺼낸다 (${one.all} → ${two.all})`);
  await snap('3placed');
  // 두 번째 안드로이드식 뒤로 가기는 목록으로
  await page.tap('.ph-more'); await page.waitForTimeout(150); await snap('4menu');
  check(await page.locator('.file-controls').isVisible(), '⋯ 메뉴가 열린다');
  await page.tap('.ph-tabs button:nth-child(1)'); await page.waitForTimeout(150);
  check(!(await page.locator('.file-controls').isVisible()), '다른 곳을 누르면 메뉴가 닫힌다');
  await page.reload(); await page.waitForSelector('.ph-tabs'); await page.waitForTimeout(500);
  check((await state()).chain.includes('data_sample'), '다시 열어도 작업이 남아 있다');
  await page.setViewportSize({ width: 780, height: 360 }); await page.tap('.ph-tabs button:nth-child(2)'); await page.waitForTimeout(400); await snap('5landscape');
  await page.setViewportSize({ width: 390, height: 780 });
  await page.tap('a.back'); await page.waitForTimeout(300);
  check(!(await page.locator('.ph-tabs').count()), '← 로 목록에 돌아간다');
  console.log('배율', before.scale.toFixed(2));
  await b.close();
} catch (e) { console.error(e); process.exitCode = 1; }
done(process.exitCode ?? 0);
