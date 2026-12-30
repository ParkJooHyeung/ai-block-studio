/** 에뮬레이터·연결된 안드로이드 기기에 설치된 앱을 켜서 실제 웹뷰로 활동을 돌려 본다 */
import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync } from 'node:fs';
const { _android } = createRequire(import.meta.url)('playwright');
const pkg = 'io.github.parkjoohyeung.mlblocks.debug';
const out = `${import.meta.dirname}/../shots`;
mkdirSync(out, { recursive: true });
const [device] = await _android.devices();
let fail = 0;
const t0 = Date.now();
const check = (ok, name) => { console.log(ok ? '✔' : '✘', name, `(${Math.round((Date.now() - t0) / 1000)}초)`); if (!ok) fail++; };
const snap = async (n) => writeFileSync(`${out}/android-${n}.png`, await device.screenshot());
for (const p of ['CAMERA', 'RECORD_AUDIO']) await device.shell(`pm grant ${pkg} android.permission.${p}`);
await device.shell(`am start -W -n ${pkg}/io.github.parkjoohyeung.mlblocks.MainActivity`);
console.log('앱 실행, 웹뷰 기다리는 중');
const page = await (await device.webView({ pkg }, { timeout: 60000 })).page();
page.setDefaultTimeout(60000);
await page.waitForSelector('.level-card');
await new Promise((r) => setTimeout(r, 2000));
console.log(await page.evaluate(() => navigator.userAgent));
await snap('home');
check(await page.evaluate(() => !!window.Capacitor?.isNativePlatform()), '앱 안에서 실행 중');
for (const id of ['E1', 'E2', 'H2', 'H9']) {
  await page.evaluate((h) => { location.hash = h; }, `#${id}-solution`);
  await page.waitForFunction((x) => window.__mlblocks?.activity === x, id);
  await page.waitForTimeout(800);
  await page.evaluate(() => window.__mlblocks.fixtures());
  await page.evaluate(() => document.querySelector('.btn.run').click());
  const st = await page.waitForFunction(() => { const t = document.querySelector('.status')?.textContent ?? ''; return /끝|오류|중단/.test(t) && t; }, null, { timeout: 90000 }).then((h) => h.jsonValue()).catch(() => '시간 초과');
  const toast = await page.evaluate(() => document.querySelector('.toast')?.textContent ?? '');
  check(st.includes('끝'), `${id} 실행: ${st} ${st.includes('끝') ? '' : toast}`);
  await snap(id);
}
// 상태 표시줄과 아래 막대가 앱 단추를 가리지 않는지
const inset = await page.evaluate(() => {
  const px = (n) => parseFloat(getComputedStyle(document.documentElement).getPropertyValue(`--safe-area-inset-${n}`)) || 0;
  const tab = document.querySelector('.ph-tabs button').getBoundingClientRect(), back = document.querySelector('a.back').getBoundingClientRect();
  return { top: px('top'), bottom: px('bottom'), backTop: back.top, tabBottom: innerHeight - tab.bottom };
});
check(inset.backTop >= inset.top - 1 && inset.tabBottom >= inset.bottom - 1, `화면 가장자리 ${JSON.stringify(inset)}`);
// 뒤로 가기: 결과 화면에서 목록으로
await device.shell('input keyevent 4'); await page.waitForTimeout(1000);
check(await page.evaluate(() => !document.querySelector('.ph-tabs')), '뒤로 가기 단추로 목록에 돌아간다');
// 카메라
await page.evaluate(() => { location.hash = '#H9'; }); await page.waitForSelector('.ph-tabs');
await page.evaluate(() => document.querySelector('.ph-tabs button:nth-child(3)').click());
const cam = await page.evaluate(async () => { try { const s = await navigator.mediaDevices.getUserMedia({ video: true, audio: true }); const k = s.getTracks().map((t) => t.kind).sort().join(); s.getTracks().forEach((t) => t.stop()); return k; } catch (e) { return String(e); } });
check(cam === 'audio,video', `카메라와 마이크: ${cam}`);
// 기록이 앱을 껐다 켜도 남는지
await page.evaluate(() => localStorage.setItem('mlblocks:smoke', '1'));
await device.shell('input keyevent 3'); await new Promise((r) => setTimeout(r, 3000));
const saved = String(await device.shell(`run-as ${pkg} cat files/mlblocks-backup.json`));
check(saved.includes('mlblocks:smoke'), '홈으로 나가면 작품을 백업한다');
await device.close();
process.exit(fail ? 1 : 0);
