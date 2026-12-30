/**
 * 휴대폰 크기 화면에서 앱을 돌려 본다. 먼저 npm run build.
 *   node test/phone.mjs              모든 활동: 화면 넘침, 모범 답안 실행, 오류
 *   node test/phone.mjs E1,M3 --shots  고른 활동만, 화면 사진 저장(shots/)
 */
import { createServer } from 'node:http';
import { readFile, mkdir, readdir } from 'node:fs/promises';
import { extname, join, resolve } from 'node:path';
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');

const here = import.meta.dirname, www = resolve(here, '../www');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.svg': 'image/svg+xml', '.png': 'image/png' };
const server = createServer(async (q, s) => {
  let p = join(www, decodeURIComponent(new URL(q.url, 'http://x').pathname));
  if (!extname(p) && !p.endsWith('/')) p = join(www, '/'); // 앱의 내장 서버처럼: 확장자가 없으면 index.html
  try { const b = await readFile(p.endsWith('/') ? join(p, 'index.html') : p); s.writeHead(200, { 'content-type': TYPES[extname(p)] ?? (p.endsWith('/') ? 'text/html' : 'application/octet-stream') }); s.end(b); } catch { s.writeHead(404); s.end(); }
}).listen(0);
const base = `http://localhost:${server.address().port}/`;
const shots = process.argv.includes('--shots');
const only = process.argv[2] && !process.argv[2].startsWith('--') ? process.argv[2].split(',') : null;
const files = (await readdir(resolve(here, '../../src/activities/content'))).map((f) => f.replace('.json', ''));
const ids = only ?? files.sort((a, b) => a[0].localeCompare(b[0]) || a.slice(1) - b.slice(1));
if (shots) await mkdir(resolve(here, '../shots'), { recursive: true });

const browser = await chromium.launch({ args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] });
const ctx = await browser.newContext({ viewport: { width: 360, height: 740 }, hasTouch: true, isMobile: true, locale: 'ko-KR' });
const page = await ctx.newPage();
await page.addInitScript(() => { globalThis.__autoPrefs = true; }); // T25: 학습자가 고르는 단계를 자동으로
let errors = [];
page.on('pageerror', (e) => errors.push(`pageerror ${e.message}`));
page.on('response', (r) => { if (r.status() === 404) errors.push(`404 ${r.url().replace(base, '')}`); });
const snap = (n) => shots && page.screenshot({ path: resolve(here, `../shots/${n}.png`) });
/** 화면 폭을 넘는 문서와, 화면 밖으로 나간 버튼 */
const overflow = () => page.evaluate(() => {
  const w = innerWidth, out = [];
  if (document.documentElement.scrollWidth > w + 1) out.push(`doc ${document.documentElement.scrollWidth}`);
  for (const b of document.querySelectorAll('button, a.btn, .guide p, .choice')) {
    const r = b.getBoundingClientRect(); const cs = getComputedStyle(b);
    if (!r.width || cs.visibility === 'hidden') continue;
    if (r.right > w + 1 && !b.closest('.tabs, .timeline, .scroll-x, .table-wrap, .attn-wrap, .heads, figure')) out.push(`${b.className || b.tagName}:${(b.textContent ?? '').slice(0, 12)} → ${Math.round(r.right)}`);
  }
  return out;
});

let bad = 0;
for (const h of ['', '#elementary', '#middle', '#high', '#problems', '#history', '#teacher', '#notices', '#P57']) {
  errors = [];
  await page.goto(`${base}${h}`); await page.reload(); await page.waitForTimeout(400);
  const o = await overflow();
  await snap(`home${h.replace('#', '-')}`);
  if (o.length || errors.length) { bad++; console.log(`✘ ${h || 'home'}`, o, errors); } else console.log(`✔ ${h || 'home'}`);
}
for (const id of ids) {
  errors = [];
  await page.goto(`${base}#${id}`); await page.reload();
  await page.waitForSelector('.ph-tabs'); await page.waitForTimeout(300);
  const issues = await overflow();
  await snap(`${id}-1guide`);
  await page.tap('.ph-tabs button:nth-child(2)'); await page.waitForTimeout(250);
  await snap(`${id}-2blocks`);
  await page.goto(`${base}#${id}-solution`); await page.waitForSelector('.ph-tabs'); await page.waitForTimeout(300);
  await page.evaluate(() => window.__mlblocks.fixtures()).catch(() => {});
  await page.tap('.ph-tabs button:nth-child(2)');
  const t0 = Date.now();
  await page.tap('.btn.run');
  await page.waitForFunction(() => /끝|오류|중단/.test(document.querySelector('.status')?.textContent ?? ''), null, { timeout: Number(process.env.RUN_TIMEOUT ?? 180) * 1000 }).catch(() => issues.push('시간 초과'));
  const st = await page.evaluate(() => [document.querySelector('.status')?.textContent, document.documentElement.dataset.pane, document.querySelector('.toast')?.textContent]);
  if (!st[0]?.includes('끝')) issues.push(`실행: ${st[0]} ${st[2] ?? ''}`); else if (st[1] !== 'result') issues.push(`탭 ${st[1]}`);
  await page.waitForTimeout(250);
  issues.push(...await overflow());
  await snap(`${id}-3result`);
  if (issues.length || errors.length) { bad++; console.log(`✘ ${id} ${Date.now() - t0}ms`, issues, errors); } else console.log(`✔ ${id} ${Date.now() - t0}ms`);
}
console.log(bad ? `문제 ${bad}곳` : '모두 통과');
await browser.close(); server.close();
process.exit(bad ? 1 : 0);
