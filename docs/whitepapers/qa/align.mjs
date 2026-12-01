#!/usr/bin/env node
// House-style alignment check for the host site's research pages (RESEARCH-PAGE-STYLE.md, not included in this repository).
//   node qa/align.mjs [--shots DIR] [--report FILE] [--ws ENDPOINT] [--chrome PATH] URL [URL ...]
// For each URL, at 1440x900 and 390x844, in the day and dusk themes, it measures the bar's left item
// (its left x from the viewport's left edge), the bar's right item (its right edge's inset from the
// viewport's right edge), and the left and right x of the main content sheet. All four must match
// the first URL's within 1px at each viewport and theme, and the bar row must fit on one line inside
// the viewport. It exits 1 on a mismatch.
// The elements are found by their data-rp attribute (bar-left, bar-right or content), else by the index's own classes.
// The search walks open shadow roots, so an article mounted in a shadow root is measured too.
// Needs playwright or playwright-core (on NODE_PATH, beside this file, or in PLAYWRIGHT_DIR).
// --ws connects to a running Playwright browser server instead of launching a browser.
// --chrome names a Chromium binary (else CHROME_BIN, else Playwright's own).
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const VIEWPORTS = [{ name: '1440', width: 1440, height: 900 }, { name: '390', width: 390, height: 844 }];
const THEMES = ['day', 'dusk'];
const TOL = 1;

const argv = process.argv.slice(2);
const opt = {}; const urls = [];
for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (['--shots', '--report', '--ws', '--chrome'].includes(a)) opt[a.slice(2)] = argv[++i];
  else if (a === '-h' || a === '--help') { process.stdout.write(fs.readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').slice(1, 13).join('\n') + '\n'); process.exit(0); }
  else urls.push(a);
}
if (!urls.length) { console.error('usage: node qa/align.mjs [--shots DIR] [--report FILE] [--ws ENDPOINT] [--chrome PATH] URL [URL ...]'); process.exit(2); }

function loadPlaywright() {
  const roots = [process.env.PLAYWRIGHT_DIR, HERE, path.join(HERE, '..'), process.cwd(), ...(process.env.NODE_PATH || '').split(path.delimiter)].filter(Boolean);
  for (const name of ['playwright', 'playwright-core']) {
    for (const r of roots) { try { return createRequire(path.join(r, 'x.js'))(name); } catch { /* next */ } }
  }
  console.error('playwright not found. Install it anywhere and set PLAYWRIGHT_DIR to the directory holding node_modules.'); process.exit(2);
}

// Runs in the page: first visible match of each selector list, searching open shadow roots too.
const MEASURE = () => {
  const roots = [document];
  for (let i = 0; i < roots.length; i++) roots[i].querySelectorAll('*').forEach(el => { if (el.shadowRoot) roots.push(el.shadowRoot); });
  const find = sels => {
    for (const s of sels) for (const r of roots) for (const el of r.querySelectorAll(s)) {
      const b = el.getBoundingClientRect();
      if (b.width > 0 && b.height > 0 && getComputedStyle(el).visibility !== 'hidden') return { sel: s, left: b.left, right: b.right };
    }
    return null;
  };
  return {
    barLeft: find(['[data-rp="bar-left"]', '.fs-mark']),
    barRight: find(['[data-rp="bar-right"]', '#fs-theme']),
    content: find(['[data-rp="content"]', '.fsa-sheet', '.fs-sheet', 'main.sheet', 'main#doc']),
    vw: document.documentElement.clientWidth,
    // the bar row: its height (52px when it holds one line) and whether anything in it spills past the viewport
    bar: (() => {
      const row = document.querySelector('.fs-bar-in, .bar-in'); if (!row) return null;
      const b = row.getBoundingClientRect(); let spill = 0;
      row.querySelectorAll('*').forEach(el => { const r = el.getBoundingClientRect(); if (r.width > 0 && r.height > 0) spill = Math.max(spill, r.right - document.documentElement.clientWidth, -r.left); });
      return { height: b.height, spill, clipped: row.scrollWidth > row.clientWidth + 1 };
    })(),
    shown: document.documentElement.dataset.theme === 'dusk' ? 'dusk' : 'day',
  };
};

const pw = loadPlaywright();
const browser = opt.ws ? await pw.chromium.connect(opt.ws)
  : await pw.chromium.launch({ executablePath: opt.chrome || process.env.CHROME_BIN || undefined, args: ['--mute-audio'] });
if (opt.shots) fs.mkdirSync(opt.shots, { recursive: true });

const rows = [];
// A page's short name: its file name, or <folder>-index for a folder's index page.
const pageName = u => { const seg = new URL(u).pathname.split('/').filter(Boolean); const f = (seg.pop() || 'index.html').replace(/\.html$/, ''); return f === 'index' && seg.length ? `${seg.pop()}-index` : f; };
try {
  for (const vp of VIEWPORTS) for (const theme of THEMES) {
    const ctx = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
    await ctx.addInitScript(t => { try { localStorage.setItem('fs-theme', t); } catch { /* private mode */ } }, theme);
    for (const url of urls) {
      const page = await ctx.newPage();
      await page.goto(url, { waitUntil: 'load' });
      await page.evaluate(() => document.fonts.ready.then(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))));
      const m = await page.evaluate(MEASURE);
      if (opt.shots) await page.screenshot({ path: path.join(opt.shots, `${pageName(url)}-${vp.name}-${theme}.png`) });
      rows.push({ url, name: pageName(url), vp: vp.name, theme, ...m });
      await page.close();
    }
    await ctx.close();
  }
} finally { await browser.close(); }

const r1 = x => Math.round(x * 10) / 10;
const problems = [];
for (const vp of VIEWPORTS) for (const theme of THEMES) {
  const set = rows.filter(r => r.vp === vp.name && r.theme === theme);
  let ref = null;
  for (const r of set) {
    if (r.shown !== theme) problems.push(`${r.name} ${vp.name} ${theme}: page shows the ${r.shown} theme`);
    if (!r.barLeft || !r.barRight || !r.content) { problems.push(`${r.name} ${vp.name} ${theme}: missing ${['barLeft', 'barRight', 'content'].filter(k => !r[k]).join(', ')}`); continue; }
    r.barR = r.vw - r.barRight.right;
    if (r.bar && (r.bar.height > 53 || r.bar.spill > TOL || r.bar.clipped)) problems.push(`${r.name} ${vp.name} ${theme}: the bar row does not fit (height ${r1(r.bar.height)}, spill ${r1(r.bar.spill)}px${r.bar.clipped ? ', clipped' : ''})`);
    if (!ref) { ref = r; continue; }
    for (const [k, a, b] of [['bar left', r.barLeft.left, ref.barLeft.left], ['bar right inset', r.barR, ref.barR], ['content left', r.content.left, ref.content.left], ['content right', r.content.right, ref.content.right]]) {
      if (Math.abs(a - b) > TOL) problems.push(`${r.name} ${vp.name} ${theme}: ${k} ${r1(a)} vs ${r1(b)} on ${ref.name}`);
    }
  }
}

const head = '| page | viewport | theme | bar left (from left edge) | bar right (from right edge) | content left | content right | bar height |\n|---|---|---|---|---|---|---|---|';
const body = rows.map(r => `| ${r.name} | ${r.vp} | ${r.theme} | ${r.barLeft ? r1(r.barLeft.left) : '—'} | ${r.barR == null ? '—' : r1(r.barR)} | ${r.content ? r1(r.content.left) : '—'} | ${r.content ? r1(r.content.right) : '—'} | ${r.bar ? r1(r.bar.height) : '—'} |`).join('\n');
const verdict = problems.length ? `FAIL: ${problems.length} problem(s): edges over ${TOL}px apart, or a bar that does not fit\n- ${problems.join('\n- ')}` : `PASS: every page's bar items sit at the same viewport insets and its content edges match, within ${TOL}px, at each viewport and theme; every bar row fits on one line`;
const out = `${head}\n${body}\n\n${verdict}\n`;
process.stdout.write(out);
if (opt.report) fs.writeFileSync(opt.report, out);
process.exit(problems.length ? 1 : 0);
