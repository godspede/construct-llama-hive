#!/usr/bin/env node
// QA for the built whitepapers. Run after `node build.mjs`.
//   node qa/check.mjs [slug ...] [--no-shots]
// Per built page: (1) leak scan, (2) headless Chrome at 412x900 and 1280x900 in both themes:
// no horizontal overflow, no console errors, no network requests, (3) keyboard pass over the
// interactive figures, (4) print-to-PDF check, (5) screenshots into qa/shots/ (gitignored).
// Needs puppeteer-core (any install on NODE_PATH or in ../../../../tools) and /usr/bin/google-chrome.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.join(HERE, '..', 'dist');
const SHOTS = path.join(HERE, 'shots');
const CHROME = process.env.CHROME_BIN || '/usr/bin/google-chrome';
const args = process.argv.slice(2);
const noShots = args.includes('--no-shots');
const want = args.filter(a => !a.startsWith('--'));

function loadPuppeteer() {
  const roots = [process.env.PUPPETEER_CORE_DIR, HERE, path.join(HERE, '..'), process.cwd(), ...(process.env.NODE_PATH || '').split(path.delimiter)].filter(Boolean);
  for (const r of roots) { try { return createRequire(path.join(r, 'x.js'))('puppeteer-core'); } catch (e) { if (e.code !== 'MODULE_NOT_FOUND') throw e; } }
  console.error('puppeteer-core not found. Install it anywhere and set PUPPETEER_CORE_DIR to that directory (the one holding node_modules).'); process.exit(2);
}

// Generic leak patterns are inline. Project-private names are read from an untracked local file named by
// HIVE_PRIVATE_TERMS_FILE (one term per line, '#' comments allowed); when it is unset the check is skipped.
const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const privateTerms = (() => {
  const p = process.env.HIVE_PRIVATE_TERMS_FILE;
  if (!p) return [];
  return fs.readFileSync(p, 'utf8').split(/\r?\n/).map(s => s.trim()).filter(s => s && !s.startsWith('#'));
})();
if (!privateTerms.length) console.warn('note: HIVE_PRIVATE_TERMS_FILE is unset or empty; the internal-name check is skipped');
const LEAKS = [
  ['unresolved template token', /\{\{[^}]*\}\}|%%[A-Z0-9_]+%%/],
  ['tailnet host', /\.ts\.net|tail[0-9a-f]{6}/i],
  ['local unix home path', /\/home\/|\/Users\//],
  ['local windows path', /\b[A-Z]:\\(?:Users|Windows|src|dev|work)\\|\b[A-Z]:\\\w/],
  ['internal name', privateTerms.length ? new RegExp('\\b(' + privateTerms.map(esc).join('|') + ')\\b', 'i') : /(?!)/],
  ['session uuid', /\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/i],
  ['private address', /\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+|localhost:\d+)\b/],
  ['external resource', /<(?:link|script|img|iframe|source|video|audio)\b[^>]*\b(?:src|href)="https?:[^"]*"[^>]*>|@import|url\(\s*["']?https?:/i],
];
// Sources are public: they get every leak rule except the template-token one (sources hold {{ }} on purpose) and the external-resource one (docs link out).
const SOURCE_LEAK_NAMES = new Set(['tailnet host', 'local unix home path', 'local windows path', 'internal name', 'session uuid', 'private address']);
const fails = [];
const fail = (page, msg) => { fails.push(`${page}: ${msg}`); };

const pages = fs.readdirSync(DIST).filter(f => f.endsWith('.html')).filter(f => !want.length || want.includes(f.replace(/\.html$/, '')) || f === 'index.html');
if (!pages.length) { console.error('nothing built in dist/; run node build.mjs first'); process.exit(2); }

// ---- leak scan: the built pages and the committed sources ----
// sources too (they are committed to a public repository); this file and the audit notes are skipped
const SRC = path.join(HERE, '..');
const walk = d => fs.readdirSync(d, { withFileTypes: true }).flatMap(e => e.isDirectory() ? (['dist', 'qa', 'node_modules'].includes(e.name) ? [] : walk(path.join(d, e.name))) : [path.join(d, e.name)]);
for (const f of walk(SRC).filter(f => /\.(html|css|js|mjs|json|md)$/.test(f))) {
  const text = fs.readFileSync(f, 'utf8');
  for (const [name, re] of LEAKS.filter(([n]) => SOURCE_LEAK_NAMES.has(n))) { const m = text.match(re); if (m) fail(path.relative(SRC, f), `source leak scan, ${name}: "${m[0].slice(0, 60)}"`); }
}
for (const f of fs.readdirSync(DIST)) {
  const text = fs.readFileSync(path.join(DIST, f), 'utf8');
  for (const [name, re] of LEAKS) {
    if (name === 'external resource' && !f.endsWith('.html')) continue;
    const m = text.match(re);
    if (m) fail(f, `leak scan, ${name}: "${m[0].slice(0, 60)}"`);
  }
  if (f.endsWith('.html') && f !== 'index.html') {
    if (!/<link rel="alternate" type="text\/markdown"/.test(text)) fail(f, 'no markdown alternate link');
    if (!fs.existsSync(path.join(DIST, f.replace(/\.html$/, '.md')))) fail(f, 'markdown companion missing');
    if (!/<script type="application\/json" id="paper-data">/.test(text)) fail(f, 'embedded data missing');
  }
}

// ---- browser checks: overflow, console errors, blocked network, screenshots ----
const puppeteer = loadPuppeteer();
if (!noShots) { fs.rmSync(SHOTS, { recursive: true, force: true }); fs.mkdirSync(SHOTS, { recursive: true }); }
const browser = await puppeteer.launch({ executablePath: CHROME, headless: 'new', args: ['--no-sandbox', '--disable-gpu', '--hide-scrollbars'] });
const VIEWS = [{ name: 'mobile', width: 412, height: 900 }, { name: 'desktop', width: 1280, height: 900 }];
const THEMES = ['day', 'dusk'];
let shots = 0;

for (const f of pages) {
  const url = pathToFileURL(path.join(DIST, f)).href;
  const slug = f.replace(/\.html$/, '');
  for (const view of VIEWS) for (const theme of THEMES) {
    const tag = `${f} [${view.name} ${theme}]`;
    const page = await browser.newPage();
    await page.setViewport({ width: view.width, height: view.height, deviceScaleFactor: 1 });
    await page.evaluateOnNewDocument(t => { try { localStorage.setItem('fs-theme', t); } catch { /* storage blocked: the page falls back to its default theme */ } }, theme);
    const net = [], errs = [];
    await page.setRequestInterception(true);
    page.on('request', r => { const u = r.url(); if (u === url || u.startsWith('data:') || u.startsWith('about:')) r.continue(); else { net.push(u); r.abort(); } });
    page.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
    page.on('pageerror', e => errs.push(String(e)));
    await page.goto(url, { waitUntil: 'load' });
    const got = await page.evaluate(() => document.documentElement.dataset.theme);
    if (got !== theme) fail(tag, `theme is "${got}", wanted "${theme}"`);

    const overflow = () => page.evaluate(() => {
      const de = document.documentElement, out = [];
      if (de.scrollWidth > de.clientWidth) {
        for (const el of document.querySelectorAll('body *')) {
          if (el.closest('.table-scroll, .cmd, svg')) continue;
          const r = el.getBoundingClientRect();
          if (r.width && r.right > de.clientWidth + 1) { out.push(`${el.tagName.toLowerCase()}.${String(el.className.baseVal ?? el.className).split(' ')[0]} right=${Math.round(r.right)}`); if (out.length > 4) break; }
        }
      }
      return { sw: de.scrollWidth, cw: de.clientWidth, out };
    });
    let o = await overflow();
    if (o.sw > o.cw) fail(tag, `horizontal overflow ${o.sw} > ${o.cw}: ${o.out.join('; ')}`);

    if (f !== 'index.html') {
      // every chip resolved, and the provenance popover opens from the keyboard
      const chips = await page.evaluate(() => {
        const all = [...document.querySelectorAll('main .mv[data-id]')];
        const bad = all.filter(c => !window.WP.entries[c.dataset.id]).length;
        const badStatus = all.filter(c => c.dataset.status === 'measured' && window.WP.entries[c.dataset.id] && window.WP.entries[c.dataset.id].status !== 'measured').length;
        return { n: all.length, bad, badStatus };
      });
      if (!chips.n) fail(tag, 'no measured-value chips on the page');
      if (chips.bad) fail(tag, `${chips.bad} chips with no data entry`);
      if (chips.badStatus) fail(tag, `${chips.badStatus} chips styled measured whose data status is not measured`);
      await page.focus('main .mv[data-id]');
      if (!(await page.evaluate(() => { const p = document.getElementById('prov'); return p && !p.hidden && /Source|Formula/.test(p.textContent); }))) fail(tag, 'provenance popover did not open on focus');
      await page.keyboard.press('Escape');
      // keyboard pass: every radio group in the figures responds to arrow keys, and buttons to Enter
      const groups = await page.evaluate(() => [...new Set([...document.querySelectorAll('#evidence input[type=radio]')].map(r => r.name))]);
      for (const g of groups) {
        await page.focus(`#evidence input[name="${g}"]:checked`);
        const before = await page.evaluate(() => document.getElementById('evidence').innerHTML.length + ':' + document.activeElement.value);
        await page.keyboard.press('ArrowDown');
        const after = await page.evaluate(() => document.getElementById('evidence').innerHTML.length + ':' + document.activeElement.value);
        if (before === after) fail(tag, `radio group "${g}" did not respond to the arrow key`);
      }
      for (const sel of await page.evaluate(() => [...document.querySelectorAll('#evidence button[id], #evidence input[type=range][id]')].map(b => '#' + b.id))) {
        await page.focus(sel); await page.keyboard.press(sel && (await page.evaluate(s => document.querySelector(s).type, sel)) === 'range' ? 'ArrowRight' : 'Enter');
      }
      await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
      o = await overflow();
      if (o.sw > o.cw) fail(tag, `horizontal overflow after interaction ${o.sw} > ${o.cw}: ${o.out.join('; ')}`);
      // the theme toggle flips data-theme and flips back
      await page.click('#theme-btn');
      const flipped = await page.evaluate(() => document.documentElement.dataset.theme);
      if (flipped === theme) fail(tag, 'theme toggle did nothing');
      await page.click('#theme-btn');
    }
    if (net.length) fail(tag, `network requests: ${net.slice(0, 3).join(', ')}`);
    if (errs.length) fail(tag, `console errors: ${errs.slice(0, 3).join(' | ')}`);

    if (!noShots) {
      await page.reload({ waitUntil: 'load' });
      const h = await page.evaluate(() => document.documentElement.scrollHeight);
      // top of page, each evidence band, then even steps through the article
      const anchors = await page.evaluate(() => [...document.querySelectorAll('#evidence .band, #evidence .band > div + div')].map(e => Math.max(0, Math.round(e.getBoundingClientRect().top + window.scrollY - 60))));
      const stops = f === 'index.html' ? [0] : [0, ...anchors, ...[0.4, 0.55, 0.7, 0.85, 1].map(x => Math.round(x * Math.max(0, h - view.height)))];
      let k = 0;
      for (const y of [...new Set(stops)]) {
        await page.evaluate(yy => window.scrollTo(0, yy), y);
        await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
        await page.screenshot({ path: path.join(SHOTS, `${slug}.${view.name}.${theme}.${k++}.png`) }); shots++;
      }
    }

    // ---- print check, once per page ----
    if (view.name === 'desktop' && theme === 'dusk') {
      await page.emulateMediaType('print');
      const pr = await page.evaluate(() => {
        const vis = s => [...document.querySelectorAll(s)].some(e => e.getClientRects().length);
        return { bar: vis('.bar'), rail: vis('.rail'), controls: vis('.no-print, #evidence button'), tables: document.querySelectorAll('#evidence table').length, tablesShown: vis('#evidence table'),
          bg: getComputedStyle(document.body).backgroundColor, ink: getComputedStyle(document.body).color, hasEvidence: !!document.getElementById('evidence') };
      });
      if (pr.bar || pr.rail) fail(tag, 'print: top bar or contents rail still visible');
      if (pr.controls) fail(tag, 'print: figure controls still visible');
      if (pr.hasEvidence && !(pr.tables && pr.tablesShown)) fail(tag, 'print: the evidence band has no static table');
      if (pr.bg !== 'rgb(255, 255, 255)' || pr.ink !== 'rgb(28, 32, 36)') fail(tag, `print: light theme not forced (bg ${pr.bg}, ink ${pr.ink})`);
      const pdf = await page.pdf({ format: 'A4', printBackground: true });
      const n = (Buffer.from(pdf).toString('latin1').match(/\/Type\s*\/Page[^s]/g) || []).length;
      if (!n || pdf.length < 20000) fail(tag, `print: PDF looks empty (${n} pages, ${pdf.length} bytes)`);
      if (!noShots) { fs.writeFileSync(path.join(SHOTS, `${slug}.print.pdf`), pdf); await page.setViewport({ width: 794, height: 1123, deviceScaleFactor: 1 }); await page.evaluate(() => window.scrollTo(0, 0)); await page.screenshot({ path: path.join(SHOTS, `${slug}.print.0.png`) }); shots++; }
      console.log(`  print ${f}: ${n} pages, ${Math.round(pdf.length / 1024)} KB`);
      await page.emulateMediaType('screen');
    }
    await page.close();
  }
  console.log(`checked ${f}`);
}
await browser.close();
if (fails.length) { console.error('\nQA FAILED\n- ' + fails.join('\n- ')); process.exit(1); }
console.log(`ok: ${pages.length} page(s), ${VIEWS.length} widths x ${THEMES.length} themes, leak scan clean${noShots ? '' : `, ${shots} screenshots in qa/shots/`}`);
