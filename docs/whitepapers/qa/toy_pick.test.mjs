// Drives the codec picker of the WHT-KV4 warm-pool paper's toy.js against a stub DOM.
// Run: node docs/whitepapers/qa/toy_pick.test.mjs   (exits 0 when it holds, non-zero on failure)
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const src = fs.readFileSync(path.join(here, '..', 'papers', 'wht-kv4-3m-warm-pool-cuda', 'toy.js'), 'utf8');

function makeEl(tag) {
  const listeners = {};
  const el = {
    tag, textContent: '', className: '', children: [], attrs: {}, style: {}, dataset: {},
    classList: { toggled: {}, toggle(c, on) { this.toggled[c] = on; }, add() {}, remove() {} },
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { this.attrs[k] = v; },
    querySelector() { return makeEl('title'); },
    querySelectorAll() { return []; },
    addEventListener(name, fn) { listeners[name] = fn; },
    getBoundingClientRect() { return { left: 0, width: 520 }; },
    remove() {},
    fire(name, ev) { listeners[name](ev); },
  };
  return el;
}

const ids = ['#ill-a', '#ill-b', '#ill-rms', '#ill-crest', '#ill-rms-q4', '#ill-what', '#codec-table', '#ill-out', '#ill-out-v', '#ill-new'];
const els = Object.fromEntries(ids.map((id) => [id, makeEl(id)]));
const rows = ['fp16', 'q4_0', 'wht_kv4'].map((c) => { const r = makeEl('tr'); r.dataset.codec = c; return r; });
const document = {
  querySelector: (s) => els[s] || null,
  querySelectorAll: (s) => (s === '#codec-table tbody tr' ? rows : []),
  createElementNS: (ns, tag) => makeEl(tag),
  addEventListener() {},
};
const window = { WP: { tip() {} } };
vm.runInNewContext(src, { window, document, Math, Array, Number, Object });

// the figure starts on WHT-KV4 and each codec change redraws the caption and the selected row
assert.match(els['#ill-what'].textContent, /^WHT-KV4 flips signs/);
assert.equal(rows.find((r) => r.dataset.codec === 'wht_kv4').classList.toggled.sel, true);

els['#codec-table'].fire('change', { target: { name: 'codec', value: 'q4_0' } });
assert.match(els['#ill-what'].textContent, /^Q4_0 gives each block/);
assert.equal(rows.find((r) => r.dataset.codec === 'q4_0').classList.toggled.sel, true);
assert.equal(rows.find((r) => r.dataset.codec === 'wht_kv4').classList.toggled.sel, false);

els['#codec-table'].fire('change', { target: { name: 'codec', value: 'fp16' } });
assert.match(els['#ill-what'].textContent, /^FP16 keeps every dimension/);
assert.equal(els['#ill-rms'].textContent, '0.000');

// an unrelated control name is ignored
els['#codec-table'].fire('change', { target: { name: 'other', value: 'q4_0' } });
assert.match(els['#ill-what'].textContent, /^FP16 keeps every dimension/);
