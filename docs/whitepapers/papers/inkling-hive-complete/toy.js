/* Interactive figures.
   Figure 1: the measured codec table drives an illustrative quantizer sketch.
   Figure 2: restore times on a log axis, read from the embedded data.
   Everything drawn from Math here is illustrative; every measured number is a WP chip. */
(function () {
  'use strict';
  var WP = window.WP, $ = function (s) { return document.querySelector(s); };
  var NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, text) { var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; }

  /* ================= Figure 1: illustrative quantizer sketch ================= */
  var N = 128, OUT = [{ i: 21, w: 1 }, { i: 67, w: -0.7 }, { i: 104, w: 0.55 }];
  var seed = 7, strength = 12, codec = 'wht_kv4';
  function rng(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function build() {
    var r = rng(seed), g = [], sign = [], mu = [], i;
    for (i = 0; i < N; i++) { var u = Math.max(r(), 1e-9), v = r(); g.push(Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)); }
    for (i = 0; i < N; i++) sign.push(r() < 0.5 ? -1 : 1);            /* Rademacher signs */
    for (i = 0; i < N; i++) mu.push(0.55 + 0.45 * Math.cos(i * 0.21)); /* a stand-in channel mean */
    return { g: g, sign: sign, mu: mu };
  }
  function fwht(a) { a = a.slice(); for (var h = 1; h < N; h *= 2) for (var i = 0; i < N; i += h * 2) for (var j = i; j < i + h; j++) { var x = a[j], y = a[j + h]; a[j] = x + y; a[j + h] = x - y; } var s = Math.sqrt(N); return a.map(function (v) { return v / s; }); }
  function quant(a, from, to) { /* uniform signed 4-bit with one scale for a[from..to) */
    var m = 0, i; for (i = from; i < to; i++) m = Math.max(m, Math.abs(a[i]));
    var out = []; for (i = from; i < to; i++) out.push(m === 0 ? 0 : Math.max(-8, Math.min(7, Math.round(a[i] / m * 7))) * m / 7);
    return { out: out, scale: m };
  }
  function rms(a) { return Math.sqrt(a.reduce(function (s, v) { return s + v * v; }, 0) / a.length); }
  function run(kind, base) {
    var x = base.g.map(function (v, i) { return v + base.mu[i]; });
    OUT.forEach(function (o) { x[o.i] += o.w * strength; });
    var seen, ranges = [], rec, i;
    if (kind === 'fp16') { seen = x; rec = x.slice(); }
    else if (kind === 'q4_0') {
      seen = x; rec = [];
      for (i = 0; i < N; i += 32) { var q = quant(x, i, i + 32); rec = rec.concat(q.out); ranges.push({ from: i, to: i + 32, scale: q.scale }); }
    } else {
      var dc = kind === 'wht_kv4_dc' || kind === 'wht_combined';
      var res = dc ? x.map(function (v, k) { return v - base.mu[k]; }) : x;
      seen = fwht(res.map(function (v, k) { return v * base.sign[k]; }));
      var qq = quant(seen, 0, N); ranges.push({ from: 0, to: N, scale: qq.scale });
      rec = fwht(qq.out).map(function (v, k) { return v * base.sign[k] + (dc ? base.mu[k] : 0); });
    }
    var err = rec.map(function (v, k) { return v - x[k]; });
    var peak = seen.reduce(function (m, v) { return Math.max(m, Math.abs(v)); }, 0);
    return { x: x, seen: seen, ranges: ranges, err: err, rmsErr: rms(err), crest: peak / rms(seen), rotated: kind !== 'fp16' && kind !== 'q4_0' };
  }
  var NAMES = { fp16: 'FP16', q4_0: 'Q4_0', wht_kv4: 'WHT-KV4', wht_kv4_dc: 'WHT-KV4 + DC_mean', wht_tiered_swa: 'WHT-KV4 + Tiered-SWA', wht_combined: 'Combined' };
  var WHAT = {
    fp16: 'FP16 keeps every dimension as it is: nothing to quantize.',
    q4_0: 'Q4_0 gives each block of 32 dimensions one scale and 16 levels.',
    wht_kv4: 'WHT-KV4 flips signs, applies a 128-point Walsh-Hadamard rotation, then uses one scale and 16 levels.',
    wht_kv4_dc: 'DC_mean first removes a per-channel mean that is stored once, then rotates and quantizes the rest.',
    wht_tiered_swa: 'Tiered-SWA changes the local-window cache, not this long-range vector, so the sketch matches WHT-KV4.',
    wht_combined: 'Both additions together; for this long-range vector the sketch matches DC_mean.'
  };
  var W = 520, L = 8, R = 8, PW = W - L - R, BW = PW / N;
  function bars(svg, vals, lim, top, h, cls, isOut) {
    var mid = top + h / 2;
    vals.forEach(function (v, i) {
      var bh = Math.min(h / 2, Math.abs(v) / lim * (h / 2)); if (bh < 0.4) bh = 0.4;
      svg.appendChild(el('rect', { x: (L + i * BW + 0.5).toFixed(2), y: (v >= 0 ? mid - bh : mid).toFixed(2), width: (BW - 1).toFixed(2), height: bh.toFixed(2), 'class': isOut && isOut(i) ? 'o' : cls }));
    });
    svg.appendChild(el('line', { x1: L, x2: W - R, y1: mid, y2: mid, 'class': 'zero' }));
  }
  function clear(svg) { Array.from(svg.querySelectorAll(':scope > :not(title)')).forEach(function (n) { n.remove(); }); }
  var base = build(), last = null;
  function draw() {
    var a = $('#ill-a'), b = $('#ill-b'); if (!a) return;
    var res = run(codec, base), q4 = run('q4_0', base), wht = run('wht_kv4', base);
    last = res;
    clear(a); clear(b);
    /* panel a: what the quantizer sees, with the range its 16 levels must span */
    var top = 26, h = 122, mid = top + h / 2;
    var lim = Math.max.apply(null, res.seen.map(Math.abs).concat(res.ranges.map(function (r) { return r.scale; }))) * 1.08 || 1;
    a.appendChild(el('text', { x: L, y: 15, 'class': 't' }, res.rotated ? 'After the rotation: what the quantizer sees' : 'The vector as stored: what the quantizer sees'));
    res.ranges.forEach(function (r) {
      var rh = r.scale / lim * (h / 2);
      a.appendChild(el('rect', { x: L + r.from * BW, y: mid - rh, width: (r.to - r.from) * BW, height: rh * 2, 'class': 'rng' }));
    });
    for (var k = 1; k < res.ranges.length; k++) a.appendChild(el('line', { x1: L + res.ranges[k].from * BW, x2: L + res.ranges[k].from * BW, y1: top, y2: top + h, 'class': 'blk' }));
    var outSet = {}; OUT.forEach(function (o) { outSet[o.i] = 1; });
    bars(a, res.seen, lim, top, h, 'v', res.rotated || strength === 0 ? null : function (i) { return outSet[i]; });
    if (codec === 'q4_0' && strength > 0) {
      var ox = L + (OUT[0].i + 0.5) * BW, oy = mid - Math.abs(res.seen[OUT[0].i]) / lim * (h / 2);
      a.appendChild(el('path', { d: 'M' + (ox + 3) + ' ' + (oy + 4) + ' L' + (ox + 26) + ' ' + (oy + 4), 'class': 'lead' }));
      a.appendChild(el('text', { x: ox + 30, y: oy + 8, 'class': 'a' }, 'one outlier sets the step for its block'));
    } else if (res.rotated) {
      a.appendChild(el('text', { x: W - R, y: top + h + 17, 'text-anchor': 'end', 'class': 'a' }, 'outliers spread over all 128'));
    } else if (codec === 'fp16' && strength > 0) {
      a.appendChild(el('text', { x: W - R, y: top + h + 17, 'text-anchor': 'end', 'class': 'a' }, 'outlier dims in the second hue'));
    }
    if (res.ranges.length) a.appendChild(el('text', { x: L, y: top + h + 17 }, res.ranges.length > 1 ? 'Shaded: range of each block' : 'Shaded: range the 16 levels cover'));
    /* panel b: reconstruction error in the original dimensions, same scale for every codec */
    var eh = 74, etop = 26, elim = Math.max.apply(null, q4.err.concat(wht.err).map(Math.abs)) * 1.05 || 1;
    b.appendChild(el('text', { x: L, y: 15, 'class': 't' }, 'Reconstruction error per dimension, one scale for all codecs'));
    bars(b, res.err, elim, etop, eh, 'e');
    if (codec === 'fp16') b.appendChild(el('text', { x: W / 2, y: etop + eh / 2 - 10, 'text-anchor': 'middle', 'class': 'a' }, 'no quantization error at this scale'));
    b.appendChild(el('text', { x: L, y: etop + eh + 16 }, 'dimension 0'));
    b.appendChild(el('text', { x: W - R, y: etop + eh + 16, 'text-anchor': 'end' }, '127'));
    $('#ill-crest').textContent = res.crest.toFixed(1) + '×';
    var r = $('#ill-rms'); r.textContent = codec === 'fp16' ? '0.000' : res.rmsErr.toFixed(3);
    r.className = codec !== 'q4_0' && res.rmsErr < q4.rmsErr ? 'better' : '';
    $('#ill-rms-q4').textContent = q4.rmsErr.toFixed(3);
    $('#ill-what').textContent = WHAT[codec];
    a.querySelector('title').textContent = NAMES[codec] + ', illustrative: input to the quantizer. Peak is ' + res.crest.toFixed(1) + ' times the RMS.';
    b.querySelector('title').textContent = NAMES[codec] + ', illustrative: RMS reconstruction error ' + res.rmsErr.toFixed(3) + ' against ' + q4.rmsErr.toFixed(3) + ' for Q4_0 on the same vector.';
  }
  function pick(v) {
    codec = v;
    document.querySelectorAll('#codec-table tbody tr').forEach(function (tr) { tr.classList.toggle('sel', tr.dataset.codec === v); });
    draw();
  }
  var table = $('#codec-table');
  if (table) {
    table.addEventListener('change', function (ev) { if (ev.target.name === 'codec') pick(ev.target.value); });
    $('#ill-out').addEventListener('input', function (ev) { strength = Number(ev.target.value); $('#ill-out-v').textContent = strength + '×'; draw(); });
    $('#ill-new').addEventListener('click', function () { seed = seed * 31 + 11 & 0xffff; base = build(); draw(); });
    ['#ill-a', '#ill-b'].forEach(function (id) {
      var svg = $(id);
      svg.addEventListener('mousemove', function (ev) {
        if (!last) return; var bx = svg.getBoundingClientRect(), i = Math.floor(((ev.clientX - bx.left) / bx.width * W - L) / BW);
        if (i < 0 || i >= N) { WP.tip(null); return; }
        WP.tip(ev, id === '#ill-a' ? (last.rotated ? 'coefficient ' : 'dim ') + i + ': ' + last.seen[i].toFixed(2) : 'dim ' + i + ': error ' + (last.err[i] >= 0 ? '+' : '') + last.err[i].toFixed(3));
      });
      svg.addEventListener('mouseleave', function () { WP.tip(null); });
    });
    pick('wht_kv4');
  }

  /* ================= Figure 2: restore times on a log axis ================= */
  var SIZES = {
    '32k': { tokens: 'm9.ram_32k_tokens', mb: 'm9.ram_32k_mib', dram: 'm9.ram_32k_load_ms', nvme: null, cold: 'm1.cold_prefill_32k_s' },
    '100k': { tokens: 'm9.ram_100k_tokens', mb: 'm9.ram_100k_mib', dram: 'm9.ram_100k_load_ms', nvme: 'm9.nvme_100k_load_ms', cold: 'm1.cold_prefill_100k_s' },
    '240k': { tokens: 'm9.ram_240k_tokens', mb: 'm9.ram_240k_mib', dram: 'm9.ram_240k_load_ms', nvme: null, cold: 'm1.cold_prefill_240k_s' }
  };
  var LO = 1, DECADES = 5; /* axis: 10 ms .. 1,000,000 ms */
  function pos(ms) { return Math.max(0, Math.min(1, (Math.log10(ms) - LO) / DECADES)); }
  var lanes = $('#lanes'), timer = null;
  function lane(name) { return lanes.querySelector('[data-lane="' + name + '"]'); }
  function place(name, id, toMs) {
    var ln = lane(name), dot = ln.querySelector('.dot'), lbl = ln.querySelector('.lane-lbl');
    lbl.textContent = ''; lbl.className = 'lane-lbl'; lbl.style.left = lbl.style.right = '';
    if (!id) { dot.hidden = true; lbl.classList.add('none'); lbl.textContent = 'not measured at this size'; ln.dataset.p = ''; return; }
    var p = pos(WP.value(id) * toMs); dot.hidden = false; dot.style.left = (p * 100) + '%'; ln.dataset.p = p;
    lbl.appendChild(WP.chip(id, { plain: true }));
    if (p > 0.55) lbl.style.right = 'calc(' + ((1 - p) * 100) + '% + 12px)'; else lbl.style.left = 'calc(' + (p * 100) + '% + 12px)';
  }
  function showSize(v) {
    stop();
    var s = SIZES[v];
    place('dram', s.dram, 1); place('nvme', s.nvme, 1); place('cold', s.cold, 1000);
    var line = $('#h-size'); line.textContent = '';
    line.appendChild(WP.chip(s.tokens, { plain: true })); line.appendChild(document.createTextNode(' tokens, a ')); line.appendChild(WP.chip(s.mb, { plain: true })); line.appendChild(document.createTextNode(' cartridge.'));
  }
  function stop() { if (timer) cancelAnimationFrame(timer); timer = null; var sw = $('#h-sweep'); if (sw) sw.hidden = true; lanes.querySelectorAll('.lane').forEach(function (l) { l.classList.remove('wait'); }); }
  function play() {
    stop(); if (WP.reducedMotion()) return;
    var ls = Array.from(lanes.querySelectorAll('.lane')).filter(function (l) { return l.dataset.p !== ''; });
    ls.forEach(function (l) { l.classList.add('wait'); });
    var sw = $('#h-sweep'), t0 = null, DUR = 4000; sw.hidden = false;
    (function step(t) {
      if (t0 === null) t0 = t; var f = Math.min(1, (t - t0) / DUR);
      sw.style.left = (f * 100) + '%';
      ls.forEach(function (l) { if (Number(l.dataset.p) <= f) l.classList.remove('wait'); });
      if (f < 1) timer = requestAnimationFrame(step); else stop();
    })(performance.now());
  }
  if (lanes) {
    document.addEventListener('change', function (ev) { if (ev.target.name === 'hsize') showSize(ev.target.value); });
    $('#h-play').addEventListener('click', play);
    showSize('100k');
  }
})();

/* Figure 3: decode speed across the context envelope. The table cells are WP chips; the bars are
   drawn from the same entries and labelled with each entry's own display text, so no number is re-rounded. */
(function () {
  var root = document.getElementById('env-toy');
  if (!root || typeof WP === 'undefined') return;
  var tbody = document.getElementById('env-tbody');
  var cap = document.getElementById('env-tbl-cap');
  var note = document.getElementById('env-note');
  var svg = document.getElementById('env-svg');
  var VIEWS = {
    gpu: {
      caption: 'All-GPU (cold=0) decode, tok/s',
      note: 'The 4k and 1x128k rows are one stream (B=1). The 448k rows are four concurrent 112k streams, summed over the four. The first 4k row is the unmodified GGUF; every other row is the re-quantized GGUF. The stock 4k bar is the unmodified GGUF on stock llama.cpp.',
      rows: [
        { label: '4k, B=1', f: 'eng.fast_a2.b1_tps', s: 'eng.stock.b1_tps', vram: null },
        { label: '4k, B=1, requant', f: 'rq.g0.fast_b1_tps', s: 'eng.stock.b1_tps', vram: null },
        { label: '1x128k, 50% full', f: 'd0.fill50_fast_tps', s: 'd0.fill50_stock_tps', vram: 'd0.fill50_fast_vram' },
        { label: '1x128k, 96.7% full', f: 'd0.fill95_fast_tps', s: 'd0.fill95_stock_tps', vram: 'd0.fill95_fast_vram' },
        { label: '448k, 50% full', f: 'd1.fill50_fast_b4_agg', s: 'd1.fill50_stock_b4_agg', vram: 'd1.fill50_fast_vram' },
        { label: '448k, 90% full', f: 'd1.fill90_fast_b4_agg', s: 'd1.fill90_stock_b4_agg', vram: 'd1.fill90_fast_vram' }
      ]
    },
    hybrid: {
      caption: 'Offloaded, four streams, tok/s per stream',
      note: 'Four concurrent streams, B=4, tok/s per stream. cold=N is the number of MoE layers whose experts run on the CPU. Peak VRAM is from the 90%-full run of each size. The 624k cold=4 row uses the re-quantized GGUF; its stock bar is the unmodified GGUF at cold=6.',
      rows: [
        { label: '262k, cold=4, 50%', f: 'env.262k.fast_50_b4', s: 'env.262k.stock_50_b4', vram: 'env.262k.fast_90_vram' },
        { label: '262k, cold=4, 90%', f: 'env.262k.fast_90_b4', s: 'env.262k.stock_90_b4', vram: 'env.262k.fast_90_vram' },
        { label: '524k, cold=4, 50%', f: 'env.524k.fast_50_b4', s: 'env.524k.stock_50_b4', vram: 'env.524k.fast_90_vram' },
        { label: '524k, cold=4, 90%', f: 'env.524k.fast_90_b4', s: 'env.524k.stock_90_b4', vram: 'env.524k.fast_90_vram' },
        { label: '624k, cold=4, 50%', f: 'env.624k_c4.fast_50_b4', s: 'env.624k_c6.stock_50_b4', vram: 'env.624k_c4.fast_90_vram' },
        { label: '786k, cold=10, 50%', f: 'env.786k.fast_50_b4', s: 'env.786k.stock_50_b4', vram: 'env.786k.fast_90_vram' }
      ]
    }
  };
  function num(id) { return String(WP.display(id)).replace(/\s*t\/s$/, ''); }
  function render(key) {
    var cfg = VIEWS[key];
    cap.textContent = cfg.caption;
    note.textContent = cfg.note;
    tbody.innerHTML = '';
    var rows = cfg.rows.map(function (r) { return { label: r.label, f: r.f, s: r.s, vram: r.vram, fv: Number(WP.value(r.f)), sv: Number(WP.value(r.s)) }; });
    rows.forEach(function (r) {
      var tr = document.createElement('tr');
      tr.innerHTML = '<th scope="row">' + r.label + '</th><td class="num win"><span data-v="' + r.f + '"></span></td><td class="num"><span data-v="' + r.s + '"></span></td><td class="num">' + (r.vram ? '<span data-v="' + r.vram + '"></span>' : 'not recorded') + '</td>';
      tbody.appendChild(tr);
    });
    WP.fill(tbody);
    var accent = WP.css('--accent') || '#4f5f8c';
    var mark = WP.css('--mark') || '#d8cba3';
    var maxV = Math.max.apply(null, rows.map(function (r) { return Math.max(r.fv, r.sv); })) * 1.18;
    var x0 = 172, w = 280, rowH = 44, top = 30;
    var h = top + rows.length * rowH + 10;
    svg.setAttribute('viewBox', '0 0 520 ' + h);
    var out = '<rect x="' + x0 + '" y="6" width="14" height="12" rx="2" fill="' + accent + '"/><text x="' + (x0 + 20) + '" y="17" class="env-lbl">Patched</text>' +
      '<rect x="' + (x0 + 110) + '" y="6" width="14" height="12" rx="2" fill="' + mark + '" stroke="currentColor" stroke-opacity="0.35" stroke-dasharray="3 2"/><text x="' + (x0 + 130) + '" y="17" class="env-lbl">Stock</text>' +
      '<line x1="' + x0 + '" y1="' + (top - 4) + '" x2="' + x0 + '" y2="' + (h - 6) + '" class="env-axis"/>';
    rows.forEach(function (r, i) {
      var y = top + i * rowH;
      var fw = Math.max(2, (r.fv / maxV) * w), sw = Math.max(2, (r.sv / maxV) * w);
      out += '<text x="' + (x0 - 8) + '" y="' + (y + 20) + '" text-anchor="end" class="env-lbl">' + r.label + '</text>';
      out += '<rect x="' + x0 + '" y="' + (y + 3) + '" width="' + fw.toFixed(1) + '" height="14" rx="2" fill="' + accent + '"/>';
      out += '<text x="' + (x0 + fw + 6).toFixed(1) + '" y="' + (y + 15) + '" class="env-val">' + num(r.f) + '</text>';
      out += '<rect x="' + x0 + '" y="' + (y + 21) + '" width="' + sw.toFixed(1) + '" height="14" rx="2" fill="' + mark + '" stroke="currentColor" stroke-opacity="0.35" stroke-dasharray="3 2"/>';
      out += '<text x="' + (x0 + sw + 6).toFixed(1) + '" y="' + (y + 33) + '" class="env-val">' + num(r.s) + '</text>';
    });
    svg.innerHTML = out;
  }
  var cur = 'gpu';
  root.querySelectorAll('input[name="env-view"]').forEach(function (el) {
    el.addEventListener('change', function () { cur = el.value; render(cur); });
  });
  WP.onTheme(function () { render(cur); });
  render(cur);
})();
