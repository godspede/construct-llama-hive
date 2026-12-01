/* Inkling Hive whitepaper shell: theme switch, provenance popovers, read-aloud,
   copy buttons, table-of-contents tracking, and the small WP API that toys use.
   No network access, no dependencies. */
(function () {
  'use strict';
  var root = document.documentElement;
  var $ = function (s, el) { return (el || document).querySelector(s); };
  var $$ = function (s, el) { return Array.from((el || document).querySelectorAll(s)); };

  /* ---------- data ---------- */
  var raw = JSON.parse($('#paper-data').textContent);
  var byId = {};
  (raw.entries || []).forEach(function (e) { byId[e.id] = e; });
  var themeSubs = [];

  var WP = window.WP = {
    data: raw,
    entries: byId,
    /* entry(id) -> the full data.json entry; throws on an unknown id so a typo is loud. */
    entry: function (id) { var e = byId[id]; if (!e) throw new Error('WP: unknown data id ' + id); return e; },
    value: function (id) { return WP.entry(id).value; },
    display: function (id) { return WP.entry(id).display; },
    /* chip(id) -> a <data class="mv"> element with provenance wired up. Use this for
       every measured number a toy prints. */
    chip: function (id, opts) {
      var e = WP.entry(id), el = document.createElement('data');
      el.className = 'mv' + (opts && opts.plain ? ' plain' : '');
      el.value = String(e.value); el.dataset.id = id; el.dataset.status = e.status || 'measured';
      el.tabIndex = 0; el.textContent = (opts && opts.text) || e.display;
      return el;
    },
    /* fill(rootEl): replace every <span data-v="id"></span> inside rootEl with a chip. */
    fill: function (el) { $$('[data-v]', el || document).forEach(function (s) { s.replaceWith(WP.chip(s.dataset.v, { plain: s.hasAttribute('data-plain') })); }); },
    reducedMotion: function () { return window.matchMedia('(prefers-reduced-motion: reduce)').matches; },
    theme: function () { return root.dataset.theme === 'dusk' ? 'dusk' : 'day'; },
    onTheme: function (fn) { themeSubs.push(fn); },
    /* css('--accent') -> the resolved custom property, for canvas/SVG drawing. */
    css: function (name) { return getComputedStyle(root).getPropertyValue(name).trim(); },
    /* tip(evt|el, text) / tip(null): the shared tooltip for illustrative marks. */
    tip: function (at, text) {
      var t = $('#viz-tip');
      if (!at) { if (t) t.hidden = true; return; }
      if (!t) { t = document.createElement('div'); t.id = 'viz-tip'; t.className = 'viz-tip'; t.setAttribute('role', 'status'); document.body.appendChild(t); }
      t.textContent = text; t.hidden = false;
      var x, y;
      if (at.getBoundingClientRect) { var r = at.getBoundingClientRect(); x = r.left + r.width / 2; y = r.top; } else { x = at.clientX; y = at.clientY; }
      var w = t.offsetWidth, vw = root.clientWidth;
      t.style.left = Math.max(8, Math.min(vw - w - 8, x - w / 2)) + window.scrollX + 'px';
      t.style.top = (y - t.offsetHeight - 10) + window.scrollY + 'px';
    }
  };

  /* ---------- theme (day is primary; dusk is the alternate) ---------- */
  var themeBtn = $('#theme-btn');
  function setTheme(t, persist) {
    root.dataset.theme = t;
    /* an icon toggle: the CSS shows a moon by day and a sun at dusk; the label says where it goes */
    if (themeBtn) { var say = t === 'dusk' ? 'Switch to day theme' : 'Switch to dusk theme'; themeBtn.setAttribute('aria-label', say); themeBtn.title = say; }
    /* fs-theme is the key every page of the host site shares */
    if (persist) { try { localStorage.setItem('fs-theme', t); } catch (e) { /* storage is blocked (private mode): the choice lasts for this page only */ } }
    themeSubs.forEach(function (fn) { try { fn(t); } catch (e) { console.error('theme subscriber failed', e); } });
  }
  setTheme(root.dataset.theme === 'dusk' ? 'dusk' : 'day', false);
  if (themeBtn) themeBtn.addEventListener('click', function () { setTheme(WP.theme() === 'dusk' ? 'day' : 'dusk', true); });

  /* ---------- back-link to the site index ----------
     A reader who came here from the index goes Back: the browser restores the index from its back/forward cache,
     at the reader's place in the list, as an app would. Anyone else follows the plain link, which the browser
     has fetched ahead of time where it supports speculation rules. */
  var home = $('#home-link');
  if (home) {
    var homeUrl = new URL(home.getAttribute('href'), location.href);
    var isHome = function (u) { return u.origin === homeUrl.origin && u.pathname.replace(/index\.html$/, '') === homeUrl.pathname.replace(/index\.html$/, ''); };
    var movedHere = false;   // a fragment link on this page adds history entries the referrer cannot see
    window.addEventListener('hashchange', function () { movedHere = true; });
    // how many steps back the index is, or 0 when this page was not opened from it
    var stepsHome = function () {
      var nav = window.navigation;
      if (nav && nav.entries && nav.currentEntry) {
        var es = nav.entries(), i = nav.currentEntry.index;
        for (var j = i - 1; j >= 0; j--) {
          var u = new URL(es[j].url);
          if (isHome(u)) return i - j;
          if (u.pathname !== location.pathname) return 0;
        }
        return 0;
      }
      var ref = null; try { ref = new URL(document.referrer); } catch (e) { /* no referrer, or an opaque one: treat as not from the index */ }
      return ref && isHome(ref) && !movedHere && history.length > 1 ? 1 : 0;
    };
    home.addEventListener('click', function (ev) {
      if (ev.button || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
      var n = stepsHome();
      if (n) { ev.preventDefault(); history.go(-n); }
    });
    if (/^https?:$/.test(location.protocol) && !stepsHome() && window.HTMLScriptElement && HTMLScriptElement.supports && HTMLScriptElement.supports('speculationrules')) {
      var rules = document.createElement('script');
      rules.type = 'speculationrules';
      // fetch the index now; prerender it once the pointer rests on the link (it opens on the list, so no splash, motion or sound starts)
      rules.textContent = JSON.stringify({ prefetch: [{ source: 'list', urls: [homeUrl.href], eagerness: 'immediate' }],
        prerender: [{ source: 'document', where: { selector_matches: '#home-link' }, eagerness: 'moderate' }] });
      document.head.appendChild(rules);
    }
  }

  /* ---------- contents rail: collapsed by default on narrow screens ---------- */
  var rail = $('.rail');
  if (rail) {
    var narrow = window.matchMedia('(max-width: 1099px)');
    var syncRail = function () { rail.open = !narrow.matches; };
    syncRail(); if (narrow.addEventListener) narrow.addEventListener('change', syncRail);
    rail.addEventListener('click', function (ev) { if (ev.target.closest('summary') && !narrow.matches) ev.preventDefault(); if (ev.target.closest('a') && narrow.matches) rail.open = false; });
  }

  /* ---------- provenance popover ---------- */
  var prov = document.createElement('div');
  prov.id = 'prov'; prov.setAttribute('role', 'tooltip'); prov.hidden = true;
  document.body.appendChild(prov);
  var provFor = null, pinned = false;
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function showProv(el, pin) {
    var e = byId[el.dataset.id]; if (!e) return;
    var st = e.status || 'measured', rows = '';
    if (e.source) rows += '<dt>Source</dt><dd><code>' + esc(e.source) + '</code></dd>';
    if (e.key) rows += '<dt>Key</dt><dd><code>' + esc(e.key) + '</code></dd>';
    if (e.formula) rows += '<dt>Formula</dt><dd>' + esc(e.formula) + '</dd>';
    if (e.inputs && e.inputs.length) rows += '<dt>Inputs</dt><dd><code>' + e.inputs.map(esc).join('</code>, <code>') + '</code></dd>';
    if (e.milestone) rows += '<dt>Run</dt><dd>' + esc(e.milestone) + '</dd>';
    if (e.conditions) rows += '<dt>Conditions</dt><dd>' + esc(e.conditions) + '</dd>';
    var exact = (typeof e.value === 'number' ? String(e.value) : esc(e.value)) + (e.unit ? ' ' + esc(e.unit) : '');
    prov.innerHTML = '<div class="pv-top"><span class="pv-label">' + esc(e.label || e.id) + '</span><span class="pv-tag" data-s="' + st + '">' + esc(st) + '</span></div>' +
      '<div class="pv-val">' + exact + '</div><dl>' + rows + '<dt>Id</dt><dd><code>' + esc(e.id) + '</code></dd></dl>';
    prov.hidden = false;
    var r = el.getBoundingClientRect(), pw = prov.offsetWidth, ph = prov.offsetHeight, vw = root.clientWidth;
    var left = Math.max(12, Math.min(vw - pw - 12, r.left + r.width / 2 - pw / 2));
    var top = r.bottom + 8; if (top + ph > window.innerHeight - 8 && r.top - ph - 8 > 60) top = r.top - ph - 8;
    prov.style.left = left + window.scrollX + 'px'; prov.style.top = top + window.scrollY + 'px';
    if (provFor && provFor !== el) provFor.removeAttribute('aria-expanded');
    provFor = el; pinned = !!pin; el.setAttribute('aria-expanded', 'true'); el.setAttribute('aria-describedby', 'prov');
  }
  function hideProv() { if (provFor) { provFor.removeAttribute('aria-expanded'); provFor.removeAttribute('aria-describedby'); } provFor = null; pinned = false; prov.hidden = true; }
  var mvOf = function (t) { return t && t.closest ? t.closest('.mv') : null; };
  document.addEventListener('mouseover', function (ev) { var m = mvOf(ev.target); if (m && !pinned) showProv(m, false); });
  document.addEventListener('mouseout', function (ev) { if (mvOf(ev.target) && !pinned) hideProv(); });
  document.addEventListener('focusin', function (ev) { var m = mvOf(ev.target); if (m) showProv(m, false); });
  document.addEventListener('focusout', function (ev) { if (mvOf(ev.target) && !pinned) hideProv(); });
  document.addEventListener('click', function (ev) {
    var m = mvOf(ev.target);
    if (m) { if (pinned && provFor === m) hideProv(); else showProv(m, true); return; }
    if (!prov.contains(ev.target)) hideProv();
  });
  document.addEventListener('keydown', function (ev) {
    if (ev.key === 'Escape') hideProv();
    var m = mvOf(ev.target);
    if (m && (ev.key === 'Enter' || ev.key === ' ')) { ev.preventDefault(); if (pinned && provFor === m) hideProv(); else showProv(m, true); }
  });
  window.addEventListener('resize', hideProv);

  /* ---------- copy buttons on command blocks ---------- */
  $$('pre.cmd').forEach(function (pre) {
    if (!navigator.clipboard) return;
    var b = document.createElement('button'); b.type = 'button'; b.className = 'pbtn copy'; b.textContent = 'Copy';
    b.addEventListener('click', function () {
      navigator.clipboard.writeText($('code', pre).textContent).then(function () { b.textContent = 'Copied'; setTimeout(function () { b.textContent = 'Copy'; }, 1400); }, function () { b.textContent = 'Copy failed'; setTimeout(function () { b.textContent = 'Copy'; }, 1400); });
    });
    pre.insertBefore(b, pre.firstChild);
  });

  /* ---------- table of contents: mark the section in view ---------- */
  var tocLinks = $$('.rail a');
  if (tocLinks.length) {
    var map = {}; tocLinks.forEach(function (a) { map[a.getAttribute('href').slice(1)] = a; });
    var marks = $$('.prose > h2[id], #evidence, #series, #code'), tick = false;
    var syncToc = function () {
      tick = false; var cur = null;
      marks.forEach(function (h) { if (h.getBoundingClientRect().top < 140) cur = h; });
      tocLinks.forEach(function (a) { a.removeAttribute('aria-current'); });
      if (cur && map[cur.id]) map[cur.id].setAttribute('aria-current', 'true');
    };
    window.addEventListener('scroll', function () { if (!tick) { tick = true; requestAnimationFrame(syncToc); } }, { passive: true });
    syncToc();
  }

  /* ---------- read aloud (Web Speech API; hidden when unsupported) ---------- */
  var readBtn = $('#read-btn'), synth = window.speechSynthesis;
  if (readBtn && synth && typeof window.SpeechSynthesisUtterance === 'function') {
    readBtn.hidden = false;
    var queue = [], speaking = false, lbl = $('.lbl', readBtn);
    var collect = function () {
      var out = [];
      $$('h1[data-read], [data-read] > p, .prose > h2, .prose > h3, .prose > p, .prose > ul > li, .prose > ol > li, .prose > .callout > p').forEach(function (el) {
        if (el.closest('[data-noread]')) return;
        var t = el.textContent.replace(/\s+/g, ' ').trim(); if (!t) return;
        /* short sentences: some engines stop on very long utterances */
        (t.match(/[^.!?]+[.!?]*\s*/g) || [t]).forEach(function (s) { s = s.trim(); if (s) out.push(s); });
      });
      return out;
    };
    var stop = function () { speaking = false; queue = []; synth.cancel(); readBtn.setAttribute('aria-pressed', 'false'); if (lbl) lbl.textContent = 'Read aloud'; };
    var next = function () {
      if (!speaking) return; var s = queue.shift(); if (s === undefined) { stop(); return; }
      var u = new SpeechSynthesisUtterance(s); u.lang = 'en-US'; u.rate = 1; u.onend = next; u.onerror = function () { stop(); }; synth.speak(u);
    };
    readBtn.addEventListener('click', function () {
      if (speaking) { stop(); return; }
      queue = collect(); speaking = true; readBtn.setAttribute('aria-pressed', 'true'); if (lbl) lbl.textContent = 'Stop'; synth.cancel(); next();
    });
    window.addEventListener('pagehide', function () { synth.cancel(); });
  }
})();
