# SPDX-License-Identifier: Apache-2.0
"""Context-surgery studio and ROC scripts for the offline Inkling Hive report."""

from __future__ import annotations

JS = r"""
(function () {
  "use strict";
  var dataEl = document.getElementById("report-data");
  var DATA = {};
  try {
    DATA = JSON.parse(dataEl ? dataEl.textContent || "{}" : "{}");
  } catch (err) {
    console.error("report-data is not valid JSON", err);
    var banner = document.createElement("div");
    banner.setAttribute("role", "alert");
    banner.textContent = "Report data could not be parsed; the figures below are unavailable.";
    document.body.insertBefore(banner, document.body.firstChild);
  }

  var toolNames = ["shell", "write_file", "board", "spawn_gate"];
  var turnNames = ["turns/0001.out", "turns/0002.out", "turns/0003.out", "turns/0004.out", "turns/0005.out", "turns/0006.out"];
  var allTools = { shell: true, write_file: true, board: true, spawn_gate: true };
  var state = {
    system: 1,
    tools: Object.assign({}, allTools),
    present: [true, true, true, true, true, true],
    leak: false,
    chapter: 0,
    playing: false,
    timer: null
  };

  var CHAPTERS = [
    {
      title: "1 · The Palimpsest Problem",
      body: "A 140k-token session is a palimpsest: turns are scraped, rewritten and layered. Autocompact rewrites the whole page; a prefix cache only reuses the untouched head. Inkling Hive splits the page into a stable NoPE prefix, a narrow seam and a sliding SWA tail.",
      state: { system: 1, tools: Object.assign({}, allTools), present: [true, true, true, true, true, true], leak: false }
    },
    {
      title: "2 · Swap system.md at position 0",
      body: "Swapping system.md v1 to v2 changes token one. Under RoPE every later key is phase-shifted, so the suffix must be re-prefilled. Under NoPE the downstream KV stays valid; only the seam is refreshed.",
      state: { system: 2, tools: Object.assign({}, allTools), present: [true, true, true, true, true, true], leak: false }
    },
    {
      title: "3 · Toggle the tool surface",
      body: "capabilities.json is the second movable page. Turn spawn_gate off and the tool block shrinks. The harness treats the block as an editable prefix, not as a tombstone for the rest of the context.",
      state: { system: 1, tools: { shell: true, write_file: true, board: true, spawn_gate: false }, present: [true, true, true, true, true, true], leak: false }
    },
    {
      title: "4 · Slide out a middle turn",
      body: "hive_slice_context removes turns/0002.out. The reader view simply stops showing the block; downstream NoPE cells remain addressable, and the seam plus the 1024-token SWA tail absorb the discontinuity.",
      state: { system: 1, tools: Object.assign({}, allTools), present: [true, false, true, true, true, true], leak: false }
    },
    {
      title: "5 · Refuse the leak",
      body: "Try to splice a block carrying [public, secret_audit] into worker-1, whose visible channels are [public]. encode_set(block) is not a subset of visible(view), so the firewall refuses before the KV write. Zero cells are touched.",
      state: { system: 1, tools: Object.assign({}, allTools), present: [true, true, true, true, true, true], leak: true }
    },
    {
      title: "6 · Repair R=64 seam + W=1024 SWA tail",
      body: "The repair budget is bounded: R=64 seam tokens and a W=1024 sliding-window tail. That is the whole edit cost. The untouched suffix stays green and the reader sees the edit at the next token, not after a cold re-prefill (an estimated 2 to 5 minutes at 140k tokens).",
      state: { system: 2, tools: Object.assign({}, allTools), present: [true, true, false, true, true, true], leak: false }
    },
    {
      title: "7 · Hand off to the swarm",
      body: "Board_KV carries shared posts in [0, 32768) and private bands in [32768, 524288). A reader copies the board once; private KV is never invalidated by another worker's post. The same invariant is exposed by the eleven hive_* MCP tools.",
      state: { system: 1, tools: Object.assign({}, allTools), present: [true, true, true, true, true, true], leak: false }
    }
  ];

  function byId(id) { return document.getElementById(id); }

  function dirty() {
    if (state.system !== 1 || state.leak) return true;
    for (var i = 0; i < toolNames.length; i += 1) {
      if (!state.tools[toolNames[i]]) return true;
    }
    for (var j = 0; j < state.present.length; j += 1) {
      if (!state.present[j]) return true;
    }
    return false;
  }

  function segment(name, detail, tag, cls) {
    return '<div class="seg ' + cls + '"><span><span class="name">' + name +
      '</span><br><span class="tag">' + detail + '</span></span><span class="tag">' + tag + "</span></div>";
  }

  function renderContext() {
    var host = byId("context-view");
    if (!host) return;
    var parts = [];
    parts.push(segment("system.md", state.system === 1 ? "v1 · stable prefix" : "v2 · edited prefix", state.system === 1 ? "cached" : "reread", state.system === 1 ? "cached" : "reread"));
    var active = toolNames.filter(function (name) { return state.tools[name]; });
    parts.push(segment("capabilities.json", active.length ? active.join(" · ") : "no tools enabled", "cached", "cached"));
    for (var i = 0; i < state.present.length; i += 1) {
      if (state.present[i]) {
        parts.push(segment(turnNames[i], "middle turn", "cached", "cached"));
      } else {
        parts.push(segment(turnNames[i], "forgotten by hive_slice_context", "stub", "stub"));
      }
    }
    if (state.leak) {
      parts.push(segment('worker-1 · ["public", "secret_audit"]', "HiveLeakException: encode_set is not a subset of visible", "refused · 0 KV cells", "leak"));
    }
    host.innerHTML = parts.join("");
    var badge = byId("leak-badge");
    if (badge) {
      badge.hidden = !state.leak;
      if (state.leak) {
        badge.innerHTML = "<strong>leak_invariant_violation</strong> · worker-1 visible=[public] · encode_set=[public, secret_audit] · 0 KV cells touched";
      }
    }
  }

  function setBar(id, segments) {
    var bar = byId(id);
    if (!bar) return;
    var html = "";
    segments.forEach(function (pair) {
      html += '<span class="' + pair[0] + '" style="flex-basis:' + pair[1] + '%"></span>';
    });
    bar.innerHTML = html;
  }

  function renderBars() {
    var changed = dirty();
    setBar("bar-auto", changed ? [["reread", 100]] : [["cached", 100]]);
    setBar("bar-prefix", changed ? [["cached", 10], ["reread", 90]] : [["cached", 100]]);
    setBar("bar-hive", [["cached", 92], ["reread", 4], ["stub", 4]]);
    var autoTime = byId("time-auto");
    var prefixTime = byId("time-prefix");
    var hiveTime = byId("time-hive");
    if (autoTime) autoTime.textContent = changed ? "est. 2-5 min cold re-prefill at 140k tokens" : "no edit · stale cache accepted";
    if (prefixTime) prefixTime.textContent = changed ? "est. 2-5 min · the suffix is phase-shifted" : "no edit · prefix retained";
    if (hiveTime) hiveTime.textContent = changed ? "est. ~1 s (not timed) · R=64 seam + W=1024 SWA tail" : "no repair needed";
    var speed = byId("speed-pill");
    if (speed) {
      speed.textContent = changed ? "estimated: only the seam and SWA tail are re-read" : "ready · edit a segment to compare";
      speed.className = changed ? "chip cached" : "chip";
    }
  }

  function renderChapter() {
    var chapter = CHAPTERS[state.chapter] || CHAPTERS[0];
    var title = byId("chapter-title");
    var body = byId("chapter-body");
    if (title) title.textContent = chapter.title;
    if (body) body.textContent = chapter.body;
    var pills = byId("chapter-pills");
    if (pills) {
      Array.prototype.forEach.call(pills.querySelectorAll("button"), function (button, index) {
        var active = index === state.chapter;
        button.setAttribute("aria-pressed", active ? "true" : "false");
        button.classList.toggle("active", active);
      });
    }
    var play = byId("play-btn");
    if (play) play.textContent = state.playing ? "Pause" : "Play";
  }

  function renderControls() {
    toolNames.forEach(function (name) {
      var box = document.querySelector('input[data-tool="' + name + '"]');
      if (box) box.checked = !!state.tools[name];
    });
    for (var i = 0; i < state.present.length; i += 1) {
      var box = byId("turn-" + i);
      if (box) box.checked = !!state.present[i];
    }
    var sys = byId("system-label");
    if (sys) sys.textContent = "system.md v" + state.system;
  }

  function render() {
    renderContext();
    renderBars();
    renderChapter();
    renderControls();
  }

  function applyChapter(index) {
    var chapter = CHAPTERS[index];
    if (!chapter) return;
    state.chapter = index;
    state.system = chapter.state.system;
    state.tools = Object.assign({}, chapter.state.tools);
    state.present = chapter.state.present.slice();
    state.leak = !!chapter.state.leak;
    render();
  }

  function stopPlay() {
    if (state.timer) { window.clearInterval(state.timer); state.timer = null; }
    state.playing = false;
    renderChapter();
  }

  function togglePlay() {
    if (state.playing) { stopPlay(); return; }
    state.playing = true;
    state.timer = window.setInterval(function () {
      applyChapter((state.chapter + 1) % CHAPTERS.length);
      if (state.chapter === 0) { stopPlay(); }
    }, 2600);
    renderChapter();
  }

  function bind() {
    var pills = byId("chapter-pills");
    if (pills) {
      CHAPTERS.forEach(function (chapter, index) {
        var button = document.createElement("button");
        button.type = "button";
        button.textContent = String(index + 1);
        button.title = chapter.title;
        button.setAttribute("aria-pressed", index === 0 ? "true" : "false");
        button.addEventListener("click", function () { stopPlay(); applyChapter(index); });
        pills.appendChild(button);
      });
    }
    var play = byId("play-btn");
    if (play) play.addEventListener("click", togglePlay);
    var prev = byId("prev-btn");
    if (prev) prev.addEventListener("click", function () { stopPlay(); applyChapter((state.chapter + CHAPTERS.length - 1) % CHAPTERS.length); });
    var next = byId("next-btn");
    if (next) next.addEventListener("click", function () { stopPlay(); applyChapter((state.chapter + 1) % CHAPTERS.length); });
    var swap = byId("swap-system");
    if (swap) swap.addEventListener("click", function () { state.system = state.system === 1 ? 2 : 1; render(); });
    var reset = byId("reset-studio");
    if (reset) reset.addEventListener("click", function () { stopPlay(); applyChapter(0); });
    toolNames.forEach(function (name) {
      var box = document.querySelector('input[data-tool="' + name + '"]');
      if (box) box.addEventListener("change", function () { state.tools[name] = box.checked; render(); });
    });
    for (var i = 0; i < turnNames.length; i += 1) {
      (function (index) {
        var box = byId("turn-" + index);
        if (box) box.addEventListener("change", function () { state.present[index] = box.checked; render(); });
      })(i);
    }
    var leak = byId("leak-test");
    if (leak) leak.addEventListener("click", function () { state.leak = !state.leak; render(); });
    var theme = byId("theme-toggle");
    if (theme) {
      var setTheme = function (name) {
        document.documentElement.setAttribute("data-theme", name);
        theme.textContent = name === "dusk" ? "Day" : "Dusk";
        theme.setAttribute("aria-label", name === "dusk" ? "Switch to day theme" : "Switch to dusk theme");
        try { window.localStorage.setItem("inkling-hive-theme", name); } catch (err) { /* offline */ }
      };
      var saved = "day";
      try { saved = window.localStorage.getItem("inkling-hive-theme") || "day"; } catch (err) { saved = "day"; }
      setTheme(saved === "dusk" ? "dusk" : "day");
      theme.addEventListener("click", function () {
        var current = document.documentElement.getAttribute("data-theme") === "dusk" ? "day" : "dusk";
        setTheme(current);
      });
    }
    var rocRows = (DATA && DATA.roc && DATA.roc.eps) ? DATA.roc.eps : [];
    var rocReadout = byId("roc-readout");
    function selectEps(eps) {
      var row = null;
      rocRows.forEach(function (candidate) { if (String(candidate.eps) === String(eps)) row = candidate; });
      Array.prototype.forEach.call(document.querySelectorAll(".roc-marker"), function (marker) {
        marker.classList.toggle("active", String(marker.getAttribute("data-eps")) === String(eps));
      });
      Array.prototype.forEach.call(document.querySelectorAll(".eps-btn"), function (button) {
        button.setAttribute("aria-pressed", String(button.getAttribute("data-eps")) === String(eps) ? "true" : "false");
      });
      if (rocReadout && row) {
        rocReadout.textContent = "eps " + Number(row.eps).toFixed(2) + " · recall @ 1% FPR " +
          (Number(row.recall) * 100).toFixed(1) + "% · AUC " + Number(DATA.roc.auc).toFixed(3);
      }
    }
    Array.prototype.forEach.call(document.querySelectorAll(".roc-marker, .eps-btn"), function (node) {
      node.addEventListener("click", function () { selectEps(node.getAttribute("data-eps")); });
    });
    if (rocRows.length) selectEps(rocRows[0].eps);
  }

  bind();
  render();
})();
"""

# ---------------------------------------------------------------------------
# optional progress page
# ---------------------------------------------------------------------------

PROGRESS_JS = r"""
(function(){var t=document.getElementById("theme-toggle");function set(n){document.documentElement.setAttribute("data-theme",n);if(t)t.textContent=n==="dusk"?"Day":"Dusk";}if(t){t.addEventListener("click",function(){set(document.documentElement.getAttribute("data-theme")==="dusk"?"day":"dusk");});}})();
"""
