# SPDX-License-Identifier: Apache-2.0
"""Inline CSS stylesheets for the offline Inkling Hive report."""

from __future__ import annotations

CSS = r"""
:root {
  color-scheme: light;
  --ground: #fbfaf2;
  --paper: #ffffff;
  --panel2: #f4f8e4;
  --line: #e3dcc4;
  --text: #1c2024;
  --dim: #5f6152;
  --accent: #4f5f8c;
  --cached:#dde6a8;
  --reread:#a8324d;
  --stub:#efe7cf;
  --heading: #1c2024;
  --ok: #5d6a35;
  --warn: #8a6d1f;
  --crit: #a8324d;
  --code: #f4f8e4;
  --codetext: #1c2024;
  --shadow: 0 8px 24px rgba(28, 32, 36, 0.08);
}
html[data-theme="dusk"] {
  color-scheme: dark;
  --ground: #141b29;
  --paper: #182136;
  --panel2: #212c45;
  --line: #2a3550;
  --text: #e6e9f2;
  --dim: #a3abc2;
  --accent: #b3bb7c;
  --cached: #6d7c3a;
  --reread: #a8324d;
  --stub: #2a3550;
  --heading: #e2d3a4;
  --ok: #b3bb7c;
  --warn: #e2d3a4;
  --crit: #e2919f;
  --code: #212c45;
  --codetext: #e6e9f2;
  --shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--ground);
  color: var(--text);
  font: 16px/1.55 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  letter-spacing: 0.005em;
}
a { color: var(--accent); }
h1, h2, h3, h4 { color: var(--heading); line-height: 1.18; }
h1 { font-size: clamp(1.9rem, 4vw, 3.2rem); margin: 0 0 0.6rem; }
h2 { font-size: clamp(1.35rem, 2.4vw, 2rem); margin: 0 0 0.5rem; }
h3 { font-size: 1.08rem; margin: 1.2rem 0 0.4rem; }
p { margin: 0.55rem 0; }
strong, b { color: var(--heading); }
em, i { color: var(--text); }
code {
  background: var(--code);
  color: var(--codetext);
  padding: 0.1rem 0.32rem;
  border-radius: 4px;
  font-size: 0.92em;
}
pre {
  background: var(--code);
  color: var(--codetext);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 0.8rem 0.9rem;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
}
.topbar {
  position: sticky;
  top: 0;
  z-index: 20;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.8rem;
  padding: 0.7rem 1rem;
  background: color-mix(in srgb, var(--paper) 92%, transparent);
  border-bottom: 1px solid var(--line);
}
.brand { font-weight: 700; color: var(--heading); letter-spacing: 0.02em; }
.brand span { color: var(--accent); }
.wrap { width: 100%; max-width: 74rem; margin: 0 auto; padding: 0 1rem; }
header.hero { padding: 2.2rem 0 1.2rem; }
.lede { color: var(--dim); max-width: 62rem; font-size: 1.04rem; }
.pill, button {
  font: inherit;
  border: 1px solid var(--line);
  background: var(--paper);
  color: var(--text);
  border-radius: 999px;
  padding: 0.38rem 0.82rem;
  cursor: pointer;
}
button:hover, .pill:hover { border-color: var(--accent); }
button:focus-visible, a:focus-visible, input:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
button[aria-pressed="true"], .pill.active {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--paper);
}
html[data-theme="dusk"] .brand span,
html[data-theme="dusk"] a { color: var(--accent); }
nav.toc { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 1rem 0 0; }
nav.toc a { text-decoration: none; }
main { padding-bottom: 3rem; }
section {
  background: var(--paper);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 1.15rem;
  margin: 1rem 0;
  box-shadow: var(--shadow);
}
section > h2 { border-bottom: 1px solid var(--line); padding-bottom: 0.45rem; }
.grid { display: grid; gap: 0.9rem; }
.grid.two { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.grid.three { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.grid.four { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.tile {
  background: var(--panel2);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.75rem 0.85rem;
}
.tile .k { color: var(--dim); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; }
.tile .v { color: var(--heading); font-size: 1.32rem; font-weight: 700; margin-top: 0.15rem; }
.tile .s { color: var(--dim); font-size: 0.86rem; }
.ok { color: var(--ok); } .warn { color: var(--warn); } .crit { color: var(--crit); }
.chip {
  display: inline-block;
  border: 1px solid var(--line);
  background: var(--panel2);
  color: var(--heading);
  border-radius: 999px;
  padding: 0.1rem 0.55rem;
  font-size: 0.82rem;
  margin: 0.12rem;
}
.chip.cached { background: var(--cached); color: #1c2024; }
.chip.reread { background: var(--reread); color: #ffffff; }
.chip.stub { background: var(--stub); color: var(--text); }
.studio {
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.9rem;
  background: var(--panel2);
  margin-top: 0.8rem;
}
.chapter-bar { display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; }
.chapter-pills { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-left: auto; }
.chapter-pills button { padding: 0.22rem 0.6rem; font-size: 0.85rem; }
.chapter-title { color: var(--heading); font-weight: 700; margin: 0.8rem 0 0.2rem; }
.chapter-body { color: var(--text); margin: 0; }
.studio-grid { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 0.9rem; margin-top: 0.9rem; }
.context-view {
  background: var(--paper);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.7rem;
  min-height: 19rem;
}
.seg {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  border: 1px solid var(--line);
  border-left: 5px solid var(--line);
  border-radius: 8px;
  padding: 0.35rem 0.55rem;
  margin: 0.28rem 0;
  font-size: 0.86rem;
}
.seg .name { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.seg.cached { border-left-color: var(--cached); }
.seg.reread { border-left-color: var(--reread); background: color-mix(in srgb, var(--reread) 10%, var(--paper)); }
.seg.stub { border-left-color: var(--stub); color: var(--dim); font-style: italic; }
.seg.leak { border-left-color: var(--reread); background: color-mix(in srgb, var(--reread) 18%, var(--paper)); }
.seg .tag { font-size: 0.72rem; color: var(--dim); }
.controls { display: flex; flex-direction: column; gap: 0.55rem; }
.control-group { border: 1px solid var(--line); border-radius: 10px; padding: 0.6rem; background: var(--paper); }
.control-group h3 { margin: 0 0 0.4rem; font-size: 0.92rem; }
.control-group label { display: inline-flex; align-items: center; gap: 0.3rem; margin: 0.15rem 0.45rem 0.15rem 0; font-size: 0.9rem; }
#leak-badge {
  border: 1px solid var(--reread);
  background: color-mix(in srgb, var(--reread) 16%, var(--paper));
  border-radius: 8px;
  padding: 0.5rem 0.6rem;
  font-size: 0.88rem;
}
#leak-badge strong { color: var(--crit); }
.bar-card { background: var(--paper); border: 1px solid var(--line); border-radius: 12px; padding: 0.7rem; }
.bar-card h4 { margin: 0 0 0.2rem; }
.bar-card .time { color: var(--dim); font-size: 0.84rem; margin: 0 0 0.5rem; }
.kvbar { display: flex; height: 20px; border-radius: 6px; overflow: hidden; border: 1px solid var(--line); background: var(--stub); }
.kvbar span { display: block; height: 100%; transition: flex-basis 280ms ease; }
.kvbar .cached { background: var(--cached); }
.kvbar .reread { background: var(--reread); }
.kvbar .stub { background: var(--stub); }
.legend { display: flex; flex-wrap: wrap; gap: 0.7rem; margin-top: 0.5rem; font-size: 0.82rem; color: var(--dim); }
.legend i { display: inline-block; width: 0.8rem; height: 0.8rem; border-radius: 3px; margin-right: 0.25rem; vertical-align: -0.1rem; }
.swatch-cached { background: var(--cached); } .swatch-reread { background: var(--reread); } .swatch-stub { background: var(--stub); }
.arena-bar { display: flex; height: 24px; border-radius: 7px; overflow: hidden; border: 1px solid var(--line); margin: 0.4rem 0; }
.arena-bar span { display: flex; align-items: center; justify-content: center; color: #1c2024; font-size: 0.72rem; font-weight: 700; white-space: nowrap; }
.arena-bar .a1 { background: #a3b35f; }
.arena-bar .a2 { background: #d8cba3; }
.arena-bar .a3 { background: #b6c1e2; }
.arenas { display: flex; flex-wrap: wrap; gap: 0.5rem; color: var(--dim); font-size: 0.85rem; }
.table-wrap { overflow-x: auto; margin-top: 0.5rem; }
table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
th, td { text-align: left; border-bottom: 1px solid var(--line); padding: 0.35rem 0.45rem; vertical-align: top; }
th { color: var(--heading); font-weight: 650; }
.chart-bg { fill: var(--panel2); stroke: var(--line); }
.chart-grid { stroke: var(--line); stroke-width: 1; opacity: 0.75; }
.chart-axis { stroke: var(--line); stroke-width: 1.4; }
.chart-tick { fill: var(--dim); font-size: 11px; font-family: ui-sans-serif, system-ui, sans-serif; }
.chart-label { fill: var(--heading); font-size: 12.5px; font-weight: 650; font-family: ui-sans-serif, system-ui, sans-serif; }
.series-a, .series-b, .series-c { fill: none; stroke-width: 2.4; stroke-linejoin: round; stroke-linecap: round; }
.series-a { stroke: var(--reread); }
.series-b { stroke: var(--warn); stroke-dasharray: 6 4; }
.series-c { stroke: var(--ok); stroke-width: 3; }
.series-a-fill { fill: var(--reread); } .series-b-fill { fill: var(--warn); } .series-c-fill { fill: var(--ok); }
.probe-dot { fill: var(--accent); opacity: 0.9; }
.probe-stem { stroke: var(--accent); stroke-width: 1; opacity: 0.28; }
.hist-bar { fill: var(--accent); opacity: 0.82; }
.chart-diagonal { stroke: var(--dim); stroke-dasharray: 5 5; opacity: 0.7; }
.roc-line { fill: none; stroke: var(--accent); stroke-width: 2.6; stroke-linejoin: round; }
.roc-marker { fill: var(--reread); stroke: var(--paper); stroke-width: 2; cursor: pointer; }
.roc-marker.active { fill: var(--heading); r: 8; }
.roc-controls { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.5rem; }
.audit {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.82rem;
  background: var(--code);
  color: var(--codetext);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 0.55rem 0.65rem;
  overflow-wrap: anywhere;
}
.latent { color: var(--accent); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.side { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.6rem; }
.note { border-left: 4px solid var(--accent); padding: 0.35rem 0 0.35rem 0.7rem; color: var(--dim); }
footer { color: var(--dim); font-size: 0.85rem; padding: 0.8rem 0 1.6rem; }
.sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); border: 0; }
@media (max-width: 860px) {
  .grid.two, .grid.three, .grid.four, .studio-grid, .side { grid-template-columns: minmax(0, 1fr); }
  section { padding: 0.9rem; }
  .chapter-pills { margin-left: 0; }
}
@media (max-width: 420px) {
  .topbar { padding: 0.55rem 0.65rem; }
  .wrap { padding: 0 0.65rem; }
  .tile .v { font-size: 1.12rem; }
}
"""

PROGRESS_CSS = r"""
:root { color-scheme: light; --ground:#fbfaf2; --paper:#ffffff; --panel2:#f4f8e4; --line:#e3dcc4; --text:#1c2024; --dim:#5f6152; --accent:#4f5f8c; --head:#1c2024; }
html[data-theme="dusk"] { color-scheme: dark; --ground:#141b29; --paper:#182136; --panel2:#212c45; --line:#2a3550; --text:#e6e9f2; --dim:#a3abc2; --accent:#b3bb7c; --head:#e2d3a4; }
* { box-sizing: border-box; }
body { margin:0; background:var(--ground); color:var(--text); font:16px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; }
.wrap { width:100%; max-width:44rem; margin:0 auto; padding:0.9rem; }
header { padding:1rem 0 0.4rem; }
h1 { color:var(--head); font-size:1.55rem; margin:0 0 0.3rem; }
.lede { color:var(--dim); margin:0 0 0.7rem; }
.card { background:var(--paper); border:1px solid var(--line); border-radius:14px; padding:0.85rem; margin:0.7rem 0; }
.grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:0.6rem; }
.tile { background:var(--panel2); border:1px solid var(--line); border-radius:10px; padding:0.6rem; }
.tile .k { color:var(--dim); font-size:0.76rem; text-transform:uppercase; letter-spacing:0.06em; }
.tile .v { color:var(--head); font-size:1.16rem; font-weight:700; }
ul { margin:0.4rem 0 0; padding-left:1.1rem; }
code { background:var(--panel2); padding:0.1rem 0.3rem; border-radius:4px; }
@media (max-width:420px) { .grid { grid-template-columns:minmax(0,1fr); } .wrap { padding:0.65rem; } }
"""
