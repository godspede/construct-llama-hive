# Authoring an Inkling Hive whitepaper

Each paper is one self-contained HTML file (no network requests, system fonts) plus a
Markdown companion, built from a shared shell and a per-paper folder. Paper 1
(`papers/wht-kv4-3m-warm-pool-cuda/`) is the worked example: copy its shape.

## Build and check

```text
node build.mjs                 # dist/<slug>.html, dist/<slug>.md, dist/index.html
node build.mjs --release       # also fails if github_repo_url in site.config.json is unset or a paper has no body
PUPPETEER_CORE_DIR=<dir containing node_modules/puppeteer-core> node qa/check.mjs
```

Node 22, no dependencies for the build. The check needs `puppeteer-core` and
`/usr/bin/google-chrome`. It runs a leak scan (private paths, host names, unresolved
`{{...}}` / `%%...%%`), then loads every page at 412x900 and 1280x900 in both themes:
no horizontal overflow, no console errors, no network requests, every chip resolves,
figure controls work from the keyboard, and the page prints to PDF with the bar, rail
and controls hidden. Screenshots go to `qa/shots/` (gitignored). Look at them; the
check does not judge layout.

### House style and alignment

The papers follow the host site's research-page house style: the top bar
(the back link to the site index and the series title at the far left, Read aloud and the sun/moon theme
toggle at the far right, 16 px from the viewport's edges), the 1040 px / 24 px content container,
the `fs-theme` day/dusk key, the byline and the repository link with its GitHub mark.
The spec is the host site's `RESEARCH-PAGE-STYLE.md`, which is not included in this repository; this
paragraph and the alignment check below are what it requires here. Layout is judged by the alignment check:

```text
PLAYWRIGHT_DIR=<dir containing node_modules/playwright> node qa/align.mjs [--shots DIR] [--report FILE] URL [URL ...]
```

At 1440x900 and 390x844 in both themes it measures the bar's left item
(`data-rp="bar-left"`), its right item (`data-rp="bar-right"`) and the content sheet
(`data-rp="content"`) on every URL, and fails if any page's edges or insets differ from
the first URL's by more than 1 px. Put the site index first and the new paper
after it. Each paper needs a `date` (ISO `YYYY-MM-DD`) in its `meta.json`; the byline
reads "By <author> · <date>", and the author comes from `site.config.json`.

## File set

| File | Purpose |
| --- | --- |
| `site.config.json` | Series name, the two publication URLs (null until known), `home_index_url` (the back link to the site index in every paper header, relative to the built page so it works on famelos.com and in a preview under a sub-path; omit to drop it. A reader who came from the index goes Back to it instead, from the back/forward cache), paper order, and each paper's `headline`, optional `short` (contents rail, series list and index), `teaser`, `mark`. A headline over 64 characters is set smaller. The H1 and `<title>` come only from here. |
| `shared/shell.css`, `shell.js`, `template.html` | The shared layer. Do not fork per paper. |
| `papers/<slug>/data.json` | Every number the paper prints, with provenance. |
| `papers/<slug>/meta.json` | `date` (ISO, required: the byline date), `kicker`, `description`, `sub_html` (standfirst), `intro_html[]`, `byline_html`, `toy_title`, `toy_md[]` (text that stands in for the figure in the Markdown file), `foot_html`. |
| `papers/<slug>/body.html` | Article fragment: `<h2>` sections, prose, tables. A paper without it is listed as forthcoming and not built. |
| `papers/<slug>/toy.html`, `toy.css`, `toy.js` | The interactive figure, inlined directly under the standfirst. |

## Data and provenance

`data.json` is `{ "commit", "entries": [ ... ] }` (`values` or a bare array also load).
Each entry: `id` (dotted lowercase, e.g. `m10.wht_kv4.kl`), `value`, `display` (the exact
text to print, unit included), `label`, `status`, and optionally `unit`, `milestone`,
`conditions`.

| `status` | Required | Renders as |
| --- | --- | --- |
| `measured` | `source` (repo-relative path that exists) and `key` | solid chip |
| `derived` | `formula`, and `inputs` (ids) where possible | dashed chip |
| `estimate`, `threshold` | a `formula` or `conditions` saying where it comes from | dotted chip |
| `unsourced` | nothing; build warns | italic with a red "?"; do not ship one |

Rules: the result file wins over any brief. Never re-round, convert or extrapolate a
measured value in prose; add a `derived` entry with its formula. For small samples
print counts (`3/3`), not percentages. Say what the input was (real activations,
synthetic pages, host-side only) next to the number. Paths in provenance are
repo-relative; no machine names, user names or local paths anywhere, comments included.

## Tokens in fragments

| Token | Result |
| --- | --- |
| `{{v:id}}` | Chip with provenance on hover, tap and focus. Unknown id fails the build. |
| `{{v:id\|plain}}` | Same, without the chip box (for headings and dense text). |
| `{{repo:path}}` | Path checked to exist; a link once `github_repo_url` is set, else `<code>`. |
| `{{repo}}` | Repository link, or "link added at publication" wording until set. |
| `{{palimpsest\|text}}`, `{{paper:slug\|text}}` | Links to the companion article and to another paper; plain text until the target exists. |

Type no number by hand that came from a run. In `toy.html` use `<span data-v="id"></span>`
(add `data-plain` for the unboxed form) and call `WP.fill(root)`.

## Components (classes in `shell.css`)

- Tables: plain `<table>` with `<caption><b>Title</b>Note</caption>`; `td.num` right-aligned
  tabular numerals; `tr.group` small-caps group row; `.win` (accent) and `.bad` (muted red)
  always beside a word or sign, never colour alone; `tr.hl` highlighted row; `.unmeasured`
  for cells this project did not measure, with plain words such as "not measured".
- `.callout` and `.callout.caveat` with a `<span class="ct">` title.
- `<pre class="cmd"><code>` gets a Copy button; `<ol class="steps">` for numbered procedures.
- Figure furniture: `.band` (two columns, one below 760 px), `.fig-title`, `.fig-sub`,
  `.fig-note`, `.seg` (radio group), `.pbtn` (button), `.ctl` (labelled control),
  `.tagline.ill` (the "illustrative" tag).
- Section headings: `<h2 id="..." data-toc="Short title">` feeds the contents rail.

## Writing a toy

- It teaches the mechanism. Put the measured table first and the chart beside it.
- Anything computed in the browser carries `.tagline.ill` and says it is not model data.
  A time-scaled animation says so and prints the true figures.
- Never put two different kinds of measurement on one axis (e.g. a GPU restore and a
  host-side read-back). Use separate labelled groups.
- Native controls only (radio, range, button) so the keyboard works; visible focus.
- Skip animation when `WP.reducedMotion()` is true and show the end state.
- Must work at 412 px: no fixed widths; SVG with `viewBox` and text of at least 14 units
  on a 520-unit-wide box.
- Prefix every class and id with something of your own (`.lane-lbl`, not `.lbl`): toy CSS
  shares the page with the shell.
- Print: wrap anything interactive-only in `.ill-panel` or `.no-print`; the measured table
  must remain.
- The build checks every `data-v` id and every quoted dotted id in `toy.js` against `data.json`.

`WP` API: `WP.entry(id)`, `WP.value(id)`, `WP.display(id)`, `WP.chip(id, {plain, text})`,
`WP.fill(el)`, `WP.reducedMotion()`, `WP.theme()`, `WP.onTheme(fn)`, `WP.css('--accent')`,
`WP.tip(eventOrElement, text)` / `WP.tip(null)`.

## Colour and identity

Day theme is the default; dusk is the alternate (`default_theme` may be `"auto"`).
Navy `--accent` is shared by every paper. A paper's own identity is its number and one
secondary chart hue, `--mark`, chosen by `mark` in the config: khaki, moss, wine, olive,
umber. Each was checked against navy for separation in both themes; a new hue needs the
same check. Use `--mark` for the second series only, label marks directly, and vary shape
as well as colour. Status colours (`--ok`, `--bad`, `--warn`) are not series colours.

## Before handing over

1. `node build.mjs`, the check and `qa/align.mjs` (against the index) all pass.
2. You have looked at the screenshots at both widths in both themes, and at the print page.
3. Every claim matches its result file, and the caveats section says what was not measured.
4. The Markdown companion reads sensibly on its own.
