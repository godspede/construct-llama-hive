#!/usr/bin/env node
// Builds the Inkling Hive whitepapers: one self-contained HTML file and one Markdown
// companion per paper, plus a series index. Node 22, no dependencies.
//
//   node build.mjs             build every paper that has a body.html
//   node build.mjs --release   also fail if github_repo_url is unset or a paper is missing (a null palimpsest_article_url is allowed)
//
// See AUTHORING.md for the contract.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..');
const RELEASE = process.argv.includes('--release');
const read = (...p) => fs.readFileSync(path.join(HERE, ...p), 'utf8');
const exists = (...p) => fs.existsSync(path.join(HERE, ...p));
const cfg = JSON.parse(read('site.config.json'));
const errors = [];
const fail = m => errors.push(m);

const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const strip = s => String(s).replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
const unesc = s => String(s).replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&nbsp;/g, ' ').replace(/&middot;/g, '·').replace(/&times;/g, '×').replace(/&le;/g, '≤').replace(/&ge;/g, '≥').replace(/&rarr;/g, '→').replace(/&mdash;/g, '—').replace(/&ndash;/g, '–').replace(/&asymp;/g, '≈').replace(/&plusmn;/g, '±').replace(/&sect;/g, '§').replace(/&radic;/g, '√').replace(/&amp;/g, '&');
const slugify = s => strip(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
const STATUSES = ['measured', 'derived', 'estimate', 'threshold', 'unsourced'];
const pad2 = n => String(n).padStart(2, '0');

// ---------- data.json: accept the canonical {entries:[...]} or a bare array ----------
function loadData(slug) {
  const raw = JSON.parse(read('papers', slug, 'data.json'));
  const doc = Array.isArray(raw) ? { entries: raw } : raw;
  if (!Array.isArray(doc.entries) && Array.isArray(doc.values)) { doc.entries = doc.values; delete doc.values; }
  if (!Array.isArray(doc.entries)) { fail(`${slug}/data.json: no "entries" (or "values") array`); doc.entries = []; }
  const byId = new Map();
  for (const e of doc.entries) {
    if (!e.id || e.display === undefined || e.value === undefined) fail(`${slug}/data.json: entry needs id, value, display: ${JSON.stringify(e).slice(0, 80)}`);
    if (byId.has(e.id)) fail(`${slug}/data.json: duplicate id ${e.id}`);
    e.status = e.status || 'measured';
    if (!STATUSES.includes(e.status)) fail(`${slug}/data.json: ${e.id} has unknown status "${e.status}" (use ${STATUSES.join(', ')})`);
    if (e.status === 'measured' && !(e.source && e.key)) fail(`${slug}/data.json: measured entry ${e.id} needs source and key`);
    if (e.status === 'unsourced') console.warn(`warning: ${slug}/data.json: ${e.id} is unsourced; it renders flagged and must not ship`);
    if (e.status === 'derived' && !e.formula) fail(`${slug}/data.json: derived entry ${e.id} needs a formula`);
    if (e.source && !fs.existsSync(path.join(REPO, e.source))) fail(`${slug}/data.json: ${e.id} source file not in repo: ${e.source}`);
    byId.set(e.id, e);
  }
  return { doc, byId };
}

// ---------- {{token}} expansion ----------
const ghUrl = cfg.github_repo_url ? cfg.github_repo_url.replace(/\/$/, '') : null;
// The public repository is one snapshot commit, so a paper cites the release ref, never a commit of the private history.
const refHtml = cfg.github_ref ? (ghUrl ? `<a href="${esc(ghUrl)}/tree/${esc(cfg.github_ref)}"><code>${esc(cfg.github_ref)}</code></a>` : `<code>${esc(cfg.github_ref)}</code>`) : '';
// standalone: the site shows one paper with no series framing (set while fewer than three papers are published).
const SOLO = cfg.standalone === true;
const live = cfg.papers.filter(p => p.slug && exists('papers', p.slug, 'body.html')).map(p => p.slug);
const used = new Map(); // slug -> Set(ids used)
function expand(html, slug, byId, where) {
  const out = html.replace(/\{\{\s*([a-z]+)(?::([^}|]+))?(?:\|([^}]*))?\s*\}\}/g, (m, kind, arg, opt) => {
    arg = arg ? arg.trim() : arg;
    if (kind === 'v') {
      const e = byId.get(arg);
      if (!e) { fail(`${slug}/${where}: unknown data id {{v:${arg}}}`); return m; }
      used.get(slug).add(arg);
      return `<data class="mv${opt === 'plain' ? ' plain' : ''}" value="${esc(e.value)}" data-id="${esc(e.id)}" data-status="${esc(e.status)}" tabindex="0">${esc(e.display)}</data>`;
    }
    if (kind === 'gh') {
      return ghUrl ? `<a class="ghlink" href="${esc(ghUrl)}">${esc(repoName.split('/').pop())}${ICON_GH}</a>` : `<code>${esc(repoName || '')}</code>`;
    }
    if (kind === 'repo') {
      if (!arg) return ghUrl ? `<a href="${esc(ghUrl)}">${esc(ghUrl.replace(/^https?:\/\//, ''))}</a>` : 'the public repository (link added at publication)';
      if (!fs.existsSync(path.join(REPO, arg))) fail(`${slug}/${where}: {{repo:${arg}}} does not exist in the repository`);
      return ghUrl ? `<a class="src" href="${esc(ghUrl)}/blob/${esc(cfg.github_ref)}/${esc(arg)}"><code>${esc(arg)}</code></a>` : `<code>${esc(arg)}</code>`;
    }
    if (kind === 'palimpsest') {
      const t = opt || cfg.palimpsest_article_title;
      return cfg.palimpsest_article_url ? `<a href="${esc(cfg.palimpsest_article_url)}">${esc(t)}</a>` : esc(t);
    }
    if (kind === 'paper') {
      const p = cfg.papers.find(x => x.slug === arg);
      if (!p) { fail(`${slug}/${where}: unknown paper {{paper:${arg}}}`); return m; }
      const t = opt || p.headline;
      return live.includes(arg) ? `<a href="${arg}.html">${esc(t)}</a>` : `${esc(t)} (forthcoming)`;
    }
    fail(`${slug}/${where}: unknown token ${m}`); return m;
  });
  const left = out.match(/\{\{[^}]*\}\}/);
  if (left) fail(`${slug}/${where}: unresolved token ${left[0]}`);
  return out;
}

// ---------- HTML fragment -> Markdown (the documented subset only) ----------
function inlineMd(h) {
  return unesc(h
    .replace(/<sup>(.*?)<\/sup>/g, (m, e) => '^' + strip(e))
    .replace(/<sub>(.*?)<\/sub>/g, (m, e) => '_' + strip(e))
    .replace(/<br\s*\/?>/g, ' ')
    .replace(/<(strong|b)>([\s\S]*?)<\/\1>/g, '**$2**')
    .replace(/<(em|i)>([\s\S]*?)<\/\1>/g, '*$2*')
    .replace(/<code>([\s\S]*?)<\/code>/g, (m, c) => '`' + strip(c) + '`')
    .replace(/<a [^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/g, (m, u, t) => `[${strip(t)}](${u})`)
    .replace(/<[^>]+>/g, '')).replace(/[ \t\n]+/g, ' ').trim();
}
function toMd(html) {
  const keep = [];
  const hold = s => { keep.push(s); return `\n\n@@${keep.length - 1}@@\n\n`; };
  let h = html.replace(/<!--[\s\S]*?-->/g, '');
  h = h.replace(/<pre[^>]*>\s*<code[^>]*>([\s\S]*?)<\/code>\s*<\/pre>/g, (m, c) => hold('```text\n' + unesc(c.replace(/<[^>]+>/g, '')).trim() + '\n```'));
  h = h.replace(/<table[^>]*>([\s\S]*?)<\/table>/g, (m, t) => {
    const cap = (t.match(/<caption[^>]*>([\s\S]*?)<\/caption>/) || [])[1];
    const rows = [...t.matchAll(/<tr[^>]*>([\s\S]*?)<\/tr>/g)].map(r => [...r[1].matchAll(/<t[hd][^>]*>([\s\S]*?)<\/t[hd]>/g)].map(c => inlineMd(c[1]).replace(/\|/g, '\\|') || ' '));
    if (!rows.length) return '';
    // A group row (one cell spanning every column) becomes a bold first cell padded with empty cells, so the table stays rectangular.
    const width = Math.max(...rows.map(r => r.length));
    for (const r of rows) { if (r.length === 1 && width > 1) { r[0] = '**' + r[0].trim() + '**'; while (r.length < width) r.push(' '); } }
    const line = r => '| ' + r.join(' | ') + ' |';
    return hold((cap ? inlineMd(cap.replace(/<\/b>\s*/, '.</b> ')) + '\n\n' : '') + [line(rows[0]), line(rows[0].map(() => '---')), ...rows.slice(1).map(line)].join('\n'));
  });
  h = h.replace(/<h([2-4])[^>]*>([\s\S]*?)<\/h\1>/g, (m, n, t) => hold('#'.repeat(Number(n)) + ' ' + inlineMd(t)));
  h = h.replace(/<ol[^>]*>([\s\S]*?)<\/ol>/g, (m, b) => { let i = 0; return hold([...b.matchAll(/<li[^>]*>([\s\S]*?)<\/li>/g)].map(l => `${++i}. ${inlineMd(l[1])}`).join('\n')); });
  h = h.replace(/<ul[^>]*>([\s\S]*?)<\/ul>/g, (m, b) => hold([...b.matchAll(/<li[^>]*>([\s\S]*?)<\/li>/g)].map(l => `- ${inlineMd(l[1])}`).join('\n')));
  h = h.replace(/<aside[^>]*>([\s\S]*?)<\/aside>/g, (m, b) => hold(toMdInner(b, keep).split('\n').map(l => '> ' + l).join('\n')));
  h = h.replace(/<p[^>]*>([\s\S]*?)<\/p>/g, (m, t) => hold(inlineMd(t)));
  h = h.replace(/<figcaption[^>]*>([\s\S]*?)<\/figcaption>/g, (m, t) => hold('*' + inlineMd(t) + '*'));
  h = h.replace(/<[^>]+>/g, '');
  let md = h; for (let pass = 0; pass < 4; pass++) md = md.replace(/@@(\d+)@@/g, (m, i) => keep[Number(i)]);
  return md.split('\n').map(l => l.replace(/\s+$/, '')).join('\n').replace(/([^\n]) *```text\n/g, '$1\n\n```text\n').replace(/\n{3,}/g, '\n\n').trim();
}
function toMdInner(b, keep) {
  return b.replace(/<span class="ct">([\s\S]*?)<\/span>/g, '<p><strong>$1</strong></p>').replace(/<p[^>]*>([\s\S]*?)<\/p>/g, (m, t) => inlineMd(t) + '\n\n').replace(/@@(\d+)@@/g, (m, i) => keep[Number(i)]).replace(/<[^>]+>/g, '').replace(/\n{3,}/g, '\n\n').trim();
}

// ---------- shared assets ----------
const shellCss = read('shared', 'shell.css');
const shellJs = read('shared', 'shell.js');
const template = read('shared', 'template.html');
const total = cfg.papers.length;
// localStorage throws in some privacy modes; the empty catch falls back to the system/default theme.
// The house theme key is fs-theme, shared with every page of the host site; ?theme=day|dusk overrides it
// for one visit, and the older ih-theme key is still read. localStorage throws in some privacy
// modes; the empty catch falls back to the default theme.
const themeRead = `var t,q=/[?&]theme=(day|dusk)/.exec(location.search);try{t=localStorage.getItem('fs-theme')||localStorage.getItem('ih-theme')}catch(e){}if(q)t=q[1];`;
const themeBoot = cfg.default_theme === 'auto'
  ? `(function(){${themeRead}if(t!=='day'&&t!=='dusk'){t=window.matchMedia&&window.matchMedia('(prefers-color-scheme: dark)').matches?'dusk':'day'}document.documentElement.dataset.theme=t;var m=document.querySelector('meta[name="color-scheme"]');if(m)m.content=t==='dusk'?'dark':'light';})();`
  : `(function(){${themeRead}t=t==='dusk'?'dusk':'day';document.documentElement.dataset.theme=t;var m=document.querySelector('meta[name="color-scheme"]');if(m)m.content=t==='dusk'?'dark':'light';})();`;
// The GitHub mark beside the repository link, as on every article of the host site.
const ICON_GH = '<svg class="gh" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>';
// The back link to the site index: first item of the bar, the same markup as the index's own mark. home_index_url is
// relative to the built page (papers and the series index both sit in inkling-hive/), so a preview under a sub-path
// keeps it; shell.js turns it into a Back step when the reader came from the index.
const siteHost = cfg.site_base_url ? new URL(cfg.site_base_url).host : '';
const homeLink = cfg.home_index_url ? `<a class="fs-mark" id="home-link" data-rp="bar-left" href="${esc(cfg.home_index_url)}" title="${esc(siteHost)}"><span class="fs-back" aria-hidden="true">← </span><b>${esc(siteHost)}</b><span class="sr"> index</span></a>` : '';
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const longDate = iso => { const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso || ''); return m ? `${MONTHS[Number(m[2]) - 1]} ${Number(m[3])}, ${m[1]}` : null; };

const repoName = ghUrl ? ghUrl.replace(/^https?:\/\/[^/]+\//, '') : null;
function endCta() {
  return ghUrl
    ? `The engine, the verifiers and every result file behind this page are Apache-2.0: <a href="${esc(ghUrl)}">view the code and replicate it on GitHub</a>.`
    : `The engine, the verifiers and every result file behind this page are Apache-2.0. <span class="pending">The repository link is added at publication.</span>`;
}
function seriesNav(current) {
  const items = cfg.papers.map((p, i) => {
    const state = p.slug && p.slug === current ? ' <span class="st">this paper</span>' : live.includes(p.slug) ? '' : ' <span class="st">coming</span>';
    const inner = `<span class="n">${pad2(i + 1)}</span><span class="h">${esc(p.short || p.headline)}${state}</span><span class="t">${esc(p.teaser)}</span>`;
    if (p.slug && p.slug === current) return `<li class="m-${p.mark}"><span class="s-item" aria-current="page">${inner}</span></li>`;
    return live.includes(p.slug) ? `<li class="m-${p.mark}"><a class="s-item" href="${p.slug}.html">${inner}</a></li>` : `<li class="m-${p.mark}"><span class="s-item">${inner}</span></li>`;
  });
  if (!cfg.palimpsest_article_url) return items.join('\n');
  const palInner = `<span class="n">+</span><span class="h">${esc(cfg.palimpsest_article_title)}</span><span class="t">Companion article: the agent harness that drives this engine.</span>`;
  items.push(`<li class="m-pal"><a class="s-item" href="${esc(cfg.palimpsest_article_url)}">${palInner}</a></li>`);
  return items.join('\n');
}
// Canonical, Open Graph and Twitter card tags; every URL derives from the one site_base_url config value.
function shareMeta(pageUrl, title, desc) {
  const base = String(cfg.site_base_url || '').replace(/\/$/, '');
  if (!base) return '';
  const url = base + cfg.series_path + (pageUrl || '');
  const img = base + cfg.og_image_path;
  return [`<link rel="canonical" href="${esc(url)}">`, `<link rel="icon" href="/favicon.ico">`, `<meta property="og:url" content="${esc(url)}">`, `<meta property="og:image" content="${esc(img)}">`,
    `<meta name="twitter:card" content="summary_large_image">`, `<meta name="twitter:title" content="${esc(title)}">`, `<meta name="twitter:description" content="${esc(desc)}">`, `<meta name="twitter:image" content="${esc(img)}">`].join('\n');
}
const fill = (tpl, map) => tpl.replace(/%%([A-Z_]+)%%/g, (m, k) => { if (!(k in map)) { fail(`template: no value for ${m}`); return m; } return map[k]; });

// ---------- build ----------
fs.mkdirSync(path.join(HERE, 'dist'), { recursive: true });
const built = [];
for (const [i, p] of cfg.papers.entries()) {
  const slug = p.slug;
  if (p.coming) { if (slug) fail(`${p.headline}: a coming part must have no slug`); continue; }
  if (!live.includes(slug)) { if (RELEASE) fail(`--release: paper ${slug} has no body.html`); continue; }
  used.set(slug, new Set());
  const meta = JSON.parse(read('papers', slug, 'meta.json'));
  const { doc, byId } = loadData(slug);
  const X = (h, where) => expand(h, slug, byId, where);
  let body = X(read('papers', slug, 'body.html'), 'body.html');
  const toc = [];
  body = body.replace(/<h2([^>]*)>([\s\S]*?)<\/h2>/g, (m, attrs, t) => {
    const id = (attrs.match(/id="([^"]+)"/) || [])[1] || slugify(t);
    const short = (attrs.match(/data-toc="([^"]+)"/) || [])[1] || strip(t);
    toc.push(`<li><a href="#${id}">${esc(short)}</a></li>`);
    return `<h2 id="${id}">${t}</h2>`;
  });
  const bodyForMd = body;
  body = body.replace(/<table([^>]*)>([\s\S]*?)<\/table>/g, (m, a, t) => {
    const cap = strip((t.match(/<caption[^>]*>([\s\S]*?)<\/caption>/) || [, 'Table'])[1]);
    return `<div class="table-scroll" tabindex="0" role="region" aria-label="${esc(cap)}"><table${a}>${t}</table></div>`;
  });
  const sub = X(meta.sub_html, 'meta.json sub_html');
  // intro_fold N: on narrow or tall screens only the first N intro entries sit above the evidence; the rest move below the
  // toy's <!-- intro-more --> marker (the first charts), so a phone reader meets a chart before more text. Desktop is unchanged.
  const introBlock = (xs, cls) => xs.map(x => /^\s*<(ul|ol)\b/.test(x) ? (cls ? x.replace(/^(\s*<(?:ul|ol)\b)/, `$1 data-fold="${cls}"`) : x) : `<p${cls ? ` data-fold="${cls}"` : ''}>${x}</p>`).join('\n');
  const introAll = meta.intro_html || [];
  const fold = Number.isInteger(meta.intro_fold) ? meta.intro_fold : introAll.length;
  if (fold < 0 || fold > introAll.length) fail(`${slug}/meta.json: intro_fold ${meta.intro_fold} is outside 0..${introAll.length}`);
  const intro = X(introBlock(introAll.slice(0, fold), '') + (fold < introAll.length ? '\n' + introBlock(introAll.slice(fold), 'wide') : ''), 'meta.json intro_html');
  const introNarrow = fold < introAll.length ? X(`<div class="intro-more">${introBlock(introAll.slice(fold), '')}</div>`, 'meta.json intro_html') : '';
  const standfirstSub = `<p>${sub}</p>`;
  const standfirst = intro;
  const byline = [esc(cfg.hardware), refHtml ? `result files at ${refHtml}` : '', X(meta.byline_html || '', 'meta.json byline_html'),
    ghUrl ? `<a href="${esc(ghUrl)}">Code and replication on GitHub</a>` : '<span class="pending">Apache-2.0 repository link added at publication</span>'].filter(Boolean).join(' <span aria-hidden="true">·</span> ');
  if (!longDate(meta.date)) fail(`${slug}/meta.json: date must be YYYY-MM-DD (got ${meta.date})`);
  const authorLine = `By ${esc(cfg.author)} <span aria-hidden="true">·</span> <time datetime="${esc(meta.date)}">${longDate(meta.date)}</time>`;
  const toy = exists('papers', slug, 'toy.html') ? X(read('papers', slug, 'toy.html'), 'toy.html') : '';
  if (introNarrow && !toy.includes('<!-- intro-more -->')) fail(`${slug}: meta.json sets intro_fold but toy.html has no <!-- intro-more --> marker`);
  const toyHtml = introNarrow ? toy.replace('<!-- intro-more -->', introNarrow) : toy;
  const toyCss = exists('papers', slug, 'toy.css') ? read('papers', slug, 'toy.css') : '';
  const toyJs = exists('papers', slug, 'toy.js') ? read('papers', slug, 'toy.js') : '';
  // every id a toy reads through WP.chip / WP.value / WP.display / data-v must exist
  // every data id a toy names must exist: data-v="id" in toy.html, and any quoted dotted string in toy.js
  for (const m of [...toy.matchAll(/data-v="([\w.\-]+)"/g), ...toyJs.matchAll(/['"]([a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+)['"]/g)]) { if (!byId.has(m[1])) fail(`${slug}/toy: unknown data id ${m[1]}`); else used.get(slug).add(m[1]); }
  const dataJson = JSON.stringify(doc).replace(/</g, '\\u003c');
  const html = fill(template, {
    MARK: p.mark, SLUG: slug, SERIES: esc(cfg.series), NUM: pad2(i + 1), TOTAL: pad2(total),
    TITLE: esc(p.headline) + ' · ' + esc(cfg.series), HEADLINE: esc(p.headline), HEADLINE_HTML: esc(p.headline).replace(/\S+-\S+/g, w => `<span class="nb">${w}</span>`), SHORT: esc(p.short || p.headline), HEAD_ATTR: p.headline.length > 64 ? ' class="long"' : '', KICKER: esc(meta.kicker || ''),
    DESCRIPTION: esc(meta.description), SHARE_META: shareMeta(slug + '.html', p.headline, meta.description), THEME_BOOT: themeBoot, STANDFIRST_SUB: standfirstSub, STANDFIRST: standfirst, BYLINE: byline, AUTHOR_LINE: authorLine,
    REPO_TAG: ghUrl ? `<a class="repo" href="${esc(ghUrl)}" title="${esc(repoName)} on GitHub"><code>${esc(repoName)}</code>${ICON_GH}</a>` : '',
    HOME_LINK: homeLink,
    END_CTA: endCta(), TOY_TITLE: esc(meta.toy_title), TOY: toyHtml,
    TOC: toc.join(''), BODY: body, SERIES_NAV: seriesNav(slug),
    FOOT: X(meta.foot_html || '', 'meta.json foot_html'),
    CSS: shellCss + '\n' + toyCss, DATA: dataJson, JS: shellJs + '\n;' + toyJs,
  });
  // standalone: one paper, no series. The bar shows the paper's short title, the kicker drops the series name, and the
  // closing section keeps only the code link, renamed "The code".
  const page = !SOLO ? html : html
    .replace(/<a class="bar-title" href="index\.html">[\s\S]*?<\/a>/, `<span class="bar-title">${esc(p.short || p.headline)}</span>`)
    .replace(`<span class="tag">${esc(cfg.series)} · `, '<span class="tag">')
    .replace(`<title>${esc(p.headline)} · ${esc(cfg.series)}</title>`, `<title>${esc(p.headline)}</title>`)
    .replace('<li><a href="#series">The series</a></li>', '<li><a href="#code">The code</a></li>')
    .replace(/<section class="series" id="series" aria-labelledby="series-h">\s*<h2 id="series-h">The series<\/h2>\s*<ol>[\s\S]*?<\/ol>/, '<section class="series" id="code" aria-labelledby="code-h">\n        <h2 id="code-h">The code</h2>');
  if (SOLO && /\bseries\b/i.test(page.replace(/class="series"/g, '').replace(/<script[\s\S]*?<\/script>/g, '').replace(/<style>[\s\S]*?<\/style>/g, ''))) fail(`${slug}: standalone page still says "series"`);
  fs.writeFileSync(path.join(HERE, 'dist', slug + '.html'), page);

  // Markdown companion
  // A count or rank shown as a fraction (3/3) or a rank (#1) is stored as a bare ratio or number; the exact cell leads with the display and keeps the stored value and unit beside it.
  const exact = e => (/^(\d+\/\d+|#\d+)$/.test(String(e.display)) ? `${e.display} (value ${e.value}, ${e.unit || 'count'})` : `${e.value}${e.unit ? ' ' + e.unit : ''}`).replace(/\|/g, '\\|');
  const prov = doc.entries.map(e => `| \`${e.id}\` | ${String(e.display).replace(/\|/g, '\\|')} | ${exact(e)} | ${e.status} | ${e.source ? '`' + e.source + '` › `' + e.key + '`' : (e.formula || '').replace(/\|/g, '\\|')} | ${e.milestone || ''} |`).join('\n');
  const md = [
    `# ${p.headline}`,
    SOLO ? `*Hardware: ${cfg.hardware}. This file is the text companion of \`${slug}.html\`; every number is rendered from the provenance table at the end.*` : `*${cfg.series} whitepaper, part ${i + 1} of ${total}. Hardware: ${cfg.hardware}. This file is the text companion of \`${slug}.html\`; every number is rendered from the provenance table at the end.*`,
    `**${inlineMd(sub)}**`,
    toMd(intro),
    ghUrl ? `Code and result files: ${ghUrl}` : 'Code and result files: Apache-2.0 repository, link added at publication.',
    `## Figures, described in text: ${meta.toy_title}`,
    (meta.toy_md || []).map(x => inlineMd(X(x, 'meta.json toy_md'))).join('\n\n'),
    toMd(bodyForMd),
    '## Data and provenance',
    `Every value below is embedded in the HTML page as JSON (\`<script type="application/json" id="paper-data">\`). Paths are relative to the repository root${cfg.github_ref ? ` at \`${cfg.github_ref}\`` : ''}. ${meta.run_labels ? meta.run_labels + ' ' : ''}Status: *measured* is read straight from a result file; *derived* is arithmetic on measured values, with the formula shown; *estimate* and *unsourced* are not measurements; *threshold* is a verifier pass/fail limit.`,
    '| id | shown as | exact value | status | source › key, or formula | run |\n| --- | --- | --- | --- | --- | --- |\n' + prov,
    meta.foot_html ? '## Credits\n\n' + inlineMd(X(meta.foot_html, 'meta.json foot_html')) : '',
    SOLO ? '' : '## Series',
    SOLO ? '' : cfg.papers.map((q, j) => `${j + 1}. ${live.includes(q.slug) ? `[${q.headline}](${q.slug}.md)` : q.headline + (q.coming ? '' : ' (forthcoming)')}`).join('\n') + (cfg.palimpsest_article_url ? `\n\nCompanion: [${cfg.palimpsest_article_title}](${cfg.palimpsest_article_url})` : ''),
  ].filter(Boolean).join('\n\n') + '\n';
  fs.writeFileSync(path.join(HERE, 'dist', slug + '.md'), md);
  const unusedIds = doc.entries.filter(e => !used.get(slug).has(e.id)).length;
  built.push({ slug, kb: Math.round(Buffer.byteLength(html) / 1024), ids: used.get(slug).size, unused: unusedIds });
}

// ---------- series index ----------
{
  const html = `<!doctype html>
<html lang="en" data-mark="khaki"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(cfg.series)}</title><meta name="description" content="${esc(cfg.series_tagline)}: a three-part series of measured whitepapers on long-context KV engineering for a single 24 GB GPU."><meta name="color-scheme" content="light dark">
<meta property="og:type" content="website"><meta property="og:title" content="${esc(cfg.series)}"><meta property="og:description" content="${esc(cfg.series_tagline)}">
${shareMeta('', cfg.series, cfg.series_tagline)}
<script>${themeBoot}</script><style>${shellCss}</style></head><body>
<header class="bar"><div class="bar-in">${homeLink}<span class="bar-title">${esc(cfg.series)}</span><span class="sp"></span>
<span class="btn-group"><button class="btn fs-btn fs-tog" id="theme-btn" data-rp="bar-right" type="button" aria-label="Switch to dusk theme" title="Switch to dusk theme"><svg class="ic-moon" viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M13.5 9.6A5.75 5.75 0 0 1 6.4 2.5a5.75 5.75 0 1 0 7.1 7.1z"/></svg><svg class="ic-sun" viewBox="0 0 16 16" aria-hidden="true" focusable="false"><circle cx="8" cy="8" r="2.75"/><path d="M8 1.5v1.5M8 13v1.5M1.5 8H3M13 8h1.5M3.4 3.4l1.06 1.06M11.54 11.54l1.06 1.06M3.4 12.6l1.06-1.06M11.54 4.46l1.06-1.06"/></svg></button></span></div></header>
<div class="frame"><div class="stage"><main class="sheet" id="main" data-rp="content"><p class="kicker"><span class="tag">Whitepaper series · ${esc(cfg.hardware)}</span></p>
<h1>${esc(cfg.series_tagline)}</h1>
<p class="index-lede">Papers on running very long contexts and agent swarms on a single consumer GPU. Each one leads with the evidence, then shows the measurements, the caveats and the commands to reproduce them.</p>
<section class="series" aria-label="Papers"><ol>${seriesNav(null)}</ol><p class="endline">${endCta()}</p></section></main></div></div>
<script type="application/json" id="paper-data">{"entries":[]}</script><script>${shellJs}</script></body></html>`;
  const only = live[0];
  fs.writeFileSync(path.join(HERE, 'dist', 'index.html'), SOLO && only
    ? `<!doctype html><meta charset="utf-8"><title>Moved</title><link rel="canonical" href="${esc(String(cfg.site_base_url || '').replace(/\/$/, '') + cfg.series_path + only + '.html')}"><meta http-equiv="refresh" content="0; url=${only}.html"><p><a href="${only}.html">Continue to the paper</a>.</p>
`
    : html);
}

if (RELEASE) {
  if (!cfg.github_repo_url) fail('--release: site.config.json github_repo_url is unset');
}
for (const b of built) console.log(`built dist/${b.slug}.html  ${b.kb} KB  ${b.ids} data ids used, ${b.unused} unused`);
if (errors.length) { console.error('\nBUILD FAILED\n- ' + errors.join('\n- ')); process.exit(1); }
console.log(`ok: ${built.length} paper(s) + index${RELEASE ? ' (release)' : ''}`);
