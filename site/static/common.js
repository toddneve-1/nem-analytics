// Shared helpers: theme toggle, colour tokens, responsive re-rendering, data tables.

(function themeInit() {
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch (e) { /* storage unavailable */ }
  if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
})();

const NEM = {};

NEM.css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

NEM.isDark = () => {
  const t = document.documentElement.dataset.theme;
  if (t) return t === "dark";
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
};

NEM.tokens = () => ({
  text: NEM.css("--text"),
  text2: NEM.css("--text-2"),
  surface: NEM.css("--surface"),
  grid: NEM.css("--grid"),
  bad: NEM.css("--bad"),
  s1: NEM.css("--s1"),
  s2: NEM.css("--s2"),
  s3: NEM.css("--s3"),
  s4: NEM.css("--s4"),
  ink: NEM.css("--ink"),
  coal: NEM.css("--coal"),
  unserved: NEM.css("--unserved"),
  unservedLine: NEM.css("--unserved-line"),
});

// Plot's own styling: transparent background, theme text colour, tooltip surface.
NEM.style = (t) =>
  `background: transparent; color: ${t.text}; font-size: 12px; font-family: Inter, system-ui, sans-serif; --plot-background: ${t.surface}; overflow: visible;`;

const charts = [];

// Register a chart: draw(el, tokens) must return a DOM node. Redrawn on resize and theme change.
NEM.chart = (id, draw) => {
  const el = document.getElementById(id);
  if (!el) return;
  const render = () => {
    const width = Math.max(280, Math.floor(el.clientWidth));
    if (el._width === width && el._dark === NEM.isDark() && el.firstChild) return;
    el._width = width;
    el._dark = NEM.isDark();
    el.replaceChildren(draw(width, NEM.tokens()));
  };
  charts.push(render);
  render();
  let timer;
  new ResizeObserver(() => { clearTimeout(timer); timer = setTimeout(render, 120); }).observe(el);
};

NEM.redrawAll = () => charts.forEach((r) => r());

window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", NEM.redrawAll);

document.addEventListener("DOMContentLoaded", () => {
  const btn = document.querySelector(".theme-toggle");
  if (!btn) return;
  const label = () => { btn.textContent = NEM.isDark() ? "Light mode" : "Dark mode"; };
  label();
  btn.addEventListener("click", () => {
    const next = NEM.isDark() ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch (e) { /* storage unavailable */ }
    label();
    NEM.redrawAll();
  });
});

// A "Show data" table under a chart: columns = [[key, heading, format?], ...].
NEM.table = (id, rows, columns) => {
  const host = document.getElementById(id);
  if (!host) return;
  const details = document.createElement("details");
  details.className = "data";
  details.innerHTML = "<summary>Show data</summary>";
  const wrap = document.createElement("div");
  wrap.className = "scroll";
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const [, heading, fmt] of columns) {
    const th = document.createElement("th");
    th.textContent = heading;
    if (fmt) th.className = "num";
    head.appendChild(th);
  }
  const body = table.createTBody();
  for (const r of rows) {
    const tr = body.insertRow();
    for (const [key, , fmt] of columns) {
      const td = tr.insertCell();
      const v = typeof key === "function" ? key(r) : r[key];
      td.textContent = fmt ? fmt(v) : v;
      if (fmt) td.className = "num";
    }
  }
  wrap.appendChild(table);
  details.appendChild(wrap);
  host.appendChild(details);
};

NEM.fmt = {
  n: (digits) => (v) => (v == null || Number.isNaN(v) ? "–" : v.toLocaleString("en-AU", { minimumFractionDigits: digits, maximumFractionDigits: digits })),
  sig: (v) => (v === 0 ? "0" : v.toLocaleString("en-AU", { maximumSignificantDigits: 2 })),
};

NEM.load = (path) => fetch(path).then((r) => {
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
});
