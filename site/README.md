# Project site

The GitHub Pages site at <https://toddneve-1.github.io/nem-analytics/>: a landing page and a
findings-first page for each project, with interactive charts.

* `static/`: hand-written HTML, CSS and JavaScript. Charts use
  [Observable Plot](https://observablehq.com/plot/) (pinned versions from jsDelivr).
* `build.py`: reads committed results only (no models are run), writes the chart data as JSON,
  fills the headline numbers (`{{name}}` placeholders) into the HTML and copies everything to
  `_site/` (not committed).
* `.github/workflows/pages.yml` builds and deploys on every push that changes the site or the
  results. One-off setting: Settings > Pages > Source: GitHub Actions.

Build and view locally:

```bash
uv run --no-project --with pandas --with pyarrow python site/build.py
```

```bash
python -m http.server 8000 --directory site/_site
```

## House style

* **Findings first.** Each page opens with the question, a one-sentence answer and 3–4 headline
  numbers; then the key chart, numbered findings, supporting charts, method, limitations and
  links to the code.
* **Every chart is interactive:** hover tooltips (a crosshair on time series), a legend for two
  or more series, a "Show data" table. Titles state the takeaway; captions give units and source.
* **One y-axis per chart**, thin marks, recessive grid; reference lines (the reliability
  standard, the gas available) labelled directly.
* **Colours are CSS tokens** with a selected dark mode (follows the OS; the toggle wins both ways).
  Case colours are the same as in the README figures: blue, orange, aqua, yellow, in that fixed
  order.
* **Type:** Inter, 17 px body, tabular numerals; prose at most about 720 px wide, charts up to
  960 px; 16 px side gutters on phones, no horizontal scrolling.
* Australian English; no number on the site that is not in the committed results or the READMEs.
