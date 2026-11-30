# Reproducing the study

From `projects/market-model/`:

```bash
uv sync --package nemmodel --extra dev
```

```bash
uv run nemmodel fetch-weather --first 2011 --last 2023
```

```bash
uv run nemmodel study
```

```bash
uv run nemmodel figures
```

The processed weather traces are committed, so `fetch-weather` is only needed to rebuild them
(it downloads about 1.7 GB per weather year and keeps about 2 MB).

`nemmodel study` runs 208 one-year dispatches (4 scenarios × 2 POE levels × 13 weather years ×
2 outage draws) across three processes, which takes about 5 hours (each process needs up to
about 3 GB of memory). Each finished run is saved to `results/runs_partial.jsonl`, so an
interrupted study resumes where it stopped; `--max-minutes 100` stops starting new runs after
100 minutes, for machines that limit how long a job may run. Saved runs carry a fingerprint of
the configuration and inputs, and runs from a different setup are not reused. The seed is fixed
in [`config/assumptions.yaml`](../config/assumptions.yaml), so reruns give the same results. To
rebuild the input tables from a workbook:

```bash
uv run nemmodel build-inputs path/to/workbook.xlsm --label final-2026-isp
```

Tests use synthetic data and the committed inputs; no download is needed:

```bash
uv run pytest
```

## Code layout

```
config/assumptions.yaml   modelling assumptions not in the workbook
inputs/<version>/         versioned unit and interconnector tables, with a manifest (source, hash)
src/nemmodel/
  inputs.py               IASR workbook -> unit and interconnector tables
  traces.py               ISP traces -> hourly demand and wind/solar capacity factors
  weather.py              download and reduce weather reference years
  gas.py                  southern winter gas balance (2026 GSOO)
  benchmarks.py           2026 ESOO unserved energy for comparison
  outages.py              Monte Carlo forced outages
  network.py              PyPSA network, windowed solve, gas constraint
  study.py                2 x 2 scenario study and EUE
  figures.py, cli.py
results/                  study outputs (CSV)
docs/                     design notes and figures
```
