# Reproducing the results

From `projects/price-spike-forecast/`:

```bash
uv sync --extra dev
```

```bash
uv run nemspike fetch-prices
```

```bash
uv run nemspike fetch-weather
```

```bash
uv run nemspike backtest --models baselines,lgbm_asinh,lgbm_none
```

The forecast-driven battery needs forecasts at every dispatch horizon (30 minutes to 4 hours in
30-minute steps, `forecast.dispatch_horizons_minutes` in the config):

```bash
uv run nemspike backtest --models baselines,lgbm_asinh --horizons dispatch
```

```bash
uv run nemspike battery --degradation-costs 0,10,20,40,60
```

```bash
uv run nemspike battery-forecast
```

(Defaults reproduce the headline: learned expected price, offer-curve execution.)

```bash
uv run nemspike train-final --models lgbm_asinh
```

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

```bash
uv run pytest
```

```bash
uv run ruff check .
```

## Saved results

- `reports/metrics/<stage>/`: metric tables for every model (pooled and per fold), as CSV.
- `results/predictions/dev/`: compact out-of-sample predictions of the default model
  (`lgbm_asinh`) for every development-fold origin, written by
  `uv run nemspike snapshot-predictions`. Only the 30-minute and 4-hour horizons are committed so
  far, so forecast metrics at those horizons can be recomputed without re-training.
- `uv run nemspike battery-forecast` reads the full predictions under `artefacts/` if present and
  otherwise these snapshots, for all eight dispatch horizons. Until the six intermediate
  snapshots are committed it therefore needs the two `backtest` commands above; it also always
  needs the AEMO prices (`fetch-prices`), which are not committed.
- `battery_summary_forecast_deg40.csv` includes the bootstrap 95 % intervals quoted above:
  `capture_vs_perfect_ci_*` and the `net_vs_naive_time_of_day*` columns (total, share of days
  ahead and median daily gap against the naive schedule).
