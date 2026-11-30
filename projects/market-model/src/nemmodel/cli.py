"""Command line: fetch traces, build versioned inputs, run the scenario study, draw figures."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

from nemmodel.inputs import ModelYear, write_inputs

app = typer.Typer(no_args_is_help=True, add_completion=False)
ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "data" / "raw" / "traces" / "isp_2024"
WORKBOOK_URL = "https://data.openisp.au/archive/workbooks/7.5.xlsx"


@app.command()
def fetch_traces() -> None:
    """Download the 2024 ISP example traces (reference year 2018, about 0.3 GB) from openISP."""
    from isp_trace_parser.remote import fetch_trace_data

    fetch_trace_data("example", "isp_2024", str(ROOT / "data" / "raw" / "traces"), "processed")


@app.command()
def fetch_weather(
    first: int = 2011, last: int = 2023, keep_raw: bool = False, overwrite: bool = False
) -> None:
    """Download weather reference years from openISP and keep hourly series in inputs/weather/.

    About 1.7 GB is downloaded per year and deleted after extraction (unless --keep-raw)."""
    import pandas as pd
    import yaml

    from nemmodel.weather import fetch_year

    cfg = yaml.safe_load((ROOT / "config" / "assumptions.yaml").read_text())
    units_file = ROOT / cfg["inputs"] / "units.csv"
    units = pd.read_csv(units_file)
    out = ROOT / "inputs" / "weather"
    for ref in range(first, last + 1):
        if (out / f"reference_year={ref}").exists() and not overwrite:
            typer.echo(f"{ref}: already present")
            continue
        fetch_year(ref, units, str(units_file.relative_to(ROOT)),
                   ModelYear(cfg["financial_year_end"]), ROOT / "data" / "raw" / "traces_tmp",
                   out, keep_raw)  # fmt: skip
        typer.echo(f"{ref}: done")


@app.command()
def build_inputs(
    workbook: Path,
    label: str = typer.Option(..., help='Folder name under inputs/, e.g. "final-2026-isp"'),
    year: int = 2029,
    scenario: str = "Step Change",
    source_url: str = WORKBOOK_URL,
) -> None:
    """Parse an IASR workbook into versioned input tables under ``inputs/<label>-v<version>``."""
    from isp_workbook_parser import Parser

    version = Parser(str(workbook)).workbook_version
    out = ROOT / "inputs" / f"{label}-v{version}"
    m = write_inputs(workbook, out, ModelYear(year), scenario, source_url)
    typer.echo(f"wrote {m['units']} units to {out}")


@app.command()
def study(
    samples: int = 0,
    workers: int = 3,
    max_minutes: float = typer.Option(0, help="Stop starting new runs after this; rerun to resume"),
    out: Path = ROOT / "results",
) -> None:
    """Run the 2 x 2 study (coal timing x winter gas) over every weather year, with Monte Carlo
    outages. Resumable: finished runs are saved as they complete and skipped on the next call."""
    from nemmodel.study import run_study

    logging.disable(logging.WARNING)
    eue = run_study(ROOT, out, samples or None, workers, max_minutes or None)
    if eue is not None:
        typer.echo(eue.to_string(index=False))


@app.command()
def figures(results: Path = ROOT / "results") -> None:
    """Draw the README figures from saved results."""
    from nemmodel.figures import draw_all

    draw_all(ROOT, results)


@app.command()
def diagnose(
    case: str = "coal-early_gas-tight",
    years: Annotated[
        list[int] | None, typer.Option(help="Weather years to re-run hourly (default: worst)")
    ] = None,
    poe: str = "POE50",
    results: Path = ROOT / "results",
) -> None:
    """Why some weather years are worse: weather measures for every year against unserved
    energy, and an hourly re-run of the worst outage draw in the chosen years."""
    import pandas as pd

    from nemmodel.diagnostics import (
        hourly_detail,
        shortfall_events,
        unserved_by_year,
        weather_drivers,  # fmt: off
    )
    from nemmodel.figures import drivers_chart, event_chart
    from nemmodel.study import Case, load_config, load_data, tight_gas_cap

    logging.disable(logging.WARNING)
    cfg = load_config(ROOT / "config" / "assumptions.yaml")
    data = load_data(ROOT, cfg)
    runs = pd.read_csv(results / "runs.csv")
    drivers = weather_drivers(data, cfg)
    for c in runs["case"].unique():
        drivers[f"unserved_gwh_{c}"] = unserved_by_year(runs, c)
    out = results / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    drivers.to_csv(out / "weather_drivers.csv")
    figs = ROOT / "docs" / "figures"
    drivers_chart(drivers, figs / "unserved_by_weather_year.png")
    typer.echo(drivers.round(3).to_string())

    coal, gas = case.removeprefix("coal-").split("_gas-")
    years = years or [int(drivers[f"unserved_gwh_{case}"].idxmax())]
    cap = tight_gas_cap(ROOT, cfg, data, out) if gas == "tight" else None
    total = runs.filter(like="unserved_mwh_").sum(axis=1)
    for y in years:
        mine = (runs["case"] == case) & (runs["poe"] == poe) & (runs["reference_year"] == y)
        sample = int(runs.loc[total[mine].idxmax(), "sample"])
        hourly = hourly_detail(data, cfg, Case(coal, gas), poe, y, sample, cap)
        stem = f"{case}_{poe}_{y}_s{sample}"
        hourly.to_parquet(out / f"hourly_{stem}.parquet")
        events = shortfall_events(hourly)
        events.to_csv(out / f"events_{stem}.csv", index=False)
        typer.echo(f"\n{stem}\n{events.head(10).to_string(index=False)}")
        if len(events):
            e = events.iloc[0]
            start = e["start"].floor("D") - pd.Timedelta(days=4)
            end = e["end"].ceil("D") + pd.Timedelta(days=3)
            event_chart(hourly, start, end,
                        f"Largest shortfall, {y} weather ({poe[:3]} {poe[3:]} %, outage draw "
                        f"{sample}): {e['unserved_gwh']:.0f} GWh over {e['hours']} hours",
                        figs / f"shortfall_{y}.png")  # fmt: off


if __name__ == "__main__":
    app()
