"""Build the GitHub Pages site from committed results.

Reads only files committed in the repository (no models are run), writes compact JSON for the
interactive charts, fills the headline numbers into the HTML templates and copies everything to
``site/_site``. Run from the repository root:

    uv run --no-project --with pandas --with pyarrow python site/build.py
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "site" / "static"
OUT = ROOT / "site" / "_site"
MM = ROOT / "projects" / "market-model"
PS = ROOT / "projects" / "price-spike-forecast"

REGIONS = ["QLD1", "NSW1", "VIC1", "SA1", "TAS1"]
POE_WEIGHTS = {"POE10": 0.304, "POE50": 0.696}
CASES = {
    "coal-workbook_gas-unconstrained": "Workbook coal, gas unconstrained",
    "coal-workbook_gas-tight": "Workbook coal, winter gas limited",
    "coal-early_gas-unconstrained": "Early coal exit, gas unconstrained",
    "coal-early_gas-tight": "Early coal exit, winter gas limited",
}
EVENT = MM / "results" / "diagnostics" / "hourly_coal-early_gas-tight_POE50_2018_s1.parquet"
EVENT_WINDOW = ("2029-06-22", "2029-07-01 23:00")
STRATEGIES = {
    "perfect_foresight": "Perfect foresight",
    "curve_learned": "Forecast-driven (offer curve)",
    "naive_time_of_day": "Naive daily schedule",
}


def _round(df: pd.DataFrame, digits: int = 4) -> list[dict]:
    return json.loads(df.round(digits).to_json(orient="records", date_format="iso"))


def market_model() -> tuple[dict, dict]:
    eue = pd.read_csv(MM / "results" / "eue.csv")
    eue["case_label"] = eue["case"].map(CASES)
    runs = pd.read_csv(MM / "results" / "runs.csv")
    runs["unserved_gwh"] = runs[[f"unserved_mwh_{r}" for r in REGIONS]].sum(axis=1) / 1000
    runs["case_label"] = runs["case"].map(CASES)
    drivers = pd.read_csv(MM / "results" / "diagnostics" / "weather_drivers.csv")

    h = pd.read_parquet(EVENT).loc[EVENT_WINDOW[0] : EVENT_WINDOW[1]]
    gw = h / 1000
    event = pd.DataFrame(
        {
            "time": h.index.strftime("%Y-%m-%dT%H:%M"),
            "demand": gw["demand_mw"],
            "coal": gw["coal_mw"],
            "gas": gw["gas_mw"],
            "wind": gw["wind_mw"],
            "solar": gw["solar_mw"],
            "hydro_storage": gw["hydro_storage_mw"],
            "from_qld": gw["from_qld_mw"],
            "unserved": gw.filter(like="unserved_").sum(axis=1),
            "tasmania_pct": h["level_TAS1 tasmania hydro"] * 100,
            "snowy_pct": h["level_NSW1 snowy hydro"] * 100,
            "battery_pct": h["battery_level"] * 100,
        }
    )
    events = pd.read_csv(
        EVENT.with_name(EVENT.name.replace("hourly_", "events_")).with_suffix(".csv")
    )
    top = events.iloc[0]

    def eue_of(case: str, region: str) -> float:
        return float(eue.set_index(["case", "region"]).loc[(case, region), "eue_pct"])

    by_case = runs.groupby("case")
    data = {
        "eue": _round(eue[["case", "case_label", "region", "eue_pct", "draws_with_unserved"]], 9),
        "runs": _round(
            runs[
                [
                    "case",
                    "case_label",
                    "poe",
                    "reference_year",
                    "sample",
                    "unserved_gwh",
                    "gas_total_pj",
                    "gas_max_winter_tj",
                ]
            ],
            2,
        ),
        "drivers": _round(drivers, 3),
        "event": _round(event, 3),
        "standard_pct": 0.002,
    }
    stats = {
        "mm_nsw_tight": f"{eue_of('coal-early_gas-tight', 'NSW1'):.3f}",
        "mm_sa_tight": f"{eue_of('coal-early_gas-tight', 'SA1'):.2f}",
        "mm_sa_tight_x": f"{eue_of('coal-early_gas-tight', 'SA1') / 0.002:.0f}",
        "mm_nsw_early": f"{eue_of('coal-early_gas-unconstrained', 'NSW1'):.4f}",
        "mm_gas_base_pj": f"{by_case.gas_total_pj.mean()['coal-workbook_gas-unconstrained']:.1f}",
        "mm_gas_early_pj": f"{by_case.gas_total_pj.mean()['coal-early_gas-unconstrained']:.0f}",
        "mm_gas_day_early": f"{by_case.gas_max_winter_tj.mean()['coal-early_gas-unconstrained']:,.0f}",
        "mm_event_gwh": f"{top['unserved_gwh']:.0f}",
        "mm_event_hours": f"{int(top['hours'])}",
        "mm_runs": f"{len(runs)}",
    }
    return data, stats


def price_spike() -> tuple[dict, dict]:
    metrics = PS / "reports" / "metrics" / "dev"
    rows = []
    for path in sorted(metrics.glob("h*_summary.csv")):
        if not re.fullmatch(r"h\d+_summary", path.stem):
            continue
        s = pd.read_csv(path, index_col=0)
        if "lgbm_asinh" not in s.index:
            continue
        base = s.drop(index=[i for i in s.index if i.startswith("lgbm")])
        rows.append(
            {
                "horizon_min": int(path.stem.split("_")[0][1:]),
                "model_mae": s.loc["lgbm_asinh", "mae"],
                "baseline_mae": base["mae"].min(),
                "model_pr_auc": s.loc["lgbm_asinh", "spike_pr_auc"],
                "baseline_pr_auc": base["spike_pr_auc"].max(),
            }
        )
    horizon = pd.DataFrame(rows).sort_values("horizon_min")

    daily = pd.read_csv(metrics / "battery_daily_curve_deg40.csv")
    daily = daily[daily["strategy"].isin(STRATEGIES)].copy()
    daily["strategy_label"] = daily["strategy"].map(STRATEGIES)
    daily = daily.sort_values(["strategy", "nem_day"])
    daily["cumulative_m"] = daily.groupby("strategy")["net_revenue"].cumsum() / 1e6
    daily["net_k"] = daily["net_revenue"] / 1e3
    summary = pd.read_csv(metrics / "battery_summary_curve_deg40.csv", index_col=0)

    h240 = horizon.set_index("horizon_min").loc[240]
    curve = summary.loc["curve_learned"]
    data = {
        "horizon": _round(horizon, 4),
        "battery": _round(
            daily[["strategy", "strategy_label", "nem_day", "net_k", "cumulative_m"]], 3
        ),
    }
    stats = {
        "ps_mae_gain_4h": f"{(1 - h240.model_mae / h240.baseline_mae) * 100:.0f}",
        "ps_capture": f"{curve.capture_vs_perfect * 100:.0f}",
        "ps_capture_naive": f"{summary.loc['naive_time_of_day', 'capture_vs_perfect'] * 100:.0f}",
        "ps_ahead_m": f"{curve.net_vs_naive_time_of_day / 1e6:.1f}",
        "ps_days_ahead": f"{curve.net_vs_naive_time_of_day_share_days_ahead * 100:.0f}",
        "ps_days": f"{int(curve.days)}",
    }
    return data, stats


def build() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(STATIC, OUT)
    (OUT / "data").mkdir()
    (OUT / "img").mkdir(exist_ok=True)
    for src in [PS / "reports" / "figures" / "price_distribution.png"]:
        shutil.copy(src, OUT / "img" / src.name)

    mm, mm_stats = market_model()
    ps, ps_stats = price_spike()
    (OUT / "data" / "market-model.json").write_text(json.dumps(mm, separators=(",", ":")))
    (OUT / "data" / "price-spike.json").write_text(json.dumps(ps, separators=(",", ":")))

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    stats = {
        **mm_stats,
        **ps_stats,
        "built": datetime.now(UTC).strftime("%-d %B %Y"),
        "commit": commit,
    }
    for page in OUT.glob("*.html"):
        text = page.read_text()
        missing = set(re.findall(r"\{\{(\w+)\}\}", text)) - stats.keys()
        if missing:
            raise KeyError(f"{page.name}: no value for {sorted(missing)}")
        page.write_text(re.sub(r"\{\{(\w+)\}\}", lambda m: stats[m.group(1)], text))
    print(f"built {OUT} ({commit})")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    build()
