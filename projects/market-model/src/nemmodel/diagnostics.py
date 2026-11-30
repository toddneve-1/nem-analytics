"""Why some weather years are worse than others.

Two parts:

* ``weather_drivers``: per weather year, measures of how hard the weather is for the southern
  regions (NSW, VIC, SA, TAS) in May-August, computed from the inputs alone: average and
  worst-week wind, and the worst stretch of *residual demand* (demand minus wind and solar
  output, at the study fleet's capacities). Residual demand is what coal, gas, hydro, storage
  and imports from Queensland must cover.
* ``hourly_detail``: re-runs one year and keeps the hourly results (unserved energy, wind and
  solar, gas output, storage levels, flow from Queensland) to show what happens in a shortfall.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nemmodel.network import GAS_GROUPS, REGIONS, SEASONAL
from nemmodel.study import Case, Data, demand_for, dispatch, fleet

SOUTH = ["NSW1", "VIC1", "SA1", "TAS1"]
WINTER = [5, 6, 7, 8]


def _vre_mw(data: Data, units: pd.DataFrame, reference_year: int, groups: list[str]) -> pd.Series:
    """Southern wind and/or solar output available (MW) at the fleet's capacities."""
    cf = data.weather[reference_year][1]
    cap = units.groupby(["region", "group"])["capacity_mw"].sum()
    return sum(cf[f"{r}_{g}"] * cap.get((r, g), 0.0) for r in SOUTH for g in groups)


def weather_drivers(data: Data, cfg: dict, coal: str = "early") -> pd.DataFrame:
    """One row per weather year: southern winter (May-August) weather measures."""
    units = fleet(data.units, coal, cfg)
    wind_cap = units.loc[units["group"].eq("wind") & units["region"].isin(SOUTH), "capacity_mw"]
    inflow = data.hydro_inflows
    rows = {}
    for y in data.reference_years:
        dem = demand_for(data, "POE50", y)[SOUTH].sum(axis=1)
        wind = _vre_mw(data, units, y, ["wind"])
        resid = dem - _vre_mw(data, units, y, ["wind", "solar"])
        w = dem.index.month.isin(WINTER)
        worst3 = resid.rolling(72).mean()[w]
        tas = inflow[(inflow["scheme"] == "tasmania") & (inflow["reference_year"] == y)]
        rows[y] = {
            "winter_wind_cf": float(wind[w].mean() / wind_cap.sum()),
            "worst_week_wind_cf": float(wind.rolling(168).mean()[w].min() / wind_cap.sum()),
            "worst_3day_residual_gw": float(worst3.max() / 1000),
            "worst_3day_ends": worst3.idxmax(),
            "worst_week_residual_gw": float(resid.rolling(168).mean()[w].max() / 1000),
            "winter_peak_demand_gw": float(dem[w].max() / 1000),
            "tasmanian_inflow_twh": float(tas["inflow"].sum() / 1000),
        }
    out = pd.DataFrame(rows).T
    out.index.name = "reference_year"
    return out


def unserved_by_year(runs: pd.DataFrame, case: str) -> pd.Series:
    """NEM-wide unserved energy (GWh) by weather year: POE-weighted mean over outage draws."""
    r = runs[runs["case"] == case]
    total = r[[f"unserved_mwh_{x}" for x in REGIONS]].sum(axis=1) / 1000
    by = total.groupby([r["reference_year"], r["poe"]]).mean().unstack()
    return 0.304 * by["POE10"] + 0.696 * by["POE50"]


def hourly_detail(
    data: Data,
    cfg: dict,
    case: Case,
    poe: str,
    reference_year: int,
    sample: int | None,
    gas_cap,
) -> pd.DataFrame:
    """Hourly results of one run, southern regions summed unless named by region."""
    n = dispatch(data, cfg, case, poe, reference_year, sample, gas_cap)
    p = n.generators_t.p
    g = n.generators
    south = g["bus"].isin(SOUTH)
    out = pd.DataFrame(index=n.snapshots)
    out["demand_mw"] = n.loads_t.p_set[[f"{r} load" for r in SOUTH]].sum(axis=1)
    for carrier in ["wind", "solar", "coal"]:
        out[f"{carrier}_mw"] = p.loc[:, south & g["carrier"].eq(carrier)].sum(axis=1)
    out["gas_mw"] = p.loc[:, south & g["carrier"].isin(GAS_GROUPS)].sum(axis=1)
    for r in REGIONS:
        out[f"unserved_{r}_mw"] = p[f"{r} unserved"]
    su = n.storage_units
    sp = n.storage_units_t.p
    out["hydro_storage_mw"] = sp.loc[:, su["bus"].isin(SOUTH)].sum(axis=1)
    soc = n.storage_units_t.state_of_charge
    for name in su.index[su["carrier"] == SEASONAL]:
        out[f"level_{name}"] = soc[name] / (su.at[name, "p_nom"] * su.at[name, "max_hours"])
    batt = su.index[su["carrier"] == "battery"]
    cap = (su.loc[batt, "p_nom"] * su.loc[batt, "max_hours"]).sum()
    out["battery_level"] = soc[batt].sum(axis=1) / cap if cap else np.nan
    links = n.links
    qld = links.index[(links["bus0"] == "QLD1") | (links["bus1"] == "QLD1")]
    sign = np.where(links.loc[qld, "bus0"] == "QLD1", 1.0, -1.0)
    out["from_qld_mw"] = (n.links_t.p0[qld] * sign).sum(axis=1)
    return out


def shortfall_events(hourly: pd.DataFrame, gap_hours: int = 6) -> pd.DataFrame:
    """Contiguous stretches of unserved energy (gaps shorter than ``gap_hours`` joined)."""
    uns = hourly.filter(like="unserved_").sum(axis=1)
    hit = uns[uns > 1e-3]
    if hit.empty:
        return pd.DataFrame(columns=["start", "end", "hours", "unserved_gwh", "peak_mw"])
    new = hit.index.to_series().diff() > pd.Timedelta(hours=gap_hours)
    event = new.cumsum()
    rows = []
    for _, idx in hit.groupby(event).groups.items():
        rows.append(
            {
                "start": idx[0],
                "end": idx[-1],
                "hours": len(idx),
                "unserved_gwh": float(uns[idx].sum() / 1000),
                "peak_mw": float(uns[idx].max()),
            }
        )
    return pd.DataFrame(rows).sort_values("unserved_gwh", ascending=False)
