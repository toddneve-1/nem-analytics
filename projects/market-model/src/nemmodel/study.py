"""The 2 x 2 scenario study: coal retirement timing x winter gas availability.

For each scenario, each demand POE level and each outage sample, the year is dispatched and the
unserved energy recorded. Expected unserved energy (EUE) for a region is the POE-weighted mean
over samples, as a percentage of the region's 50 % POE annual operational demand, and is compared
with the reliability standard (0.002 %) and the Interim Reliability Measure (0.0006 %).

Outage samples use common random numbers: sample ``s`` draws the same outages for every unit in
every scenario (retired units are simply dropped), so differences between scenarios are not
sampling noise.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nemmodel.network import REGIONS, GasConstraint, build_network, daily_southern_gas_tj, solve
from nemmodel.outages import sample_available_fraction
from nemmodel.weather import load_year

COAL_CASES = ["workbook", "early"]
GAS_CASES = ["unconstrained", "tight"]


@dataclass(frozen=True)
class Case:
    coal: str
    gas: str

    @property
    def name(self) -> str:
        return f"coal-{self.coal}_gas-{self.gas}"


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def fleet(units: pd.DataFrame, coal: str, cfg: dict) -> pd.DataFrame:
    """Units in service for a coal-timing case."""
    if coal == "workbook":
        return units
    by = cfg["coal_timing"]["early_closure_by"]
    early = (units["group"] == "coal") & (units["closure_year"] <= by)
    return units[~early]


@dataclass
class Data:
    units: pd.DataFrame
    interconnectors: pd.DataFrame
    weather: dict[int, tuple[pd.DataFrame, pd.DataFrame]]  # reference year -> (demand, vre_cf)
    hydro_inflows: pd.DataFrame | None = None

    @property
    def reference_years(self) -> list[int]:
        return sorted(self.weather)


def load_data(root: Path, cfg: dict) -> Data:
    """Inputs and the weather years listed in ``cfg['weather']`` (from ``inputs/weather``)."""
    inputs = root / cfg["inputs"]
    units = pd.read_csv(inputs / "units.csv")
    ics = pd.read_csv(inputs / "interconnectors.csv")
    out_root = root / cfg["weather"]["dir"]
    weather = {y: load_year(out_root, y) for y in cfg["weather"]["reference_years"]}
    inflows = pd.read_csv(inputs / "hydro_inflows.csv")
    return Data(units, ics, weather, inflows)


def demand_for(data: Data, poe: str, reference_year: int) -> pd.DataFrame:
    cols = [f"{r}_{poe}" for r in REGIONS]
    return data.weather[reference_year][0][cols].set_axis(REGIONS, axis=1)


def run_one(
    data: Data,
    cfg: dict,
    case: Case,
    poe: str,
    reference_year: int,
    sample: int | None,
    gas_cap: float | pd.Series | dict | None,
) -> dict:
    """Dispatch one year with one weather year and summarise it. ``sample`` None means no
    forced outages.

    Outage draws use common random numbers: draw ``sample`` of weather year ``reference_year``
    is the same in every scenario."""
    n = dispatch(data, cfg, case, poe, reference_year, sample, gas_cap)
    return summarise(n, cfg, case, poe, reference_year, sample)


def dispatch(
    data: Data,
    cfg: dict,
    case: Case,
    poe: str,
    reference_year: int,
    sample: int | None,
    gas_cap: float | pd.Series | dict | None,
):
    """The solved network for one year (see ``run_one``)."""
    units = fleet(data.units, case.coal, cfg)
    dem = demand_for(data, poe, reference_year)
    vre_cf = data.weather[reference_year][1]
    avail = None
    if sample is not None:
        rng = np.random.default_rng([cfg["reliability"]["seed"], reference_year, sample])
        avail = sample_available_fraction(data.units, len(dem), rng)  # all units: common draws
    n = build_network(units, data.interconnectors, dem, vre_cf, cfg, avail,
                      data.hydro_inflows, reference_year)  # fmt: off
    gas = None
    if case.gas == "tight":
        g = cfg["gas"]
        cap = gas_cap[reference_year] if isinstance(gas_cap, dict) else gas_cap
        gas = GasConstraint(g["southern_regions"], g["constraint_months"], cap)
    solve(n, cfg, gas)
    return n


def summarise(n, cfg: dict, case: Case, poe: str, reference_year: int, sample: int | None) -> dict:
    gen = n.generators_t.p.T.groupby(n.generators["carrier"]).sum().T.sum()
    sto = n.storage_units_t.p.clip(lower=0).T.groupby(n.storage_units["carrier"]).sum().T.sum()
    unserved = n.generators_t.p[[f"{r} unserved" for r in REGIONS]].set_axis(REGIONS, axis=1)
    gas_daily = daily_southern_gas_tj(n, cfg["gas"]["southern_regions"])
    winter = gas_daily.index.month.isin(cfg["gas"]["constraint_months"])
    return {
        "case": case.name,
        "coal": case.coal,
        "gas": case.gas,
        "poe": poe,
        "reference_year": reference_year,
        "sample": sample,
        **{f"unserved_mwh_{r}": float(unserved[r].sum()) for r in REGIONS},
        **{f"unserved_hours_{r}": int((unserved[r] > 1e-3).sum()) for r in REGIONS},
        **{f"gen_twh_{k}": float(v) / 1e6 for k, v in pd.concat([gen, sto]).items()},
        "gas_max_winter_tj": float(gas_daily[winter].max()),
        "gas_total_pj": float(gas_daily.sum()) / 1000,
        "mean_price": {r: float(v) for r, v in n.buses_t.marginal_price.mean().items()},
    }


def _task(args: tuple) -> dict:
    logging.disable(logging.WARNING)
    data, cfg, case, poe, reference_year, sample, cap = args
    return run_one(data, cfg, case, poe, reference_year, sample, cap)


def eue_table(runs: pd.DataFrame, data: Data, cfg: dict) -> pd.DataFrame:
    """EUE (MWh and % of 50 % POE annual energy) by case and region.

    Within each POE level, every (weather year, outage draw) run counts equally; the POE levels
    are then weighted. A "draw" here is one weather year with one outage history."""
    w = cfg["reliability"]["poe_weights"]
    energy = demand_for(data, "POE50", data.reference_years[0]).sum()  # same in every year
    rows = []
    for case, g in runs.groupby("case"):
        for r in REGIONS:
            by_poe = g.groupby("poe")[f"unserved_mwh_{r}"].mean()
            eue = sum(w[p] * by_poe.get(p, np.nan) for p in w)
            rows.append(
                {
                    "case": case,
                    "region": r,
                    "eue_mwh": eue,
                    "eue_pct": 100 * eue / energy[r],
                    "draws_with_unserved": int(
                        (
                            g.groupby(["reference_year", "sample"])[f"unserved_mwh_{r}"].max() > 1
                        ).sum()
                    ),
                    "draws": len(g.groupby(["reference_year", "sample"])),
                }
            )
    t = pd.DataFrame(rows)
    t["meets_standard"] = t["eue_pct"] <= cfg["reliability"]["standard_pct"]
    t["meets_interim_measure"] = t["eue_pct"] <= cfg["reliability"]["interim_measure_pct"]
    return t


def tight_gas_cap(root: Path, cfg: dict, data: Data, out_dir: Path) -> float | pd.Series:
    """Daily gas allowance for southern gas-powered generation in the tight-gas case.

    ``illustrative``: a fixed fraction of the most the unconstrained model burns on a winter day
    (workbook fleet, 10 % POE, no outages). ``gsoo``: the southern gas balance in
    ``config/gas_balance.yaml``, which needs GSOO values. Days on which other gas demand alone
    exceeds supply leave power stations nothing; they are counted, and the gas shortfall to
    other users is reported but not modelled.
    """
    g = cfg["gas"]
    if g["tight_case"] == "gsoo":
        from nemmodel.gas import daily_allowance, load_balance

        balance = load_balance(root / "config" / "gas_balance.yaml")
        infra = pd.read_csv(root / cfg["inputs"] / "gas_infrastructure.csv")
        cap, record = {}, {"method": "gsoo", "source": balance["source"], "by_weather_year": {}}
        for ref in data.reference_years:  # which days are cold depends on the weather year
            south = demand_for(data, "POE50", ref)[g["southern_regions"]].sum(axis=1)
            raw = daily_allowance(balance, infra, south, g["constraint_months"])
            record["by_weather_year"][ref] = {
                "allowance_tj_per_day_min": float(raw.min()),
                "allowance_tj_per_day_mean": float(raw.mean()),
                "days_other_demand_exceeds_supply": int((raw < 0).sum()),
                "other_users_shortfall_tj": float(-raw[raw < 0].sum()),
            }
            cap[ref] = raw.clip(lower=0)
    elif g["tight_case"] == "illustrative":
        # In a separate process, so the main process does not keep a solver's memory.
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
            ref_year = data.reference_years[0]
            args = (data, cfg, Case("workbook", "unconstrained"), "POE10", ref_year, None, None)
            ref = ex.submit(_task, args).result()
        cap = g["tight_fraction"] * ref["gas_max_winter_tj"]
        record = {"method": "illustrative",
                  "reference_max_winter_day_tj": ref["gas_max_winter_tj"],
                  "tight_fraction": g["tight_fraction"], "tight_cap_tj_per_day": cap}  # fmt: off
    else:
        raise ValueError(f"unknown gas.tight_case: {g['tight_case']}")
    (out_dir / "gas_calibration.json").write_text(json.dumps(record, indent=2, default=str))
    return cap


def _fingerprint(root: Path, cfg: dict) -> str:
    """Hash of the configuration and input files, so saved runs from another set-up are not
    mixed into a resumed study."""
    import hashlib

    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode())
    for f in [*sorted((root / cfg["inputs"]).glob("*.csv")), root / "config" / "gas_balance.yaml"]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _key(case: str, poe: str, reference_year: int, sample: int) -> str:
    return f"{case}|{poe}|{reference_year}|{sample}"


def run_study(
    root: Path,
    out_dir: Path,
    samples: int | None = None,
    workers: int = 3,
    max_minutes: float | None = None,
) -> pd.DataFrame | None:
    """The 2 x 2 study over every weather year, with ``samples`` outage draws per weather year
    and POE level.

    Resumable: each finished run is appended to ``runs_partial.jsonl`` at once, and runs already
    there (from the same configuration and inputs) are skipped. With ``max_minutes``, no new
    runs start after that time; call again to continue. Returns the EUE table once every run is
    done, otherwise None.
    """
    cfg = load_config(root / "config" / "assumptions.yaml")
    data = load_data(root, cfg)
    samples = samples or cfg["reliability"]["samples"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = _fingerprint(root, cfg)
    partial = out_dir / "runs_partial.jsonl"
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            r = json.loads(line)
            if r.get("fingerprint") == fingerprint:
                done[_key(r["case"], r["poe"], r["reference_year"], r["sample"])] = r

    cap = tight_gas_cap(root, cfg, data, out_dir)
    tasks = [
        (data, cfg, Case(c, g), poe, ref, s, cap)
        for c in COAL_CASES
        for g in GAS_CASES
        for poe in cfg["reliability"]["poe_weights"]
        for ref in data.reference_years
        for s in range(samples)
    ]
    todo = [t for t in tasks if _key(t[2].name, t[3], t[4], t[5]) not in done]
    print(f"{len(tasks)} runs: {len(done)} already done, {len(todo)} to run", flush=True)

    deadline = time.monotonic() + 60 * max_minutes if max_minutes else None
    # "spawn", not fork: the parent has already run HiGHS, and forked children can deadlock.
    # Each worker peaks at about 3 GB during the whole-year hydro plan, so three workers fit in
    # 15 GB; workers are replaced after a few runs so memory does not creep up.
    with (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=4
        ) as ex,
        partial.open("a") as f,
    ):
        pending = set()
        queue = list(todo)
        while queue or pending:
            while (
                queue and len(pending) < workers and not (deadline and time.monotonic() > deadline)
            ):
                pending.add(ex.submit(_task, queue.pop(0)))
            if not pending:
                break  # out of time: stop starting new runs
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                r = fut.result()
                r.pop("mean_price", None)
                r["fingerprint"] = fingerprint
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[_key(r["case"], r["poe"], r["reference_year"], r["sample"])] = r
                print(f"[{len(done)}/{len(tasks)}] {r['case']} {r['poe']} weather "
                      f"{r['reference_year']} sample {r['sample']}", flush=True)  # fmt: off

    if len(done) < len(tasks):
        print(f"stopped with {len(done)}/{len(tasks)} runs done; run again to continue")
        return None
    runs = pd.DataFrame(done.values()).drop(columns="fingerprint")
    runs = runs.sort_values(["case", "poe", "reference_year", "sample"])
    runs.to_csv(out_dir / "runs.csv", index=False)
    eue = eue_table(runs, data, cfg)
    eue.to_csv(out_dir / "eue.csv", index=False)
    return eue
