"""README figures, drawn from saved results (``results/eue.csv`` and ``results/runs.csv``)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nemmodel.network import REGIONS

CASES = [
    "coal-workbook_gas-unconstrained",
    "coal-workbook_gas-tight",
    "coal-early_gas-unconstrained",
    "coal-early_gas-tight",
]
LABELS = {
    "coal-workbook_gas-unconstrained": "Workbook coal, gas unconstrained",
    "coal-workbook_gas-tight": "Workbook coal, winter gas limited (GSOO)",
    "coal-early_gas-unconstrained": "Early coal exit, gas unconstrained",
    "coal-early_gas-tight": "Early coal exit, winter gas limited (GSOO)",
}
COLOURS = dict(zip(CASES, ["#257de0", "#f47230", "#00b894", "#f2a600"], strict=True))
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def eue_chart(eue: pd.DataFrame, cfg: dict, path: Path) -> None:
    """EUE (% of regional energy) by region for each case, against the reliability standard."""
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    width = 0.2
    x = np.arange(len(REGIONS))
    t = eue.set_index(["case", "region"])["eue_pct"]
    floor = 1e-5  # log axis: values at or below the floor are labelled instead of drawn
    for i, case in enumerate(CASES):
        vals = np.array([t.get((case, r), np.nan) for r in REGIONS])
        xs = x + (i - 1.5) * width
        ax.bar(
            xs,
            np.where(vals > floor, vals, np.nan),
            width * 0.9,
            bottom=floor,
            color=COLOURS[case],
            label=LABELS[case],
            edgecolor="white",
            linewidth=1,
        )
        for xi, v in zip(xs, vals, strict=True):
            if not v > floor:
                label = "0" if not v > 0 else "<"  # "<": above zero but below the axis floor
                ax.text(xi, floor * 1.15, label, ha="center", va="bottom", fontsize=7, color=MUTED)
    std = cfg["reliability"]["standard_pct"]
    ax.axhline(std, color=TEXT, linewidth=1, linestyle="--")
    ax.annotate(
        f"Reliability standard {std:g} %",
        (len(REGIONS) - 0.5, std),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        color=TEXT,
        fontsize=8,
    )
    ax.set_yscale("log")
    ax.set_ylim(floor, 1)
    ax.set_xlim(-0.5, len(REGIONS) - 0.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks(x, REGIONS)
    ax.set_ylabel("Expected unserved energy (% of annual energy, log scale)", color=TEXT)
    ax.set_title("Expected unserved energy, FY2028-29", color=TEXT, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def samples_chart(runs: pd.DataFrame, path: Path) -> None:
    """NEM-wide unserved energy in each outage sample, by case and demand POE."""
    runs = runs.assign(total=runs[[f"unserved_mwh_{r}" for r in REGIONS]].sum(axis=1) / 1000)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    rng = np.random.default_rng(0)
    for i, case in enumerate(CASES):
        for poe, marker, dx in (("POE50", "o", -0.15), ("POE10", "^", 0.15)):
            v = runs.loc[(runs["case"] == case) & (runs["poe"] == poe), "total"]
            jitter = rng.uniform(-0.06, 0.06, len(v))
            ax.scatter(i + dx + jitter, v, s=28, marker=marker, color=COLOURS[case],
                       edgecolor="white", linewidth=1,
                       label=f"{poe[:3]} {poe[3:]} %" if i == 0 else None)  # fmt: off
    ax.set_xticks(range(len(CASES)), [LABELS[c].replace(", ", ",\n") for c in CASES], fontsize=8)
    ax.set_ylabel("Unserved energy, NEM (GWh)", color=TEXT)
    ax.set_title("Unserved energy in each run (circles 50 % POE, triangles 10 % POE)",
                 color=TEXT, loc="left", fontsize=11)  # fmt: off
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_all(root: Path, results: Path) -> None:
    import yaml

    cfg = yaml.safe_load((root / "config" / "assumptions.yaml").read_text())
    out = root / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    eue_chart(pd.read_csv(results / "eue.csv"), cfg, out / "eue_by_region.png")
    samples_chart(pd.read_csv(results / "runs.csv"), out / "unserved_by_sample.png")


STORAGE_NAMES = {
    "level_TAS1 tasmania hydro": "Tasmanian hydro",
    "level_NSW1 snowy hydro": "Snowy (NSW side)",
    "level_VIC1 snowy hydro": "Snowy (VIC side)",
    "battery_level": "Batteries (all regions)",
}


def drivers_chart(drivers: pd.DataFrame, path: Path) -> None:
    """Unserved energy by weather year against the worst 3-day southern residual demand."""
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    x = drivers["worst_3day_residual_gw"]
    for case in ("coal-early_gas-unconstrained", "coal-early_gas-tight"):
        y = drivers[f"unserved_gwh_{case}"]
        ax.scatter(x, y, s=46, color=COLOURS[case], edgecolor="white", linewidth=1.5,
                   label=LABELS[case], zorder=3)  # fmt: off
    tight = drivers["unserved_gwh_coal-early_gas-tight"]
    # Label the years with unserved energy; put a label on the left when a neighbour sits just
    # to the right, so labels don't overlap.
    pts = sorted(zip(x, tight, drivers.index, strict=True))
    for i, (xi, yi, year) in enumerate(pts):
        if yi < 5:
            continue
        crowded = any(0 < xj - xi < 0.2 and abs(yj - yi) < 15 for xj, yj, _ in pts[i + 1 :])
        ax.annotate(str(year), (xi, yi), xytext=(-5 if crowded else 5, 4),
                    textcoords="offset points", ha="right" if crowded else "left",
                    fontsize=7, color=MUTED)  # fmt: off
    ax.set_xlabel("Worst 3-day average of southern demand minus wind and solar, May-August (GW)",
                  color=TEXT)  # fmt: off
    ax.set_ylabel("Unserved energy, NEM (GWh)", color=TEXT)
    ax.set_title("Unserved energy by weather year: the worst few days matter, not the average",
                 color=TEXT, loc="left", fontsize=11)  # fmt: off
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def event_chart(hourly: pd.DataFrame, start, end, title: str, path: Path) -> None:
    """Southern supply and demand through a shortfall, with storage levels below."""
    h = hourly.loc[start:end]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.2), dpi=200, sharex=True,
                                      gridspec_kw={"height_ratios": [2.2, 1]})  # fmt: off
    gw = h / 1000
    unserved = gw.filter(like="unserved_").sum(axis=1)
    lines = [
        ("demand_mw", "Demand", TEXT, "-"),
        ("coal_mw", "Coal", "#7a7a7a", "-"),
        ("gas_mw", "Gas", COLOURS["coal-workbook_gas-tight"], "-"),
        ("wind_mw", "Wind", COLOURS["coal-workbook_gas-unconstrained"], "-"),
        ("solar_mw", "Solar", COLOURS["coal-early_gas-tight"], "-"),
        ("hydro_storage_mw", "Hydro and storage", COLOURS["coal-early_gas-unconstrained"], "-"),
    ]
    for col, label, colour, style in lines:
        top.plot(gw.index, gw[col], color=colour, linewidth=1.6, linestyle=style, label=label)
    top.fill_between(gw.index, 0, unserved, color="#d63b3b", alpha=0.35, linewidth=0,
                     label="Unserved energy")  # fmt: off
    top.set_ylabel("GW, NSW + VIC + SA + TAS", color=TEXT)
    top.set_title(title, color=TEXT, loc="left", fontsize=11)
    top.legend(frameon=False, fontsize=7, ncol=4, loc="upper left")
    top.set_ylim(bottom=0)
    _style(top)
    levels = [c for c in h.columns if c.startswith("level_")] + ["battery_level"]
    palette = [COLOURS["coal-workbook_gas-unconstrained"], COLOURS["coal-early_gas-unconstrained"],
               COLOURS["coal-early_gas-tight"], MUTED]  # fmt: off
    for col, colour in zip(levels, palette, strict=False):
        name = STORAGE_NAMES.get(col, col.removeprefix("level_"))
        bottom.plot(h.index, h[col] * 100, color=colour, linewidth=1.6, label=name)
    bottom.set_ylabel("Storage level (%)", color=TEXT)
    bottom.set_ylim(0, 100)
    bottom.legend(frameon=False, fontsize=7, ncol=4, loc="upper left")
    _style(bottom)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
