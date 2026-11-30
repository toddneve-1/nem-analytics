# NEM market and reliability model

Interactive version of the findings: [project site](https://toddneve-1.github.io/nem-analytics/market-model.html).

A simplified five-region model of the National Electricity Market (NEM) in
[PyPSA](https://pypsa.org/), solved with the open-source [HiGHS](https://highs.dev/) solver. It
asks an ESOO-style question for **FY2028-29**: with the existing, committed and anticipated
fleet, is expected unserved energy within the reliability standard? It then asks how the answer
changes if coal retires earlier and if southern gas is tight in winter.

Inputs come from AEMO's ISP *Inputs, Assumptions and Scenarios Report* (IASR) workbook and ISP
demand, wind and solar traces. They are parsed into versioned tables committed in
[`inputs/`](inputs/).

**Status: v0.4.** Every element of the assessment is present, each in simplified form; the
simplifications are listed below. v0.3 moved to the final 2026 ISP workbook (v7.8), closed
Eraring on 30 April 2029, ran 13 weather years instead of one, and replaced the illustrative
gas cap with a southern winter gas balance built from the 2026 GSOO. v0.4 adds South
Australia's minimum synchronous generation requirement and an analysis of why some weather
years are worse than others. See
[docs/design_notes.md](docs/design_notes.md) for the reasons behind each choice, and
[docs/data_needed.md](docs/data_needed.md) for the data sources.

## Results (v0.4)

![Expected unserved energy by region and scenario](docs/figures/eue_by_region.png)

**Expected unserved energy, FY2028-29** (% of regional annual energy; standard 0.002 %). In
brackets: how many of the 26 combinations of weather year and outage draw (13 × 2) have any
unserved energy.

| Region | Workbook coal, gas unconstrained | Workbook coal, winter gas limited (GSOO) | Early coal exit, gas unconstrained | Early coal exit, winter gas limited (GSOO) |
|---|---|---|---|---|
| QLD1 | 0 (0) | 0 (0) | 0.0000002 (1) | 0.000017 (1) |
| NSW1 | 0 (0) | 0 (0) | **0.0057** (11) | **0.043** (17) |
| VIC1 | 0 (0) | 0 (0) | 0 (0) | **0.0024** (2) |
| SA1 | 0 (0) | 0 (0) | 0.0012 (3) | **0.28** (15) |
| TAS1 | 0 (0) | 0 (0) | 0 (0) | 0 (0) |

Bold: above the reliability standard. Full results: [`results/eue.csv`](results/eue.csv) and,
for every run, [`results/runs.csv`](results/runs.csv).

**Read these as optimistic.** The Tasmanian and Snowy water plan is made with full knowledge of
the year's weather and breakdowns, so the dams save water for exactly the weeks that need it.
Planning on expected conditions instead is the next change (see Assumptions).

### Findings

1. **Workbook coal: within the standard, with or without the GSOO gas limit.** No region has
   unserved energy in any of the 52 runs per scenario. With the final workbook's fleet (Eraring
   until April 2029, 5.9 GW more batteries than the draft), coal and storage carry winter and
   gas-powered generation runs little beyond South Australia's minimum requirement: the
   busiest winter day burns 240 TJ on average across runs, against at least 588 TJ/day
   available to power stations under the GSOO balance. The unconstrained busiest day exceeds
   that in only 5 of 52 runs.
2. **Early coal exit alone pushes NSW above the standard** (0.0057 %, unserved energy in 11 of
   26 weather-year and outage-draw combinations); SA is just inside it. Gas fills most of the
   gap: southern gas burn rises from 9 PJ to 133 PJ a year, and the busiest winter day to
   1,290 TJ on average (up to 1,680 TJ), above the top of the GSOO's 700–1,200 TJ/day range.
3. **The two risks compound.** Gas that is not needed with the workbook's coal becomes
   essential once coal exits early. With both, NSW reaches 0.043 % (7.5 times the early-exit
   case alone), SA 0.28 % (250 times) and VIC moves above the standard. The gas limit on its own
   does nothing; coal exit on its own is a modest breach; together they are a large one. That
   interaction is what an integrated gas–electricity assessment exists to catch.
4. **The weather year matters as much as the scenario.** In the combined case, NEM-wide
   unserved energy ranges from 0 (2016, 2021, 2023 weather) to 240 GWh (2018 weather), averaged
   over outage draws and POE levels. One weather year, as in v0.2, can miss or overstate the
   risk. The next section shows what makes a year bad.
5. **South Australia's minimum gas running barely changes reliability.** Keeping two large
   synchronous units online in SA raises southern gas burnt for power in the base case from
   1.4 to 9.1 PJ a year, but EUE moves by less than 5 % in every case except early-exit SA,
   which falls slightly. The requirement is about 20 TJ/day, small next to the busiest days.

![Unserved energy in each run](docs/figures/unserved_by_sample.png)

### Why some weather years are worse

Every weather year has the same annual demand (AEMO scales the traces), so what separates a
bad year from a mild one is timing. `nemmodel diagnose` measures each year's southern winter
(NSW, VIC, SA, TAS, May to August) from the inputs alone, then re-runs the worst year hour by
hour.

![Unserved energy by weather year against the worst 3-day residual demand](docs/figures/unserved_by_weather_year.png)

* **The worst few days decide the year, not the winter average.** Residual demand is southern
  demand minus wind and solar output: what coal, gas, hydro, storage and imports from
  Queensland must cover. Across the 13 years, unserved energy in the combined case follows the
  worst 3-day average of residual demand (rank correlation 0.75) and the worst week of wind
  (−0.60), but hardly the average winter wind (−0.08). Six years have 80–240 GWh; the other
  seven have under 15 GWh.
* **Gas fuel is what runs out.** Without the gas limit the same years have far less unserved
  energy (2011: 39 GWh, the rest under 3 GWh, 2018: none), so generating capacity is mostly
  enough; the fuel to run it is not.

![Southern supply and demand through the largest 2018 shortfall](docs/figures/shortfall_2018.png)

**The largest shortfall: late June, 2018 weather.** In one outage draw, 190 GWh goes unserved
over 52 hours from 26 to 28 June. Through those hours, on average across NSW, VIC, SA and TAS:

* demand is 21 GW and wind 1.7 GW (about 12 % of capacity), with little solar in midwinter;
* the remaining coal runs flat out at 3.6 GW;
* gas is held at about 3 GW by the GSOO daily allowance;
* hydro and storage supply 6.9 GW, and batteries are empty each evening;
* imports from Queensland sit at the 1,650 MW limit.

The shortfall falls mostly on SA (108 GWh), then NSW (58) and VIC (24); how it is shared
between neighbouring regions is arbitrary in a model that only minimises total unserved energy.
The worst events fall at the edges of the financial year, where the water plan holds Tasmania
and Snowy at their 50 % starting level; letting the plan choose that level changed this case
by 2 %, so the boundary is not the cause.

**What changed in v0.4.** The South Australian minimum synchronous generation floor
(finding 5); every other input is the same as v0.3.

**What changed from v0.2 to v0.3.** v0.2 used the draft workbook, one weather year (2018) and an
illustrative cap of 195 TJ/day. v0.3's results are lower in every stressed case:

| Change | Effect |
|---|---|
| Final workbook (v7.8) | Eraring runs until 30 April 2029 (+2.9 GW in summer and autumn), +5.9 GW of batteries, cheaper gas. Gas-powered generation in the base case falls from 9 PJ to 1.4 PJ a year |
| GSOO gas balance replaces the 195 TJ/day cap | 588–1,200 TJ/day for power stations, depending on the day, instead of 195; with workbook coal the limit rarely binds |
| 13 weather years | 2018 was one of the harder years (the worst in the combined case); averaging across years lowers EUE |

The ordering of the scenarios, and the compounding of coal and gas risk, hold in both versions.

10 % and 50 % POE demand give similar results. The 10 % POE trace differs from the 50 % trace
only at peaks, with the same annual energy, while the shortfalls here are multi-day energy
shortages in winter.

### Comparison with the 2026 ESOO

AEMO's 2026 ESOO, FY2028-29, committed and anticipated developments (from the ESOO results
workbook, parsed into [`inputs/esoo-2026/unserved_energy.csv`](inputs/esoo-2026/unserved_energy.csv)):

| Region | 2026 ESOO EUE (%) | This model, base case (%) |
|---|---|---|
| QLD1 | 0 | 0 |
| NSW1 | 0.000002 | 0 |
| VIC1 | 0.00022 | 0 |
| SA1 | 0 | 0 |
| TAS1 | 0.0000002 | 0 |

Both find every region within the standard. The ESOO's small non-zero values (largest in
Victoria, about a tenth of the standard) come from far more outage draws, long-duration
outages, intra-regional network limits and no perfect foresight; with 26 runs per POE level
this model cannot resolve risk that small. The model is consistent with the ESOO, not a
replication of it.

### Sense-check against the 2026 GSOO

| Quantity | This model | Published | Source |
|---|---|---|---|
| Gas available to southern power stations, winter 2029 1-in-2 peak day | About 590 TJ/day (the balance's minimum, cold days) | Derived from GSOO production, northern supply, storage and non-power demand | [`config/gas_balance.yaml`](config/gas_balance.yaml) |
| Busiest winter day, southern gas-powered generation, workbook coal | 240 TJ/day (mean across runs; up to 670) | 700 to 1,200 TJ/day historically (2025 GSOO) | [2025 GSOO webinar](https://www.aemo.com.au/-/media/files/gas/national_planning_and_forecasting/gsoo/2025/2025-gsoo-webinar-presentation.pdf) |
| Timing of southern peak-day gas risk | Winter 2028 and June 2029 modelled | Peak-day shortfall risk from 2029 | [2026 GSOO](https://www.aemo.com.au/-/media/files/gas/national_planning_and_forecasting/gsoo/2026/2026-gas-statement-of-opportunities.pdf) |

**The model under-runs gas.** Its base case burns far less gas for power than the NEM does
today. Dispatch is by short-run cost alone, with perfect foresight and no network limits inside
regions, so coal, storage and hydro displace gas wherever they can. v0.4 adds South Australia's
system strength requirement (9 PJ a year instead of 1.4), but in practice gas also runs for
system strength elsewhere, network support, contracts and forecast uncertainty. This is the main reason
the workbook-coal gas limit does not bind here; a model that ran gas more would find the GSOO
limit tighter.

## Method

| Element | Representation (v0.4) |
|---|---|
| Regions | QLD1, NSW1, VIC1, SA1, TAS1, one bus each |
| Interconnectors | Seven inter-regional flow paths with seasonal forward and reverse limits (notional transfer limits plus uplifts from committed network projects); no losses |
| Demand | Hourly operational demand (sent out, as modelled), Step Change scenario, 10 % and 50 % POE, for each of 13 weather reference years (2011–2023) |
| Fleet | Existing, committed and anticipated units (ESOO definition), 610 units from the final 2026 ISP workbook; closures from the workbook, with Eraring closing on 30 April 2029 (2026 GSOO) |
| Thermal | Aggregated by power station; short-run marginal cost = fuel price × heat rate + variable O&M; seasonal ratings; ramp rates from the workbook |
| Minimum running levels | Coal and combined-cycle gas: workbook minimum stable levels (coal 30–51 % of capacity) and assumed minimum up and down times (coal 12 h / 8 h, CCGT 4 h / 4 h), as a linear "share of units online" per station; checked against exact per-unit on/off decisions |
| Wind and solar | Regional capacity factors, built from each unit's own project trace where its name matches (81–100 % of capacity), otherwise the regional mean |
| Storage | Batteries by region, pumped hydro by station (Wivenhoe, Shoalhaven, Kidston), workbook power and energy |
| Hydro | Tasmania and Snowy as seasonal storage: Tasmanian monthly inflows (GWh) from the workbook for the weather year, Snowy's monthly pattern from the workbook scaled to an assumed 13 % capacity factor; storage 14,400 GWh (Tasmania) and one year's output (Snowy), starting and ending the year half full, never below 20 %. Smaller schemes: flat inflow, weekly storage |
| Dispatch | Two stages: a whole-year solve plans Tasmanian and Snowy storage; weekly windows then dispatch, with batteries and pumped hydro returning to their starting level each week |
| Outages | Monte Carlo, unit by unit: two-state Markov chains for full and partial forced outages, from workbook rates and repair times; 2 draws per weather year and POE level (26 per POE level per scenario), with the same draws in every scenario |
| System strength | South Australia: Pelican Point and Quarantine together produce at least 120 MW at all times (two large synchronous units at minimum stable level, AEMO's current requirement), reduced when breakdowns leave less available. Other regions: not modelled |
| Reliability | EUE = 0.304 × (10 % POE) + 0.696 × (50 % POE), as % of regional annual energy, against the 0.002 % standard |
| Gas | Daily cap on gas burnt by NSW, VIC, SA and TAS gas-powered generation in June to August (limited-gas cases), from the 2026 GSOO southern balance: production + northern supply + storage withdrawal − demand excluding power generation, with colder days leaving less for power stations ([sources](config/gas_balance.yaml)) |

### Scenarios (2 × 2)

| | Gas unconstrained | Tight winter gas |
|---|---|---|
| **Workbook coal closures** | Base case | Gas cap only |
| **Early coal exit** | Gladstone, Callide B, Bayswater and Vales Point B (5.7 GW) closed before the year | Both |

## Assumptions and limitations

These matter for interpreting the numbers. Most of them make the model **optimistic** about
reliability.

* **Thirteen weather years, two outage draws each.** The ESOO uses more outage draws; with
  26 runs per POE level, small EUE values carry wide sampling error. Weather years are the
  2024 ISP traces (2011–2023).
* **Perfect foresight:** inside each week for dispatch, and over the whole year for the
  Tasmanian and Snowy water plan. Real operators plan water without knowing the year's weather
  or breakdowns. The next step is to plan on expected conditions (average availability, other
  weather years) and treat the plan as a target the dispatch may depart from at a cost.
* **Unit commitment is approximate:** a linear "share of units online" per station, with
  assumed minimum up and down times and no start-up costs. On a tight week it matches exact
  per-unit decisions; on/off detail matters more for cost than for unserved energy.
* **No long-duration outages** (a unit out for months) and no intra-regional network limits.
* **Hydro storage assumptions:** Snowy's annual energy, its storage size, and the 50 %
  starting level and 20 % drought floor for both schemes are assumptions (the workbook gives
  Tasmanian inflows but not storage sizes or operating rules).
* **Gas under-runs.** Dispatch by short-run cost alone leaves gas-powered generation far below
  what the NEM burns today (see the GSOO sense-check), so gas limits bite less than they would.
  South Australia's minimum is a lower bound (two units at minimum output; directed units
  often run higher), and system strength in NSW, VIC and QLD is not modelled.
  Scenario comparisons are more reliable than absolute levels, because every scenario uses the
  same weather years and outage draws.
* **Gas balance from charts and interpolation:** several GSOO figures are read from charts
  (about ±25 TJ/day) and 2028–29 demand is interpolated between the GSOO's 2026 and 2030
  values. Storage running down over a winter, and 1-in-20 peak gas demand, are not modelled.
* **Inputs:** the final 2026 ISP workbook (v7.8, June 2026); the traces are from the 2024 ISP.
  Gladstone also closes in 2029 but no date is published in the sources used, so it runs all
  year.

## Reproduce

One command runs the full study (`uv run nemmodel study`, about 5 hours on three processes,
resumable if interrupted). Inputs are versioned and committed with their source hashes, and the
random seed is fixed, so a rerun gives the same numbers. The tests need no downloads. Steps and
code layout: [docs/reproduce.md](docs/reproduce.md).

## Related work

[ISPyPSA](https://github.com/Open-ISP/ISPyPSA) (UNSW CEEM, the openISP project) is an
open-source PyPSA model of the ISP's capacity expansion. This project uses openISP's
[`isp-workbook-parser`](https://github.com/Open-ISP/isp-workbook-parser) and
[`isp-trace-parser`](https://github.com/Open-ISP/isp-trace-parser), and its data mirror, but
addresses a different question: short-term reliability with a gas coupling, rather than
long-term investment.

## Data and attribution

Inputs are derived from AEMO's IASR workbook and ISP traces, © AEMO, used under
[AEMO's copyright permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions),
via the openISP mirror, and from AEMO's 2026 ESOO and 2026 GSOO. Processed input tables are
committed; raw traces are downloaded by `nemmodel fetch-weather` and are not committed.
