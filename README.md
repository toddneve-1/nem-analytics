# NEM analytics

Projects on Australia's National Electricity Market (NEM), built with public data from AEMO and
open-source tools. Each project is self-contained, with its own README, tests and design notes.

**Project site, findings first with interactive charts:
<https://toddneve-1.github.io/nem-analytics/>**

| Project | What it does | Status |
|---|---|---|
| [Price spike forecasting and battery dispatch](projects/price-spike-forecast/) | Probabilistic 5-minute price forecasts for Victoria (LightGBM quantiles and a spike classifier) and a battery that bids on them; walk-forward evaluation with bootstrap intervals | Development results complete; final holdout pending |
| [NEM market and reliability model](projects/market-model/) | Five-region hourly PyPSA model built from AEMO's ISP inputs: Monte Carlo outages, expected unserved energy against the reliability standard, and a southern winter gas constraint; coal timing x gas scenario study for FY2028-29 over 13 weather years, and why some years are worse | v0.4 |

## Running the projects

The repository is a [uv](https://docs.astral.sh/uv/) workspace (one lock file, one environment
per project), and each project has its own CI workflow. Each project's README links to its
reproduction steps.

## Data

Data is never committed. Each project downloads what it needs from the original public sources
and records the source, licence and attribution in its own README.
