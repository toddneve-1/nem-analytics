// Charts for the market and reliability model page.

const CASE_ORDER = [
  "coal-workbook_gas-unconstrained",
  "coal-workbook_gas-tight",
  "coal-early_gas-unconstrained",
  "coal-early_gas-tight",
];
// Same case colours as the README figures.
const caseColour = (t) => ({
  "coal-workbook_gas-unconstrained": t.s1,
  "coal-workbook_gas-tight": t.s2,
  "coal-early_gas-unconstrained": t.s3,
  "coal-early_gas-tight": t.s4,
});
const REGION_ORDER = ["NSW1", "SA1", "VIC1", "QLD1", "TAS1"];
const REGION_NAME = { QLD1: "Queensland", NSW1: "New South Wales", VIC1: "Victoria", SA1: "South Australia", TAS1: "Tasmania" };

const ZERO = 3e-8; // where zero EUE is drawn on the log axis
const pct = (v) => (v === 0 ? "0" : `${v.toLocaleString("en-AU", { maximumSignificantDigits: 2 })} %`);

NEM.load("data/market-model.json").then((data) => {
  // 1. EUE by region and case: dot plot on a log scale, with zero drawn in its own lane.
  NEM.chart("eue-chart", (width, t) => {
    const colour = caseColour(t);
    const rows = data.eue.map((d) => ({
      ...d,
      x: d.eue_pct > 0 ? d.eue_pct : ZERO,
      y: REGION_ORDER.indexOf(d.region) + (CASE_ORDER.indexOf(d.case) - 1.5) * 0.17,
    }));
    return Plot.plot({
      width,
      height: 350,
      marginLeft: 120,
      marginBottom: 46,
      marginRight: 20,
      style: NEM.style(t),
      x: {
        type: "log",
        domain: [1.6e-8, 1],
        ticks: [ZERO, 1e-6, 1e-4, 1e-2, 1],
        tickFormat: (d) => (d === ZERO ? "0" : d.toLocaleString("en-AU", { maximumFractionDigits: 6 })),
        label: "Expected unserved energy, % of regional energy (log scale) →",
        labelAnchor: "center",
        labelOffset: 38,
        grid: true,
      },
      y: {
        domain: [-0.6, REGION_ORDER.length - 0.4],
        reverse: true,
        ticks: REGION_ORDER.map((_, i) => i),
        tickFormat: (i) => REGION_NAME[REGION_ORDER[i]],
        tickSize: 0,
        label: null,
      },
      marks: [
        Plot.rectX([0], { x1: 1.6e-8, x2: 1.2e-7, y1: -0.6, y2: REGION_ORDER.length - 0.4, fill: t.grid, fillOpacity: 0.5 }),
        Plot.ruleX([data.standard_pct], { stroke: t.bad, strokeWidth: 1.5, strokeDasharray: "5,4" }),
        Plot.text([data.standard_pct], { x: (d) => d, y: -0.6, text: () => "Reliability standard 0.002 %", dy: -6, dx: 4, textAnchor: "start", fill: t.bad, fontSize: 12, fontWeight: 600 }),
        Plot.dot(rows, {
          x: "x",
          y: "y",
          r: 5.5,
          fill: (d) => colour[d.case],
          stroke: t.surface,
          strokeWidth: 1.5,
          channels: { Case: "case_label", Region: (d) => REGION_NAME[d.region], EUE: (d) => pct(d.eue_pct), "Runs with unserved energy": (d) => `${d.draws_with_unserved} of 26` },
          tip: { format: { x: false, y: false } },
        }),
      ],
    });
  });
  NEM.table(
    "eue-table",
    [...data.eue].sort((a, b) => CASE_ORDER.indexOf(a.case) - CASE_ORDER.indexOf(b.case) || REGION_ORDER.indexOf(a.region) - REGION_ORDER.indexOf(b.region)),
    [["case_label", "Case"], [(d) => REGION_NAME[d.region], "Region"], ["eue_pct", "EUE (%)", NEM.fmt.sig], ["draws_with_unserved", "Runs with unserved energy (of 26)", (v) => String(v)]],
  );

  // 2. Weather years: unserved energy against the worst 3-day residual demand.
  const drivers = data.drivers.flatMap((d) => [
    { year: d.reference_year, x: d.worst_3day_residual_gw, ends: d.worst_3day_ends, case: "coal-early_gas-unconstrained", label: "Early coal exit, gas unconstrained", y: d["unserved_gwh_coal-early_gas-unconstrained"] },
    { year: d.reference_year, x: d.worst_3day_residual_gw, ends: d.worst_3day_ends, case: "coal-early_gas-tight", label: "Early coal exit, winter gas limited", y: d["unserved_gwh_coal-early_gas-tight"] },
  ]);
  NEM.chart("drivers-chart", (width, t) => {
    const colour = caseColour(t);
    const tight = drivers.filter((d) => d.case === "coal-early_gas-tight" && d.y >= 5);
    return Plot.plot({
      width,
      height: 360,
      marginLeft: 48,
      style: NEM.style(t),
      marginBottom: 46,
      x: { label: "Worst 3-day average of southern demand minus wind and solar, May–August (GW) →", grid: true, nice: true, labelAnchor: "center", labelOffset: 38 },
      y: { label: "↑ Unserved energy, NEM (GWh)", grid: true, nice: true },
      marks: [
        Plot.ruleY([0], { stroke: t.text2, strokeOpacity: 0.4 }),
        Plot.dot(drivers, {
          x: "x",
          y: "y",
          r: 6,
          fill: (d) => colour[d.case],
          stroke: t.surface,
          strokeWidth: 1.5,
          channels: { "Weather year": (d) => String(d.year), Case: "label", "Unserved (GWh)": (d) => NEM.fmt.n(1)(d.y), "Worst 3 days (GW)": (d) => NEM.fmt.n(1)(d.x), "Ending": (d) => d.ends.slice(0, 10) },
          tip: { format: { x: false, y: false } },
        }),
        Plot.text(tight, { x: "x", y: "y", text: (d) => String(d.year), dy: -12, fill: t.text2, fontSize: 11 }),
      ],
    });
  });
  NEM.table("drivers-table", data.drivers, [
    ["reference_year", "Weather year"],
    ["worst_3day_residual_gw", "Worst 3-day residual demand (GW)", NEM.fmt.n(1)],
    ["worst_week_wind_cf", "Worst-week wind capacity factor", NEM.fmt.n(2)],
    ["winter_wind_cf", "Winter wind capacity factor", NEM.fmt.n(2)],
    ["unserved_gwh_coal-early_gas-unconstrained", "Unserved, early exit (GWh)", NEM.fmt.n(1)],
    ["unserved_gwh_coal-early_gas-tight", "Unserved, early exit + gas limit (GWh)", NEM.fmt.n(1)],
  ]);

  // 3. The 2018 shortfall, hour by hour.
  const parse = d3.timeParse("%Y-%m-%dT%H:%M");
  const event = data.event.map((d) => ({ ...d, t: parse(d.time) }));
  const SERIES = [
    ["demand", "Demand", "ink"],
    ["hydro_storage", "Hydro and storage", "s3"],
    ["coal", "Coal", "coal"],
    ["gas", "Gas", "s2"],
    ["wind", "Wind", "s1"],
    ["solar", "Solar", "s4"],
  ];
  const fmtTime = d3.timeFormat("%a %-d %b, %H:%M");
  NEM.chart("event-chart", (width, t) => {
    const tip = (d) => [fmtTime(d.t), ...SERIES.map(([k, name]) => `${name}: ${d[k].toFixed(1)} GW`), `From Queensland: ${d.from_qld.toFixed(2)} GW`, `Unserved: ${d.unserved.toFixed(1)} GW`].join("\n");
    return Plot.plot({
      width,
      height: 380,
      marginLeft: 40,
      style: NEM.style(t),
      x: { type: "time", label: null, ticks: width < 600 ? 5 : 10, tickFormat: d3.timeFormat("%-d %b") },
      y: { label: "↑ GW (NSW + VIC + SA + TAS); hydro and storage below 0 = charging or pumping", grid: true, domain: [Math.floor(Math.min(0, d3.min(event, (d) => d.hydro_storage)) / 2) * 2, 28] },
      marks: [
        Plot.ruleY([0], { stroke: t.text2, strokeOpacity: 0.5 }),
        Plot.areaY(event, { x: "t", y: "unserved", fill: t.unserved, curve: "step" }),
        ...SERIES.map(([k, , c]) => Plot.lineY(event, { x: "t", y: k, stroke: t[c], strokeWidth: k === "demand" ? 2.2 : 1.8 })),
        Plot.ruleX(event, Plot.pointerX({ x: "t", stroke: t.text2, strokeOpacity: 0.6 })),
        Plot.tip(event, Plot.pointerX({ x: "t", y: "demand", title: tip, anchor: "top-left", frameAnchor: "top" })),
      ],
    });
  });
  NEM.chart("storage-chart", (width, t) => {
    const LEVELS = [["tasmania_pct", "Tasmanian hydro", "s1"], ["snowy_pct", "Snowy (NSW side)", "s3"], ["battery_pct", "Batteries (all regions)", "ink"]];
    return Plot.plot({
      width,
      height: 170,
      marginLeft: 40,
      style: NEM.style(t),
      x: { type: "time", label: null, ticks: width < 600 ? 5 : 10, tickFormat: d3.timeFormat("%-d %b") },
      y: { label: "↑ Storage level (%)", domain: [0, 100], grid: true, ticks: [0, 50, 100] },
      marks: [
        ...LEVELS.map(([k, , c]) => Plot.lineY(event, { x: "t", y: k, stroke: t[c], strokeWidth: 1.8 })),
        Plot.ruleX(event, Plot.pointerX({ x: "t", stroke: t.text2, strokeOpacity: 0.6 })),
        Plot.tip(event, Plot.pointerX({ x: "t", y: "battery_pct", title: (d) => [fmtTime(d.t), ...LEVELS.map(([k, name]) => `${name}: ${d[k].toFixed(0)} %`)].join("\n") })),
      ],
    });
  });
  NEM.table("event-table", event, [
    [(d) => fmtTime(d.t), "Hour (AEST)"],
    ...SERIES.map(([k, name]) => [k, `${name} (GW)`, NEM.fmt.n(2)]),
    ["from_qld", "From Queensland (GW)", NEM.fmt.n(2)],
    ["unserved", "Unserved (GW)", NEM.fmt.n(2)],
    ["battery_pct", "Batteries (%)", NEM.fmt.n(0)],
  ]);

  // 4. Gas: the busiest winter day in every run, without a gas limit.
  const gasCases = ["coal-workbook_gas-unconstrained", "coal-early_gas-unconstrained"];
  const gasRuns = data.runs.filter((d) => gasCases.includes(d.case));
  NEM.chart("gas-chart", (width, t) => {
    const colour = caseColour(t);
    const rows = gasRuns.map((d) => ({
      ...d,
      y: gasCases.indexOf(d.case) + (((d.reference_year * 7 + d.sample * 3 + (d.poe === "POE10" ? 1 : 0)) % 13) / 13 - 0.5) * 0.5,
    }));
    return Plot.plot({
      width,
      height: 240,
      marginLeft: 150,
      marginRight: 20,
      style: NEM.style(t),
      marginBottom: 46,
      x: { label: "Busiest winter day: gas burnt by southern power stations (TJ/day) →", domain: [0, 1800], grid: true, labelAnchor: "center", labelOffset: 38 },
      y: { domain: [-0.6, 1.6], reverse: true, ticks: [0, 1], tickFormat: (i) => ["Workbook coal", "Early coal exit"][i], tickSize: 0, label: null },
      marks: [
        Plot.ruleX([588], { stroke: t.bad, strokeWidth: 1.5, strokeDasharray: "5,4" }),
        Plot.text([588], { x: (d) => d, y: -0.6, text: () => "Least left for power stations on a cold day (GSOO): 588 TJ", dy: -6, dx: 4, textAnchor: "start", fill: t.bad, fontSize: 12, fontWeight: 600 }),
        Plot.dot(rows, {
          x: "gas_max_winter_tj",
          y: "y",
          r: 4.5,
          fill: (d) => colour[d.case],
          fillOpacity: 0.85,
          stroke: t.surface,
          strokeWidth: 1,
          channels: { Case: "case_label", "Weather year": (d) => String(d.reference_year), Demand: (d) => d.poe.replace("POE", "POE "), "Outage draw": "sample", "Busiest day (TJ)": (d) => NEM.fmt.n(0)(d.gas_max_winter_tj), "Year's gas (PJ)": (d) => NEM.fmt.n(1)(d.gas_total_pj) },
          tip: { format: { x: false, y: false } },
        }),
      ],
    });
  });
  NEM.table("gas-table", gasRuns, [
    ["case_label", "Case"], ["reference_year", "Weather year"], ["poe", "Demand"], ["sample", "Outage draw"],
    ["gas_max_winter_tj", "Busiest winter day (TJ)", NEM.fmt.n(0)], ["gas_total_pj", "Gas in the year (PJ)", NEM.fmt.n(1)],
  ]);
}).catch((err) => {
  document.querySelectorAll(".plot").forEach((el) => { el.textContent = `Chart data could not be loaded (${err.message}).`; });
});
