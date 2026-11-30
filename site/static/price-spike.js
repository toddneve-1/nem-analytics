// Charts for the price forecasting and battery page.

NEM.load("data/price-spike.json").then((data) => {
  const hours = (m) => m / 60;

  // 1. Forecast skill by horizon: two panels, one measure each (no dual axis).
  const panel = (id, modelKey, baseKey, label, fmt) => NEM.chart(id, (width, t) => {
    const rows = data.horizon.flatMap((d) => [
      { h: hours(d.horizon_min), v: d[modelKey], who: "LightGBM" },
      { h: hours(d.horizon_min), v: d[baseKey], who: "Best baseline" },
    ]);
    const colour = { LightGBM: t.s1, "Best baseline": t.s2 };
    const last = rows.filter((d) => d.h === hours(d3.max(data.horizon, (x) => x.horizon_min)));
    return Plot.plot({
      width,
      height: 260,
      marginLeft: 44,
      marginRight: 92,
      style: NEM.style(t),
      marginBottom: 46,
      x: { label: "Forecast horizon (hours) →", domain: [0, 4], ticks: [0, 1, 2, 3, 4], tickFormat: (d) => String(d), labelAnchor: "center", labelOffset: 38 },
      y: { label, grid: true, zero: true, nice: true },
      marks: [
        Plot.lineY(rows, { x: "h", y: "v", z: "who", stroke: (d) => colour[d.who], strokeWidth: 2 }),
        Plot.dot(rows, { x: "h", y: "v", fill: (d) => colour[d.who], r: 3.5, stroke: t.surface, strokeWidth: 1 }),
        Plot.text(last, { x: "h", y: "v", text: "who", dx: 8, textAnchor: "start", fill: t.text2, fontSize: 11 }),
        Plot.tip(rows, Plot.pointer({ x: "h", y: "v", title: (d) => `${d.who}, ${d.h * 60} min ahead\n${fmt(d.v)}` })),
      ],
    });
  });
  panel("mae-chart", "model_mae", "baseline_mae", "↑ Typical error, MAE ($/MWh)", (v) => `MAE $${v.toFixed(2)}/MWh`);
  panel("prauc-chart", "model_pr_auc", "baseline_pr_auc", "↑ Spike alarm quality (PR-AUC)", (v) => `PR-AUC ${v.toFixed(3)}`);
  NEM.table("horizon-table", data.horizon, [
    ["horizon_min", "Horizon (min)"],
    ["model_mae", "LightGBM MAE", NEM.fmt.n(2)],
    ["baseline_mae", "Best baseline MAE", NEM.fmt.n(2)],
    ["model_pr_auc", "LightGBM PR-AUC", NEM.fmt.n(3)],
    ["baseline_pr_auc", "Best baseline PR-AUC", NEM.fmt.n(3)],
  ]);

  // 2. Battery: cumulative net revenue by strategy.
  const parse = d3.timeParse("%Y-%m-%d");
  const rows = data.battery.map((d) => ({ ...d, t: parse(d.nem_day) }));
  const ORDER = ["perfect_foresight", "curve_learned", "naive_time_of_day"];
  const byDay = d3.rollup(rows, (v) => Object.fromEntries(v.map((d) => [d.strategy, d])), (d) => d.nem_day);
  const days = [...byDay.entries()].map(([day, s]) => ({ t: parse(day), ...s })).sort((a, b) => a.t - b.t);
  const fmtDay = d3.timeFormat("%a %-d %b %Y");
  NEM.chart("battery-chart", (width, t) => {
    const colour = { perfect_foresight: t.ink, curve_learned: t.s1, naive_time_of_day: t.s2 };
    const end = days[days.length - 1];
    const ends = ORDER.map((k) => end[k]);
    return Plot.plot({
      width,
      height: 360,
      marginLeft: 44,
      marginRight: width < 600 ? 20 : 150,
      style: NEM.style(t),
      x: { type: "time", label: null },
      y: { label: "↑ Cumulative net revenue ($ million)", grid: true },
      marks: [
        Plot.ruleY([0], { stroke: t.text2, strokeOpacity: 0.4 }),
        Plot.lineY(rows, { x: "t", y: "cumulative_m", z: "strategy", stroke: (d) => colour[d.strategy], strokeWidth: 2, strokeDasharray: (d) => (d.strategy === "perfect_foresight" ? "5,4" : null) }),
        width < 600 ? null : Plot.text(ends, { x: "t", y: "cumulative_m", text: (d) => `${d.strategy_label.replace(" (offer curve)", "")} $${d.cumulative_m.toFixed(1)}m`, dx: 8, textAnchor: "start", fill: t.text2, fontSize: 11 }),
        Plot.ruleX(days, Plot.pointerX({ x: "t", stroke: t.text2, strokeOpacity: 0.6 })),
        Plot.tip(days, Plot.pointerX({
          x: "t",
          y: (d) => d.perfect_foresight.cumulative_m,
          title: (d) => [fmtDay(d.t), ...ORDER.map((k) => `${d[k].strategy_label}: $${d[k].cumulative_m.toFixed(2)}m to date ($${d[k].net_k.toFixed(1)}k that day)`)].join("\n"),
        })),
      ],
    });
  });
  NEM.table("battery-table", days, [
    [(d) => d3.timeFormat("%Y-%m-%d")(d.t), "Day"],
    ...ORDER.map((k) => [(d) => d[k].net_k, `${rows.find((r) => r.strategy === k).strategy_label}, net ($k)`, NEM.fmt.n(1)]),
  ]);
}).catch((err) => {
  document.querySelectorAll(".plot").forEach((el) => { el.textContent = `Chart data could not be loaded (${err.message}).`; });
});
