// Benchmark scores over training, for the site: a line chart of the total and small
// multiples per mechanic, on linear scales (pass counts start at zero, so lossplot.js's
// log scale won't do). Plain SVG, no library; colours from the page's CSS variables
// (--series-1, --series-2, --grid, --muted, --ink, --ink-2, --surface, --rule), so the
// charts follow the page into dark mode and redraw when the scheme changes.
(() => {
  const NS = "http://www.w3.org/2000/svg";
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };
  const fmtStep = (s) => (s >= 1000 ? (s / 1000).toFixed(s % 1000 ? 1 : 0) + "k" : String(s));

  function legend(box, series) {
    if (series.length < 2) return;
    const lg = document.createElement("div"); lg.className = "legend";
    for (const s of series) {
      lg.insertAdjacentHTML("beforeend", `<span><i style="background:var(${s.color})"></i>${s.name}</span>`);
    }
    box.appendChild(lg);
  }

  function tipFor(box) {
    let tip = box.querySelector(".tip");
    if (!tip) { tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true; box.appendChild(tip); }
    return tip;
  }

  /**
   * One plot: x = training step, y = 0..yMax. series: [{name, color, points: [[x, y]]}].
   * o: {W, H, L, R, T, B, xMin, xMax, yMax, yTicks, xTicks, fmtY, endLabels, title (in-svg)}
   */
  function plot(box, svg, series, o) {
    const { W, H, L, R, T, B } = o;
    const xs = (x) => L + ((x - o.xMin) / (o.xMax - o.xMin)) * (W - L - R);
    const ys = (y) => T + (1 - y / o.yMax) * (H - T - B);
    for (const v of o.yTicks) {
      el("line", { x1: L, x2: W - R, y1: ys(v), y2: ys(v), stroke: css("--grid"), "stroke-width": 1 }, svg);
      el("text", { x: L - 6, y: ys(v) + 4, "font-size": o.font, "text-anchor": "end", fill: css("--muted") }, svg)
        .textContent = o.fmtY(v);
    }
    for (const v of o.xTicks) {
      el("text", { x: xs(v), y: H - B + o.font + 6, "font-size": o.font, "text-anchor": "middle", fill: css("--muted") }, svg)
        .textContent = fmtStep(v);
    }
    for (const m of o.markers || []) {
      el("line", { x1: xs(m.x), x2: xs(m.x), y1: T, y2: H - B, stroke: css("--rule"), "stroke-width": 1, "stroke-dasharray": "3 3" }, svg);
      if (m.label) el("text", { x: xs(m.x) + 4, y: T + 10, "font-size": o.font, fill: css("--muted") }, svg).textContent = m.label;
    }
    for (const s of series) {
      if (!s.points.length) continue;
      el("path", {
        d: s.points.map((p, i) => `${i ? "L" : "M"}${xs(p[0]).toFixed(1)},${ys(p[1]).toFixed(1)}`).join(""),
        fill: "none", stroke: css(s.color), "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round",
      }, svg);
      if (s.points.length === 1) el("circle", { cx: xs(s.points[0][0]), cy: ys(s.points[0][1]), r: 3, fill: css(s.color) }, svg);
      if (o.endLabels) {
        const p = s.points[s.points.length - 1];
        el("text", { x: xs(p[0]) + 8, y: ys(p[1]) + 4, "font-size": o.font, fill: css("--ink-2") }, svg)
          .textContent = `${s.name.split(" ")[0]} ${o.fmtY(p[1])}`;
      }
    }
    // Hover: the nearest checkpoint of any series, every series' value there.
    const dots = series.map((s) => el("circle", { r: 4, fill: css(s.color), stroke: css("--surface"), "stroke-width": 2, visibility: "hidden" }, svg));
    const hair = el("line", { y1: T, y2: H - B, stroke: css("--muted"), "stroke-width": 1, visibility: "hidden" }, svg);
    const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
    const tip = tipFor(box);
    const allX = [...new Set(series.flatMap((s) => s.points.map((p) => p[0])))].sort((a, b) => a - b);
    const move = (ev) => {
      const r = svg.getBoundingClientRect(), x = o.xMin + ((ev.clientX - r.left) / r.width * W - L) / (W - L - R) * (o.xMax - o.xMin);
      const near = allX.reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a), allX[0]);
      const rows = [`step ${fmtStep(near)}`];
      series.forEach((s, i) => {
        const p = s.points.find((q) => q[0] === near);
        dots[i].setAttribute("visibility", p ? "visible" : "hidden");
        if (p) { dots[i].setAttribute("cx", xs(p[0])); dots[i].setAttribute("cy", ys(p[1])); rows.push(`${s.name}: <b>${o.fmtTip(p[1])}</b>`); }
      });
      hair.setAttribute("x1", xs(near)); hair.setAttribute("x2", xs(near)); hair.setAttribute("visibility", "visible");
      const br = box.getBoundingClientRect();
      tip.innerHTML = rows.join("<br>"); tip.hidden = false;
      tip.style.left = `${r.left - br.left + xs(near) / W * r.width}px`;
      tip.style.top = `${r.top - br.top + T / H * r.height}px`;
    };
    const leave = () => { tip.hidden = true; hair.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); };
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerleave", leave);
  }

  /** The total: share of scenarios passed, per model. */
  function benchTotal(box, opts) {
    const render = () => {
      box.innerHTML = "";
      box.insertAdjacentHTML("beforeend", `<h4>${opts.title}</h4><p class="sub">${opts.sub}</p>`);
      legend(box, opts.series);
      const svg = el("svg", { viewBox: "0 0 640 240", role: "img", "aria-label": opts.label }, box);
      plot(box, svg, opts.series, {
        W: 640, H: 240, L: 44, R: 96, T: 12, B: 30, font: 11, xMin: opts.xMin, xMax: opts.xMax, yMax: 1,
        yTicks: [0, 0.25, 0.5, 0.75, 1], xTicks: opts.xTicks, markers: opts.markers, endLabels: true,
        fmtY: (v) => `${Math.round(v * 100)}%`, fmtTip: (v) => `${(v * 100).toFixed(0)}%`,
      });
    };
    render();
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
  }

  /** Small multiples: one plot per mechanic, all on 0..per. */
  function benchGrid(box, opts) {
    const render = () => {
      box.innerHTML = "";
      box.insertAdjacentHTML("beforeend", `<h4>${opts.title}</h4><p class="sub">${opts.sub}</p>`);
      legend(box, opts.series);
      const grid = document.createElement("div"); grid.className = "multiples"; box.appendChild(grid);
      for (const m of opts.mechanics) {
        const cell = document.createElement("div"); cell.className = "multiple"; grid.appendChild(cell);
        cell.insertAdjacentHTML("beforeend", `<div class="mname">${m}</div>`);
        const series = opts.series.map((s) => ({ ...s, points: s.points[m] || [] }));
        const svg = el("svg", { viewBox: "0 0 220 120", role: "img",
          "aria-label": `${m}: ` + series.map((s) => s.points.length ? `${s.name} ${s.points[s.points.length - 1][1]} of ${opts.per} at the last checkpoint` : "").join("; ") }, cell);
        plot(cell, svg, series, {
          W: 220, H: 120, L: 26, R: 8, T: 8, B: 20, font: 10, xMin: opts.xMin, xMax: opts.xMax, yMax: opts.per,
          yTicks: [0, opts.per / 2, opts.per], xTicks: opts.xTicks, markers: opts.markers?.map((x) => ({ x: x.x })),
          fmtY: (v) => String(v), fmtTip: (v) => `${v}/${opts.per}`,
        });
      }
    };
    render();
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
  }

  /** The same numbers as a table, for reading exactly (and without colour). */
  function benchTable(box, opts) {
    const steps = [...new Set(opts.series.flatMap((s) => Object.values(s.points).flat().map((p) => p[0])))].sort((a, b) => a - b);
    let html = `<table><thead><tr><th>Mechanic</th><th>Model</th>${steps.map((s) => `<th class="n">${fmtStep(s)}</th>`).join("")}</tr></thead><tbody>`;
    for (const m of opts.mechanics) {
      for (const s of opts.series) {
        const pts = Object.fromEntries((s.points[m] || []).map((p) => [p[0], p[1]]));
        if (!Object.keys(pts).length) continue;
        html += `<tr><td>${m}</td><td>${s.name}</td>${steps.map((x) => `<td class="n">${pts[x] ?? ""}</td>`).join("")}</tr>`;
      }
    }
    box.innerHTML = html + "</tbody></table>";
  }

  window.benchTotal = benchTotal;
  window.benchGrid = benchGrid;
  window.benchTable = benchTable;
})();
