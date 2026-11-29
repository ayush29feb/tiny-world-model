// Loss curves for the site: log-scale line charts with a legend, end labels and a
// hover crosshair. Plain SVG, no library. Colours come from the page's CSS variables
// (--series-1, --series-2, --grid, --muted, --ink, --ink-2, --surface, --rule), so a
// chart follows the page into dark mode; charts redraw when the scheme changes.
(() => {
  const NS = "http://www.w3.org/2000/svg";
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };
  const fmtNum = (v) => (v >= 1 ? v.toFixed(2) : v >= 0.1 ? v.toFixed(3) : v.toFixed(4));
  const fmtStep = (s) => (s >= 1000 ? (s / 1000).toFixed(s % 1000 ? 1 : 0) + "k" : String(s));

  function ticksLog(lo, hi) {
    const out = [];
    for (let d = Math.floor(Math.log10(lo)); d <= Math.ceil(Math.log10(hi)); d++) {
      for (const m of [1, 2, 5]) {
        const v = m * 10 ** d;
        if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
      }
    }
    return out;
  }

  /**
   * box: element. opts: {title, sub, series: [{name, color: "--series-1", points: [[x, y]],
   * dash?}], xFmt?, xTicks?, xMin?, xMax?, yMin?, yMax?, markers?: [{x, label, row?}],
   * refs?: [{y, label, below?}], height?, label (aria)}
   */
  function draw(box, opts) {
    box.innerHTML = "";
    if (opts.title) { const h = document.createElement("h4"); h.textContent = opts.title; box.appendChild(h); }
    if (opts.sub) { const p = document.createElement("p"); p.className = "sub"; p.textContent = opts.sub; box.appendChild(p); }
    if (opts.series.length > 1) {
      const lg = document.createElement("div"); lg.className = "legend";
      for (const s of opts.series) {
        lg.insertAdjacentHTML("beforeend", `<span><i style="background:var(${s.color})"></i>${s.name}</span>`);
      }
      box.appendChild(lg);
    }
    const W = 640, H = opts.height || 260, L = 54, R = 92, T = 12, B = 30;
    const xFmt = opts.xFmt || fmtStep;
    const all = opts.series.flatMap((s) => s.points);
    const xMin = opts.xMin ?? Math.min(...all.map((p) => p[0]));
    const xMax = opts.xMax ?? Math.max(...all.map((p) => p[0]));
    const yMin = opts.yMin ?? Math.min(...all.map((p) => p[1])) * 0.85;
    const yMax = opts.yMax ?? Math.max(...all.map((p) => p[1])) * 1.15;
    const xs = (x) => L + ((x - xMin) / (xMax - xMin)) * (W - L - R);
    const ys = (y) => T + (1 - (Math.log10(y) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * (H - T - B);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || opts.title || "" }, box);

    for (const v of ticksLog(yMin, yMax)) {
      el("line", { x1: L, x2: W - R, y1: ys(v), y2: ys(v), stroke: css("--grid"), "stroke-width": 1 }, svg);
      el("text", { x: L - 8, y: ys(v) + 4, "font-size": 11, "text-anchor": "end", fill: css("--muted") }, svg).textContent = v;
    }
    const xt = opts.xTicks || (() => {
      const span = xMax - xMin, raw = span / 6, mag = 10 ** Math.floor(Math.log10(raw));
      const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
      const out = [];
      for (let x = Math.ceil(xMin / step) * step; x <= xMax + 1e-9; x += step) out.push(x);
      return out;
    })();
    for (const x of xt) {
      el("text", { x: xs(x), y: H - 10, "font-size": 11, "text-anchor": "middle", fill: css("--muted") }, svg).textContent = xFmt(x);
    }
    el("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: css("--muted"), "stroke-width": 1 }, svg);

    for (const m of opts.markers || []) {
      el("line", { x1: xs(m.x), x2: xs(m.x), y1: T, y2: H - B, stroke: css("--muted"), "stroke-width": 1, "stroke-dasharray": "4 4" }, svg);
      el("text", { x: xs(m.x) + 5, y: T + 11 + 14 * (m.row || 0), "font-size": 11, fill: css("--ink-2") }, svg).textContent = m.label;
    }
    for (const r of opts.refs || []) {
      el("line", { x1: L, x2: W - R, y1: ys(r.y), y2: ys(r.y), stroke: css("--ink-2"), "stroke-width": 1, "stroke-dasharray": "2 3" }, svg);
      el("text", { x: L + 6, y: r.below ? ys(r.y) + 15 : ys(r.y) - 5, "font-size": 11, fill: css("--ink-2") }, svg).textContent = r.label;
    }

    const lines = opts.series.map((s) => {
      const pts = s.points.filter((p) => p[1] > 0);
      el("polyline", {
        points: pts.map(([x, y]) => `${xs(x).toFixed(1)},${ys(y).toFixed(1)}`).join(" "),
        fill: "none", stroke: css(s.color), "stroke-width": 2, "stroke-linejoin": "round",
        ...(s.dash ? { "stroke-dasharray": s.dash } : {}),
      }, svg);
      if (s.markers) {
        for (const [x, y] of pts) el("circle", { cx: xs(x), cy: ys(y), r: 4, fill: css(s.color), stroke: css("--surface"), "stroke-width": 2 }, svg);
      }
      return pts;
    });
    // End labels, nudged apart so they never overlap.
    const ends = lines.map((pts, i) => ({ i, y: ys(pts[pts.length - 1][1]), x: xs(pts[pts.length - 1][0]) }))
      .sort((a, b) => a.y - b.y);
    for (let k = 1; k < ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 14);
    for (const e of ends) {
      const s = opts.series[e.i], last = lines[e.i][lines[e.i].length - 1];
      el("text", { x: e.x + 6, y: e.y + 4, "font-size": 11, fill: css("--ink"), "font-family": "IBM Plex Mono, monospace" }, svg)
        .textContent = fmtNum(last[1]);
    }

    // Hover: a crosshair and every series' value at the nearest logged x.
    const tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true; box.appendChild(tip);
    const cross = el("line", { y1: T, y2: H - B, stroke: css("--ink-2"), "stroke-width": 1, visibility: "hidden" }, svg);
    const dots = opts.series.map((s) => el("circle", { r: 4, fill: css(s.color), stroke: css("--surface"), "stroke-width": 2, visibility: "hidden" }, svg));
    const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
    const nearest = (pts, x) => pts.reduce((b, p) => (Math.abs(p[0] - x) < Math.abs(b[0] - x) ? p : b), pts[0]);
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect();
      const x = xMin + ((e.clientX - r.left) / r.width * W - L) / (W - L - R) * (xMax - xMin);
      const rows = [];
      let cx = null;
      lines.forEach((pts, i) => {
        const p = nearest(pts, x);
        if (Math.abs(xs(p[0]) - xs(x)) > 40) { dots[i].setAttribute("visibility", "hidden"); return; }
        cx = cx ?? xs(p[0]);
        dots[i].setAttribute("cx", xs(p[0])); dots[i].setAttribute("cy", ys(p[1])); dots[i].setAttribute("visibility", "visible");
        rows.push(`${opts.series.length > 1 ? opts.series[i].name + ": " : ""}<b>${fmtNum(p[1])}</b>`);
        if (rows.length === 1) rows.unshift(`${opts.xName || "step"} ${xFmt(p[0])}`);
      });
      if (!rows.length) { tip.hidden = true; cross.setAttribute("visibility", "hidden"); return; }
      cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
      const br = box.getBoundingClientRect();
      tip.innerHTML = rows.join("<br>"); tip.hidden = false;
      tip.style.left = Math.min(Math.max(e.clientX - br.left, 80), br.width - 80) + "px";
      tip.style.top = (e.clientY - br.top) + "px";
    });
    hit.addEventListener("mouseleave", () => {
      tip.hidden = true; cross.setAttribute("visibility", "hidden");
      dots.forEach((d) => d.setAttribute("visibility", "hidden"));
    });
  }

  const charts = [];
  window.lossChart = (box, opts) => { charts.push([box, opts]); draw(box, opts); };
  window.lossChart.redraw = (box, opts) => {
    const c = charts.find((c) => c[0] === box);
    if (c) c[1] = opts;
    draw(box, opts);
  };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => charts.forEach(([b, o]) => draw(b, o)));
})();
