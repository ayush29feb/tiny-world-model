// Log-log charts of loss against compute for the compute notes, in the page's own
// style: plain SVG, colours from the page's CSS variables (so dark mode follows), the
// page's fonts, a cost axis on top, and a hover crosshair. The site's lossplot.js is
// the model; this one adds a log x-axis, fits, reference lines and marked points.
(() => {
  const NS = "http://www.w3.org/2000/svg";
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };
  const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  const pow10 = (e) => "10" + String(e).split("").map((c) => SUP[c]).join("");
  const sci = (v) => {
    const e = Math.floor(Math.log10(v)), m = v / 10 ** e;
    return (m >= 9.95 ? "1" : m.toFixed(1).replace(/\.0$/, "")) + "×" + pow10(m >= 9.95 ? e + 1 : e);
  };
  const fmtLoss = (v) => (v >= 1 ? v.toFixed(2) : v >= 0.1 ? v.toFixed(3) : v.toFixed(4));
  const fmtTick = (v) => String(+v.toPrecision(2));
  const fmtUsd = (d) => (d >= 1000 ? "$" + Math.round(d).toLocaleString("en-US")
    : d >= 10 ? "$" + Math.round(d) : d >= 1 ? "$" + d.toFixed(1).replace(/\.0$/, "")
    : d >= 0.1 ? "$" + d.toFixed(2).replace(/0$/, "") : "$" + d.toPrecision(1));
  const GROUP = {
    styles: "--series-1", ref: "--series-2", jungle: "--series-3", classic: "--series-4",
    sheet: "--series-5", random: "--muted", velocity: "--muted", dino: "--series-1",
    explorer: "--series-2", w128: "--seq-1", w256: "--seq-2", w512: "--seq-3", w768: "--seq-4",
  };
  const colourOf = (s) => css(s.color || GROUP[s.group] || "--ink-2");

  function yTicks(lo, hi) {
    const decades = Math.log10(hi) - Math.log10(lo);
    const mults = decades > 1.6 ? [1] : decades > 0.9 ? [1, 3] : [1, 2, 5];
    const out = [];
    for (let d = Math.floor(Math.log10(lo)); d <= Math.ceil(Math.log10(hi)); d++) {
      for (const m of mults) {
        const v = m * 10 ** d;
        if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
      }
    }
    return out;
  }

  /**
   * opts: {title, sub, series: [{name, group|color, points: [[flops, loss]], width?, dash?,
   *   fit?: {points, alpha}, label?, hover?}], legend: [{name, group|color, dash?}],
   *   xMin, xMax, yMin, yMax, refs?: [{y, label}], dots?: [{x, y, group, label}],
   *   extra?: [{name, points, dash, color}] (lines without hover), height?, label, usd}
   */
  function draw(box, opts) {
    box.innerHTML = "";
    if (opts.title) { const h = document.createElement("h4"); h.textContent = opts.title; box.appendChild(h); }
    if (opts.sub) { const p = document.createElement("p"); p.className = "sub"; p.textContent = opts.sub; box.appendChild(p); }
    if (opts.legend && opts.legend.length) {
      const lg = document.createElement("div"); lg.className = "legend";
      for (const l of opts.legend) {
        const c = colourOf(l);
        const mark = l.dash
          ? `<i style="background:none;border-top:2px dashed ${c};height:0;width:14px;border-radius:0"></i>`
          : l.line ? `<i style="background:none;border-top:2px dotted ${c};height:0;width:14px;border-radius:0"></i>`
          : `<i style="background:${c}"></i>`;
        lg.insertAdjacentHTML("beforeend", `<span>${mark}${l.name}</span>`);
      }
      box.appendChild(lg);
    }
    const W = opts.width || 760, H = opts.height || 300, L = W < 600 ? 46 : 56, R = opts.right ?? 24, T = 30, B = 46;
    const usd = opts.usd;
    const lx0 = Math.log10(opts.xMin), lx1 = Math.log10(opts.xMax);
    const ly0 = Math.log10(opts.yMin), ly1 = Math.log10(opts.yMax);
    const xs = (x) => L + (Math.log10(x) - lx0) / (lx1 - lx0) * (W - L - R);
    const ys = (y) => T + (1 - (Math.log10(y) - ly0) / (ly1 - ly0)) * (H - T - B);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || opts.title || "" }, box);
    const clipId = "c" + Math.random().toString(36).slice(2);
    el("rect", { x: L, y: T, width: W - L - R, height: H - T - B }, el("clipPath", { id: clipId }, el("defs", {}, svg)));

    // Grid and axes: recessive.
    for (const v of yTicks(opts.yMin, opts.yMax)) {
      el("line", { x1: L, x2: W - R, y1: ys(v), y2: ys(v), stroke: css("--grid"), "stroke-width": 1 }, svg);
      el("text", { x: L - 8, y: ys(v) + 4, "font-size": 11, "text-anchor": "end", fill: css("--muted"),
        "font-family": "IBM Plex Mono, monospace" }, svg).textContent = fmtTick(v);
    }
    // Decades; on a short axis also 2, 3 and 5 times them, so there is always a scale.
    const mults = lx1 - lx0 < 1.3 ? [1, 2, 3, 5] : [1];
    for (let e = Math.floor(lx0); e <= Math.ceil(lx1); e++) {
      for (const m of mults) {
        const v = m * 10 ** e;
        if (v < opts.xMin * 0.999 || v > opts.xMax * 1.001) continue;
        const x = xs(v);
        el("line", { x1: x, x2: x, y1: T, y2: H - B, stroke: css("--grid"), "stroke-width": 1 }, svg);
        el("text", { x, y: H - B + 17, "font-size": 11, "text-anchor": "middle", fill: css("--muted") }, svg)
          .textContent = (m > 1 ? m + "×" : "") + pow10(e);
      }
    }
    el("text", { x: L + (W - L - R) / 2, y: H - 4, "font-size": 11, "text-anchor": "middle", fill: css("--ink-2") }, svg)
      .textContent = opts.xTitle || "training FLOPs";
    el("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: css("--muted"), "stroke-width": 1 }, svg);
    if (usd) {
      for (const d of [0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]) {
        const f = d / usd;
        if (f < opts.xMin * 0.999 || f > opts.xMax * 1.001) continue;
        const x = xs(f);
        el("line", { x1: x, x2: x, y1: T - 4, y2: T, stroke: css("--muted"), "stroke-width": 1 }, svg);
        el("text", { x, y: T - 9, "font-size": 11, "text-anchor": "middle", fill: css("--ink-2"),
          "font-family": "IBM Plex Mono, monospace" }, svg).textContent = fmtUsd(d);
      }
      el("line", { x1: L, x2: W - R, y1: T, y2: T, stroke: css("--rule"), "stroke-width": 1 }, svg);
    }

    const plot = el("g", { "clip-path": `url(#${clipId})` }, svg);
    const path = (pts) => pts.filter((p) => p[1] > 0).map(([x, y]) => `${xs(x).toFixed(1)},${ys(y).toFixed(1)}`).join(" ");
    for (const r of opts.refs || []) {
      el("line", { x1: L, x2: W - R, y1: ys(r.y), y2: ys(r.y), stroke: r.group ? colourOf(r) : css("--ink-2"),
        "stroke-width": 1.5, "stroke-dasharray": "5 4" }, plot);
      el("text", { x: L + 6, y: ys(r.y) + 15, "font-size": 11, fill: css("--ink-2") }, svg).textContent = r.label;
    }
    for (const s of opts.series) {
      if (!s.fit) continue;
      el("polyline", { points: path(s.fit.points), fill: "none", stroke: colourOf(s), "stroke-width": 1.5,
        "stroke-dasharray": "1.5 4", "stroke-linecap": "round", opacity: 0.95 }, plot);
    }
    for (const x of opts.extra || []) {
      el("polyline", { points: path(x.points), fill: "none", stroke: css(x.color || "--ink"), "stroke-width": 1.5,
        "stroke-dasharray": x.dash || "6 4", opacity: 0.8 }, plot);
    }
    const lines = opts.series.map((s) => {
      el("polyline", { points: path(s.points), fill: "none", stroke: colourOf(s), "stroke-width": s.width || 2,
        "stroke-linejoin": "round", "stroke-linecap": "round", ...(s.dash ? { "stroke-dasharray": s.dash } : {}) }, plot);
      return s.points.filter((p) => p[1] > 0);
    });
    for (const d of opts.dots || []) {
      el("circle", { cx: xs(d.x), cy: ys(d.y), r: 5.5, fill: colourOf(d), stroke: css("--surface"), "stroke-width": 2 }, svg);
      if (d.label) {
        el("text", { x: xs(d.x), y: ys(d.y) + (d.below ? 20 : -11), "font-size": 11, "text-anchor": "middle",
          fill: css("--ink"), "font-family": "IBM Plex Mono, monospace" }, svg).textContent = d.label;
      }
    }
    // Direct labels at line ends, for the few series that ask for one.
    const ends = opts.series.map((s, i) => ({ s, pts: lines[i] })).filter((o) => o.s.label)
      .map((o) => ({ ...o, x: xs(o.pts[o.pts.length - 1][0]), y: ys(o.pts[o.pts.length - 1][1]) }))
      .sort((a, b) => a.y - b.y);
    for (let k = 1; k < ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 14);
    for (const e of ends) {
      el("text", { x: e.x + 7, y: e.y + 4, "font-size": 11, fill: css("--ink-2") }, svg).textContent = e.s.label;
    }

    // Hover: crosshair, and the loss of every series that has a point near the pointer.
    const tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true; box.appendChild(tip);
    const cross = el("line", { y1: T, y2: H - B, stroke: css("--ink-2"), "stroke-width": 1, visibility: "hidden" }, svg);
    const marks = opts.series.map((s) => el("circle", { r: 4, fill: colourOf(s), stroke: css("--surface"), "stroke-width": 2, visibility: "hidden" }, svg));
    const hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (ev) => {
      const r = svg.getBoundingClientRect();
      const px = (ev.clientX - r.left) / r.width * W, py = (ev.clientY - r.top) / r.height * H;
      const x = 10 ** (lx0 + (px - L) / (W - L - R) * (lx1 - lx0));
      const rows = [];
      lines.forEach((pts, i) => {
        marks[i].setAttribute("visibility", "hidden");
        if (opts.series[i].hover === false || !pts.length) return;
        const p = pts.reduce((b, q) => (Math.abs(xs(q[0]) - px) < Math.abs(xs(b[0]) - px) ? q : b), pts[0]);
        if (Math.abs(xs(p[0]) - px) > 14) return;
        rows.push({ i, p, d: Math.abs(ys(p[1]) - py) });
      });
      rows.sort((a, b) => a.d - b.d);
      const shown = rows.slice(0, 6);
      if (!shown.length) { tip.hidden = true; cross.setAttribute("visibility", "hidden"); return; }
      for (const { i, p } of shown) {
        marks[i].setAttribute("cx", xs(p[0])); marks[i].setAttribute("cy", ys(p[1])); marks[i].setAttribute("visibility", "visible");
      }
      cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
      const head = `${sci(x)} FLOPs${usd ? " · " + fmtUsd(x * usd) : ""}`;
      const body = shown.sort((a, b) => a.p[1] - b.p[1])
        .map(({ i, p }) => `${opts.series[i].name}: <b>${fmtLoss(p[1])}</b>`);
      const more = rows.length > shown.length ? [`+${rows.length - shown.length} more`] : [];
      tip.innerHTML = [head, ...body, ...more].join("<br>"); tip.hidden = false;
      const br = box.getBoundingClientRect();
      tip.style.left = Math.min(Math.max(ev.clientX - br.left, 140), br.width - 140) + "px";
      tip.style.top = (ev.clientY - br.top) + "px";
    });
    hit.addEventListener("mouseleave", () => {
      tip.hidden = true; cross.setAttribute("visibility", "hidden");
      marks.forEach((m) => m.setAttribute("visibility", "hidden"));
    });
  }

  const charts = [];
  window.scaleChart = (box, opts) => {
    const c = charts.find((c) => c[0] === box);
    if (c) c[1] = opts; else charts.push([box, opts]);
    draw(box, opts);
  };
  const redrawAll = () => charts.forEach(([b, o]) => draw(b, o));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawAll);
  new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
})();
