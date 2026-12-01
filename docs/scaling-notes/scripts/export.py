"""Export the compute notes' chart data: docs/scaling-notes/data.js (window.SCALING).

Every curve as (training FLOPs, loss) pairs, warm-started runs at their lineage's
cumulative compute, plus the power-law fits the page draws as dotted lines. The page
draws them itself (charts.js), in its own fonts and colours, light and dark.

Inputs, none of them in the repo (see the page's appendix for the fetch command):
artifacts/hist/<run>.json (each run's history.json from the Modal volume),
artifacts/runs/<run>/train.log (older runs' printed lines),
artifacts/bench-curves/sweep-4k-losses.json (the size sweep) and docs/assets/losses.js.

Run from the repo root: python docs/scaling-notes/scripts/export.py
"""

import json
import re
import subprocess
from pathlib import Path

import numpy as np

from tiny_world_model.dit import DiTConfig

REPO = Path.cwd()
HIST = REPO / "artifacts/hist"
OUT = REPO / "docs/scaling-notes/data.js"
B = 64
USD_PER_FLOP = 6.2e-18  # median of recorded run costs over their counted FLOPs (F53)


def fpc(dim, depth, heads, h=64, w=96, ch=4, ref=False):
    return DiTConfig(height=h, width=w, channels=ch, frames=34 if ref else 32, dim=dim,
                     depth=depth, heads=heads, reference=ref).flops_per_clip()


G, R, W = fpc(512, 12, 8), fpc(512, 12, 8, ref=True), fpc(1024, 12, 16)
D256, E256 = fpc(256, 12, 4, 48, 128, 1), fpc(256, 12, 4)
SIZES = {"128": (128, 6, 2), "256": (256, 12, 4), "512": (512, 12, 8), "768": (768, 12, 12)}


def history(run, key="loss"):
    lineage = json.loads((HIST / f"{run}.json").read_text())
    rows = [e for e in lineage if e["run"] == run][-1]["history"]
    return [(r["step"], r[key]) for r in rows if r.get(key) and np.isfinite(r[key])]


def train_log(run):
    out = []
    for line in (REPO / "artifacts/runs" / run / "train.log").read_text().splitlines():
        m = re.match(r"step\s+(\d+)\s+loss\s+([0-9.]+)", line)
        if m:
            out.append((int(m[1]), float(m[2])))
    return out


def losses_js():
    js = ("global.window={};require('./docs/assets/losses.js');"
          "process.stdout.write(JSON.stringify(window.LOSSES))")
    return json.loads(subprocess.check_output(["node", "-e", js], cwd=REPO))


def smooth(pts, k=5):
    """Running mean of log-loss over k log lines (training loss is noisy)."""
    s = np.array([p[0] for p in pts], float)
    v = np.log(np.array([p[1] for p in pts], float))
    if len(s) < k:
        return s, np.exp(v)
    m = np.convolve(v, np.ones(k) / k, mode="valid")
    h = k // 2
    return s[h:len(s) - h], np.exp(m)


def despike(s, v, factor=1.25):
    keep, best = [], np.inf
    for i, x in enumerate(v):
        if x <= factor * best:
            keep.append(i)
        best = min(best, x)
    return s[keep], v[keep]


def thin(c, v, n=90):
    """At most n points, spread evenly in log compute, always keeping the ends."""
    if len(c) <= n:
        idx = np.arange(len(c))
    else:
        target = np.geomspace(c[0], c[-1], n)
        idx = np.unique(np.searchsorted(c, target).clip(0, len(c) - 1))
    return [[float(f"{c[i]:.4g}"), float(f"{v[i]:.4g}")] for i in idx]


def fit(c, v, floor=0.0):
    slope, icept = np.polyfit(np.log(c), np.log(v - floor), 1)
    return -float(slope), float(np.exp(icept))


def fit_line(c, v, lo_hi, steps, extend=1.0):
    """Power-law fit on steps in [lo, hi] (spikes dropped) as a 2-point dotted line."""
    lo, hi = lo_hi
    m = (steps >= lo) & (steps <= hi)
    cs, vs = despike(c[m], v[m])
    alpha, a = fit(cs, vs)
    ends = np.array([cs[0], cs[-1] * extend])
    points = [[float(f"{x:.4g}"), float(f"{a * x ** -alpha:.4g}")] for x in ends]
    return {"alpha": round(alpha, 3), "points": points}


def curve(pts, per, offset_steps=0, per_offset=None, smoothed=True):
    s, v = smooth(pts) if smoothed else (np.array([p[0] for p in pts], float),
                                         np.array([p[1] for p in pts], float))
    c = offset_steps * B * (per_offset or per) + s * B * per
    return s, c, v


def series(name, pts, per, group, offset_steps=0, per_offset=None, smoothed=True, fit_steps=None,
           extend=1.0, **style):
    s, c, v = curve(pts, per, offset_steps, per_offset, smoothed)
    out = {"name": name, "group": group, "points": thin(c, v), **style}
    if fit_steps:
        out["fit"] = fit_line(c, v, fit_steps, s, extend)
    return out


L = losses_js()
sweep = json.loads((REPO / "artifacts/bench-curves/sweep-4k-losses.json").read_text())
plan_train = history("gunner-plan-ref-qk-dit512x12")
plan_val = history("gunner-plan-ref-qk-dit512x12", "val_loss_ema")

# 03 Power laws: training and validation, three panels each.
laws = {}
for kind in ("train", "val"):
    smoothed = kind == "train"
    hk = "loss" if kind == "train" else "val_loss_ema"
    sw = []
    frontier_c, frontier_v = [], []
    for k, (d, depth, h) in SIZES.items():
        pts = sweep[k]["train" if kind == "train" else "val_ema"]
        per = fpc(d, depth, h)
        sw.append(series(f"{d} × {depth}", pts, per, f"w{k}", smoothed=smoothed,
                         fit_steps=(1000, 4000)))
        s, c, v = curve(pts, per, smoothed=smoothed)
        m = s >= 1000
        cs, vs = despike(c[m], v[m])
        frontier_c += list(cs)
        frontier_v += list(vs)
    order = np.argsort(frontier_c)
    fc, fv, best = [], [], np.inf
    for i in order:
        if frontier_v[i] < best:
            best = frontier_v[i]
            fc.append(frontier_c[i])
            fv.append(frontier_v[i])
    alpha, a = fit(np.array(fc), np.array(fv))
    frontier = {"alpha": round(alpha, 3),
                "points": [[float(f"{x:.4g}"), float(f"{a * x ** -alpha:.4g}")]
                           for x in (fc[0], fc[-1] * 10)]}
    kf = [
        series("Styles", history("gunner-styles-uncond-dit512x12", hk), G, "styles",
               smoothed=smoothed, fit_steps=(1000, 8000)),
        series("Styles + reference", history("gunner-ref-uncond-dit512x12", hk), R, "ref",
               smoothed=smoothed, fit_steps=(1000, 8000)),
        series("Styles + sprite sheet", history("gunner-sheet-uncond-dit512x12", hk), R, "sheet",
               smoothed=smoothed, fit_steps=(1000, 5000)),
        series("One plan, QK-norm", [p for p in (plan_train if kind == "train" else plan_val)
                                      if p[0] <= 8000], R, "ref", smoothed=smoothed,
               fit_steps=(1000, 8000), dash="6 4"),
    ]
    lk = "train" if kind == "train" else "val"
    long = [
        series("Dino, 256 × 12", L["dino"]["bidirectional"][lk], D256, "dino", smoothed=smoothed,
               fit_steps=(1000, 24000)),
        series("Explorer, 256 × 12", L["explore"]["data"][lk], E256, "explorer",
               smoothed=smoothed, fit_steps=(1000, 24000)),
    ]
    laws[kind] = {"sweep": sw, "frontier": frontier, "keyfree": kf, "long": long}

# 04 Every run (training loss), by game and task.
runs = {
    "dinoVideo": [series("Dino, bidirectional (47.5k steps)", L["dino"]["bidirectional"]["train"],
                         D256, "dino")],
    "dinoWorld": [series("Dino, causal + clean prefix, then random keys",
                         [(s - 47500, v) for s, v in L["dino"]["causal"]["train"]], D256, "dino",
                         offset_steps=47500)],
    "explorer": [series("Predict velocity", L["explore"]["velocity"]["train"], E256, "velocity"),
                 series("Predict the clean frame", L["explore"]["data"]["train"], E256,
                        "explorer")],
    "gunnerVideo": [
        series("Classic (4 biomes)", train_log("gunner-classic-uncond-dit512x12"), G, "classic"),
        series("Styles", history("gunner-styles-uncond-dit512x12"), G, "styles"),
        series("Styles + reference", history("gunner-ref-uncond-dit512x12"), R, "ref"),
        series("Styles + sprite sheet", history("gunner-sheet-uncond-dit512x12"), R, "sheet"),
        series("Styles + reference, one plan (QK-norm)", [p for p in plan_train if p[0] <= 8000],
               R, "ref", dash="6 4"),
    ],
}
gw = []
for k, (d, depth, h) in SIZES.items():
    gw.append(series(f"Random looks, {d} × {depth} (size sweep)", sweep[k]["train"],
                     fpc(d, depth, h), "random"))
off = 4000
gw.append(series("Classic, keys", train_log("gunner-classic-buttons-dit512x12-causal"), G,
                 "classic", offset_steps=off))
off += 4000
gw.append(series("Jungle only, keys", train_log("gunner-jungle-buttons-dit512x12-causal"), G,
                 "jungle", offset_steps=off, width=3))
off += 10000
gw.append(series("Styles, keys, from the jungle 10k", train_log("gunner-styles-dit512x12"), G,
                 "styles", offset_steps=off))
off += 10000
for lr in ("3e-4", "1e-3", "3e-3"):
    gw.append(series(f"Styles, keys, lr {lr}", history(f"gunner-styles-dit512x12-lr{lr}"), G,
                     "styles", offset_steps=off, width=1))
gw.append(series("Styles, no keys", history("gunner-styles-continue2-dit512x12"), G, "styles",
                 offset_steps=8000, width=1))
gw.append(series("Styles, keys (curriculum)", history("gunner-styles-keys-dit512x12"), G, "styles",
                 offset_steps=16000))
gw.append(series("Styles, keys, lower rate", history("gunner-styles-keys-low-dit512x12"), G,
                 "styles", offset_steps=31000, width=1))
gw.append(series("Styles, keys, second warm-up", history("gunner-styles-ctrl-dit512x12"), G,
                 "styles", offset_steps=36000, width=1))
gw.append(series("Styles, keys, grown to 1024 wide", history("gunner-styles-wide-dit1024x12"), W,
                 "styles", offset_steps=36000, per_offset=G, width=1))
gw.append(series("Styles + reference, no keys", history("gunner-ref-continue-dit512x12"), R, "ref",
                 offset_steps=8000, width=1))
gw.append(series("Styles + reference, keys", history("gunner-ref-keys-dit512x12"), R, "ref",
                 offset_steps=16000))
gw.append(series("Styles + reference, one plan (QK-norm)", [p for p in plan_train if p[0] > 8000],
                 R, "ref", dash="6 4"))
runs["gunnerWorld"] = gw

# 05 Styles vs the jungle.
js, jc, jv = curve(train_log("gunner-jungle-buttons-dit512x12-causal"), G, 8000)
target = float(jv[-4:].mean())


def to_target(name, pts, per, offset, window, group, **style):
    s, c, v = curve(pts, per, offset)
    m = (s >= window[0]) & (s <= window[1])
    cs, vs = despike(c[m], v[m])
    alpha, a = fit(cs, vs)
    cstar = (a / target) ** (1 / alpha)
    return {"name": name, "group": group, "points": thin(c, v), **style,
            "fit": {"alpha": round(alpha, 3),
                    "points": [[float(f"{cs[0]:.4g}"), float(f"{a * cs[0] ** -alpha:.4g}")],
                               [float(f"{cstar:.4g}"), round(target, 5)]]},
            "reach": float(f"{cstar:.4g}")}


plan_keys = [p for p in plan_train if p[0] > 8000]
jungle = {
    "target": round(target, 5),
    "jungle": {"name": "Jungle only", "group": "jungle", "points": thin(jc, jv), "width": 3},
    "series": [
        to_target("Styles, keys (curriculum)", history("gunner-styles-keys-dit512x12"), G, 16000,
                  (1000, 12000), "styles"),
        to_target("Styles + reference, keys", history("gunner-ref-keys-dit512x12"), R, 16000,
                  (1000, 12000), "ref"),
        to_target("Styles + reference, one plan (QK-norm)", plan_keys, R, 0, (9000, 28000), "ref",
                  dash="6 4"),
    ],
}

data = {"usdPerFlop": USD_PER_FLOP, "laws": laws, "runs": runs, "jungle": jungle}
OUT.write_text("// Chart data for the compute notes, made by scripts/export.py. Do not edit.\n"
               "window.SCALING = " + json.dumps(data, separators=(",", ":")) + ";\n")
print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB), jungle target {target:.4f}, "
      + ", ".join(f"{s['name']}: {s['reach']:.2e}" for s in jungle["series"]))
