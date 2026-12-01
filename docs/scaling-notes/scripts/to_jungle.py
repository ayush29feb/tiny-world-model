"""How much compute would a styles run-and-gun model need to reach the jungle model's loss?

Training loss of the world task (causal, clean prefixes, keys), 512 x 12, against the
cumulative FLOPs of each run's lineage (every warm-start stage counted). The target is
the jungle model's training loss at a flat learning rate (3e-4, never cooled): a
running mean of its last 250 steps. Styles curves are fitted only where the rate is
flat too, so a cooldown's drop doesn't flatter the slope; a cooldown then helps both.

Fits: L = Linf + a * C^-alpha, for assumed floors Linf = 0 (a pure power law, the
cheapest answer), 0.004 and 0.007 (the loss can't fall forever; the jungle curve is no
help in choosing, it hasn't bent either).
"""

import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from tiny_world_model.dit import DiTConfig

REPO = Path.cwd()
HIST = REPO / "artifacts/hist"
OUT = Path(sys.argv[1])
USD_PER_FLOP = 6.2e-18
H100_DAY = 200e12 * 86400  # FLOPs one H100 does in a day at our measured ~200 TFLOPS
B = 64


def fpc(dim, depth, heads, ref=False):
    return DiTConfig(height=64, width=96, channels=4, frames=34 if ref else 32, dim=dim,
                     depth=depth, heads=heads, reference=ref).flops_per_clip()


G, R, W = fpc(512, 12, 8), fpc(512, 12, 8, True), fpc(1024, 12, 16)


def hist(run):
    lineage = json.loads((HIST / f"{run}.json").read_text())
    rows = [e for e in lineage if e["run"] == run][-1]["history"]
    return [(r["step"], r["loss"]) for r in rows if r.get("loss") and np.isfinite(r["loss"])]


def log(run):
    out = []
    for line in (REPO / "artifacts/runs" / run / "train.log").read_text().splitlines():
        m = re.match(r"step\s+(\d+)\s+loss\s+([0-9.]+)", line)
        if m:
            out.append((int(m[1]), float(m[2])))
    return out


def smooth(pts, k=5):
    s = np.array([p[0] for p in pts], float)
    v = np.log(np.array([p[1] for p in pts], float))
    m = np.convolve(v, np.ones(k) / k, mode="valid")
    h = k // 2
    return s[h:len(s) - h], np.exp(m)


def curve(pts, per, offset_steps, per_offset=None):
    s, v = smooth(pts)
    return s, offset_steps * B * (per_offset or per) + s * B * per, v


# The target: jungle, world task with keys, flat 3e-4, from classic video 4k + classic keys 4k.
js, jc, jv = curve(log("gunner-jungle-buttons-dit512x12-causal"), G, 8000)
TARGET = float(jv[-4:].mean())

# Styles world runs: (label, steps, compute, loss, flat-rate fit window in local steps, style)
S = []
s, c, v = curve(log("gunner-styles-dit512x12"), G, 18000)
S.append(("styles, keys, from the jungle 10k", s, c, v, None, dict(color="#9aa5b1", lw=1)))
for lr, ls in (("3e-4", ":"), ("1e-3", "-.")):
    s, c, v = curve(hist(f"gunner-styles-dit512x12-lr{lr}"), G, 28000)
    S.append((f"styles, keys, lr {lr}", s, c, v, None, dict(color="#9aa5b1", lw=0.8, ls=ls)))
s, c, v = curve(hist("gunner-styles-continue2-dit512x12"), G, 8000)
S.append(("styles, no keys (continuation)", s, c, v, None, dict(color="#7d8fe0", lw=1)))
s, c, v = curve(hist("gunner-styles-keys-dit512x12"), G, 16000)
S.append(("styles, keys (curriculum)", s, c, v, (1000, 12000), dict(color="#4c62d6", lw=1.8)))
s, c, v = curve(hist("gunner-styles-keys-low-dit512x12"), G, 31000)
S.append(("styles, keys, lower lr", s, c, v, None, dict(color="#4c62d6", lw=0.8, ls=":")))
s, c, v = curve(hist("gunner-styles-ctrl-dit512x12"), G, 36000)
S.append(("styles, keys, warm-up again", s, c, v, None, dict(color="#4c62d6", lw=0.8, ls="-.")))
s, c, v = curve(hist("gunner-styles-wide-dit1024x12"), W, 36000, per_offset=G)
S.append(("styles, keys, 1024 wide", s, c, v, None, dict(color="#22308f", lw=0.8)))
s, c, v = curve(hist("gunner-ref-continue-dit512x12"), R, 8000)
S.append(("styles + reference, no keys", s, c, v, None, dict(color="#e88b98", lw=1)))
s, c, v = curve(hist("gunner-ref-keys-dit512x12"), R, 16000)
S.append(("styles + reference, keys", s, c, v, (1000, 12000), dict(color="#d1495b", lw=1.8)))
plan = [p for p in hist("gunner-plan-ref-qk-dit512x12") if p[0] > 8000]
s, c, v = curve(plan, R, 0)
S.append(("styles + reference, one plan (QK-norm), 5e-4 flat 8.5k-28k", s, c, v, (9000, 28000),
          dict(color="#d1495b", lw=1.2, ls="--")))

FLOORS = (0.0, 0.004, 0.007)


def fit(c, v, floor):
    slope, icept = np.polyfit(np.log(c), np.log(v - floor), 1)
    return -slope, np.exp(icept)


def reach(alpha, a, floor, target=TARGET):
    return (a / (target - floor)) ** (1 / alpha) if target > floor else np.inf


fig, (ax, bx) = plt.subplots(1, 2, figsize=(19, 7.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax.plot(jc, jv, color="#2a9d6f", lw=2.4, label=f"JUNGLE only, keys (target {TARGET:.4f})")
ax.axhline(TARGET, color="#2a9d6f", lw=1, ls="--")
rows = []
for label, s, c, v, window, style in S:
    ax.plot(c, v, label=label, **style)
    if window:
        m = (s >= window[0]) & (s <= window[1])
        for floor in FLOORS:
            alpha, a = fit(c[m], v[m], floor)
            cstar = reach(alpha, a, floor)
            rows.append((label, floor, alpha, c[m][-1], v[m][-1], cstar))
            if floor == 0.0:
                grid = np.geomspace(c[m][0], min(cstar * 1.5, 1e23), 100)
                ax.plot(grid, a * grid ** -alpha, ":", color=style["color"], lw=1.4)
                ax.plot([cstar], [TARGET], "o", color=style["color"], ms=7)
# the frontier: the lowest flat-rate styles loss reached by each compute (pre-cooldown parts)
fc, fv = [], []
for _label, s, c, v, window, _style in S:
    if window:
        m = (s >= window[0]) & (s <= window[1])
        fc += list(c[m])
        fv += list(v[m])
order = np.argsort(fc)
ec, ev, best = [], [], np.inf
for i in order:
    if fv[i] < best:
        best = fv[i]
        ec.append(fc[i])
        ev.append(fv[i])
ec, ev = np.array(ec), np.array(ev)
for floor in FLOORS:
    alpha, a = fit(ec, ev, floor)
    rows.append(("frontier of flat-rate styles runs", floor, alpha, ec[-1], ev[-1],
                 reach(alpha, a, floor)))
alpha0, a0 = fit(ec, ev, 0.0)
grid = np.geomspace(ec[0], 5e20, 200)
ax.plot(grid, a0 * grid ** -alpha0, "-", color="black", lw=1.2, alpha=0.6,
        label=f"styles frontier, pure power law (alpha {alpha0:.2f})")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1e17, 5e20)
ax.set_ylim(0.007, 0.3)
ax.grid(True, which="both", alpha=0.25)
ax.set_xlabel("training FLOPs, cumulative over every warm-start stage")
ax.set_ylabel("training loss, world task with keys (running mean of 250 steps)")
ax.set_title("Run-and-gun 512 x 12: styles runs, their flat-rate fits (dotted) and where they "
             "reach the jungle's loss (dots)", fontsize=10.5)
ax.legend(fontsize=7.6, loc="upper right")
top = ax.secondary_xaxis("top", functions=(lambda x: x * USD_PER_FLOP, lambda d: d / USD_PER_FLOP))
ticks = [1, 3, 10, 30, 100, 300, 1000, 3000]
top.set_xticks(ticks, [f"\\${t:,.0f}" for t in ticks])
top.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
top.set_xlabel("cost at ~\\$6 per 1e18 FLOPs (H100s on Modal, our throughput)")

# right: compute to reach the target, per fit and floor
names = ["styles, keys (curriculum)", "styles + reference, keys",
         "styles + reference, one plan (QK-norm), 5e-4 flat 8.5k-28k",
         "frontier of flat-rate styles runs"]
short = ["styles keys", "styles + ref keys", "one plan, ref + QK", "frontier"]
colours = {0.0: "#4c62d6", 0.004: "#e3a72f", 0.007: "#d1495b"}
width = 0.26
for j, floor in enumerate(FLOORS):
    vals = []
    for n in names:
        r = [x for x in rows if x[0] == n and x[1] == floor][0]
        vals.append(r[5])
    xs = np.arange(len(names)) + (j - 1) * width
    finite = [min(x, 1e25) for x in vals]
    bars = bx.bar(xs, finite, width, color=colours[floor], label=f"floor Linf = {floor:g}")
    for x, val in zip(xs, vals, strict=True):
        txt = "never" if not np.isfinite(val) else f"\\${val * USD_PER_FLOP:,.0f}"
        bx.text(x, min(val, 1e25) * 1.3, txt, ha="center", fontsize=7.5, rotation=90)
bx.axhline(TARGET and jc[-1], color="#2a9d6f", ls="--", lw=1)
bx.text(3.45, jc[-1] * 1.2, "jungle got there", color="#2a9d6f", fontsize=8, ha="right")
bx.set_yscale("log")
bx.set_ylim(1e17, 3e21)
bx.set_xticks(range(len(names)), short)
bx.set_ylabel("training FLOPs to reach the jungle's loss")
bx.set_title("Compute to reach the jungle's loss, by fit and assumed floor", fontsize=10.5)
bx.legend(fontsize=8, loc="upper left")
bx.grid(True, axis="y", which="both", alpha=0.25)
right = bx.secondary_yaxis("right", functions=(lambda x: x / H100_DAY, lambda d: d * H100_DAY))
right.set_ylabel("H100-days at ~200 TFLOPS")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=120)

print(f"target (jungle, flat 3e-4, last 250 steps): {TARGET:.4f} at {jc[-1]:.2e} FLOPs "
      f"(${jc[-1] * USD_PER_FLOP:.1f})")
for label, floor, alpha, clast, vlast, cstar in rows:
    cost = "never" if not np.isfinite(cstar) else (
        f"{cstar:.2e} FLOPs  ${cstar * USD_PER_FLOP:>11,.0f}  {cstar / H100_DAY:>9,.1f} H100-days"
        f"  {cstar / clast:>8,.0f}x its compute")
    print(f"{label[:44]:44s} floor {floor:.3f} alpha {alpha:.3f}  "
          f"now {vlast:.4f} @ {clast:.2e}  -> {cost}")
print("wrote", OUT)
