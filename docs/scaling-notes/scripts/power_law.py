"""EMA validation loss against training FLOPs, log-log, with power-law fits.

Three panels, each only runs whose validation losses can be compared:
  A. the run-and-gun size sweep (F36): 4 sizes, same data, 4k steps;
  B. the key-free styles stage at 512 x 12 (F40, F45, F49's plan);
  C. the two long single runs: dino bidirectional (47.5k) and the explorer (30k).
FLOPs = DiT.flops_per_clip (forward + backward, matmuls) x batch x step.
Fits are L = a * C^-alpha in log space, on the flat-rate part of each run (after the
EMA's first 1,000 steps, before the cooldown), spikes dropped.
"""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from tiny_world_model.dit import DiTConfig

REPO = Path.cwd()
OUT = Path(sys.argv[1])
KIND = sys.argv[2] if len(sys.argv) > 2 else "val"  # val or train
HIST = REPO / "artifacts/hist"


def fpc(dim, depth, heads, h=64, w=96, ch=4, ref=False):
    return DiTConfig(height=h, width=w, channels=ch, frames=34 if ref else 32,
                     dim=dim, depth=depth, heads=heads, reference=ref).flops_per_clip()


def history(run):
    h = json.loads((HIST / f"{run}.json").read_text())
    rows = [e for e in h if e["run"] == run][-1]["history"]
    key = "val_loss_ema" if KIND == "val" else "loss"
    return [(r["step"], r[key]) for r in rows if r.get(key)]


def smooth(pts, k=5):
    """Training loss is noisy (one log line averages 50 steps): a running mean of
    log-loss over k lines (250 steps), centred."""
    if KIND == "val" or len(pts) < k:
        return pts
    s = np.array([p[0] for p in pts], float)
    v = np.log(np.array([p[1] for p in pts], float))
    m = np.convolve(v, np.ones(k) / k, mode="valid")
    h = k // 2
    return list(zip(s[h:len(s) - h], np.exp(m), strict=True))


def despike(pts, factor=1.25):
    out, best = [], np.inf
    for s, v in pts:
        if v <= factor * best:
            out.append((s, v))
        best = min(best, v)
    return out


def fit(c, loss):
    slope, icept = np.polyfit(np.log(c), np.log(loss), 1)
    return -slope, np.exp(icept)


def curve(ax, name, pts, per_clip, batch, colour, fit_range, label_fit=True, ls="-"):
    pts = smooth([(s, v) for s, v in pts if v and np.isfinite(v)])
    s = np.array([p[0] for p in pts], float)
    v = np.array([p[1] for p in pts], float)
    c = s * batch * per_clip
    ax.plot(c, v, ls, color=colour, lw=1.4, alpha=0.9, label=name)
    lo, hi = fit_range
    clean = despike([(a, b) for a, b in zip(s, v, strict=True) if lo <= a <= hi])
    if len(clean) >= 4:
        cs = np.array([p[0] for p in clean]) * batch * per_clip
        vs = np.array([p[1] for p in clean])
        alpha, a = fit(cs, vs)
        grid = np.geomspace(cs.min(), cs.max() * 3, 50)
        ax.plot(grid, a * grid ** -alpha, ":", color=colour, lw=1.2)
        return alpha
    return None


def node_losses():
    js = ("global.window={};require('./docs/assets/losses.js');"
          "process.stdout.write(JSON.stringify(window.LOSSES))")
    return json.loads(subprocess.check_output(["node", "-e", js], cwd=REPO))


fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
report = []

# A. size sweep
ax = axes[0]
sweep = json.loads((REPO / "artifacts/bench-curves/sweep-4k-losses.json").read_text())
shapes = {"128": (128, 6, 2), "256": (256, 12, 4), "512": (512, 12, 8), "768": (768, 12, 12)}
params = {"128": "2.0M", "256": "14.7M", "512": "58.2M", "768": "130M"}
colours = {"128": "#9aa5b1", "256": "#4c8bd6", "512": "#2a9d6f", "768": "#d1495b"}
env_c, env_v = [], []
for k, (d, L, H) in shapes.items():
    per = fpc(d, L, H)
    pts = smooth(sweep[k]["val_ema" if KIND == "val" else "train"])
    a = curve(ax, f"{d} x {L} ({params[k]})", pts, per, 64, colours[k], (1000, 4000))
    report.append(("A", f"sweep {d}x{L}", a))
    for s, v in despike([(s, v) for s, v in pts if s >= 1000]):
        env_c.append(s * 64 * per)
        env_v.append(v)
# frontier: the lowest loss reached at or before each compute
order = np.argsort(env_c)
fc, fv, best = [], [], np.inf
for i in order:
    if env_v[i] < best:
        best = env_v[i]
        fc.append(env_c[i])
        fv.append(env_v[i])
alpha, a = fit(np.array(fc), np.array(fv))
grid = np.geomspace(min(fc), max(fc) * 10, 50)
ax.plot(grid, a * grid ** -alpha, "--", color="black", lw=1.5,
        label=f"frontier: L ~ C^-{alpha:.2f}")
report.append(("A", "frontier", alpha))
ax.set_title("A. Run-and-gun size sweep (causal + keys, random looks), 4k steps")

# B. key-free styles stage, 512 x 12
ax = axes[1]
p512, r512 = fpc(512, 12, 8), fpc(512, 12, 8, ref=True)
runs = [("no reference (F40)", "gunner-styles-uncond-dit512x12", p512, "#9aa5b1", (1000, 8000)),
        ("reference (F45)", "gunner-ref-uncond-dit512x12", r512, "#2a9d6f", (1000, 8000)),
        ("sprite-sheet card", "gunner-sheet-uncond-dit512x12", r512, "#e3a72f", (1000, 5000)),
        ("plan, QK-norm, phase 1", "gunner-plan-ref-qk-dit512x12", r512, "#4c8bd6", (1000, 8000))]
for name, run, per, col, fr in runs:
    pts = history(run)
    if run.startswith("gunner-plan"):
        pts = [(s, v) for s, v in pts if s <= 8000]
    a = curve(ax, name, pts, per, 64, col, fr)
    report.append(("B", name, a))
ax.set_title("B. Key-free styles stage, 512 x 12 (cooldown 8k-10k)")

# C. long single runs
ax = axes[2]
L = node_losses()
dino = L["dino"]["bidirectional"]["val" if KIND == "val" else "train"]
a = curve(ax, "dino, 256 x 12, bidirectional", dino, fpc(256, 12, 4, 48, 128, 1), 64,
          "#4c8bd6", (1000, 24000))
report.append(("C", "dino 256x12", a))
exp_ = L["explore"]["data"]["val" if KIND == "val" else "train"]
a = curve(ax, "explorer, 256 x 12, causal, data pred.", exp_, fpc(256, 12, 4), 64,
          "#2a9d6f", (1000, 24000))
report.append(("C", "explorer 256x12", a))
ax.set_title("C. The two long runs (cooldown from 24k)")

# What a FLOP costs us: recorded run costs (FINDINGS) over the same runs' counted FLOPs.
# H100: lr sweep $1.20 / 1.74e17, keys-low $1 / 1.73e17, ctrl $0.8 / 1.38e17,
# wide-1024 $2.5 / 4.60e17, ref-uncond $2.5 / 3.74e17, styles $2 / 3.37e17;
# A100: classic-uncond $1 / 1.35e17. $5.4-7.4 per 1e18, median ~$6.2 (GPU + CPUs, Modal).
USD_PER_FLOP = 6.2e-18

for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training FLOPs (matmuls, forward + backward)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower left")
for ax in axes:
    top = ax.secondary_xaxis("top", functions=(lambda c: c * USD_PER_FLOP,
                                                lambda d: d / USD_PER_FLOP))
    lo, hi = (x * USD_PER_FLOP for x in ax.get_xlim())
    ticks = [t for t in (0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30) if lo <= t <= hi]
    top.set_xticks(ticks, [f"\\${t:g}" for t in ticks])
    top.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    top.set_xlabel("cost at our rate, about \\$6 per 1e18 FLOPs (Modal, GPU + CPUs)", fontsize=9)
axes[0].set_ylabel("EMA validation loss" if KIND == "val"
                   else "training loss (running mean of 250 steps)")
fig.suptitle(("Validation" if KIND == "val" else "Training")
             + " loss against compute: dotted lines are power-law fits "
             "L = a C^-alpha on the flat-rate part of each run", fontsize=12)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=130)
for panel, name, a in report:
    print(f"{panel}  {name:34s} alpha = {a:.3f}" if a else f"{panel}  {name:34s} (no fit)")
print("wrote", OUT)
