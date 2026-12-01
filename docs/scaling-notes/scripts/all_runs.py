"""Every run whose training loss we still have, against training FLOPs (log-log).

Panels by game and task (losses are comparable only within one): dino video, dino
world, explorer world, run-and-gun video (key-free, from noise), run-and-gun world
(causal, clean prefixes, keys). Warm-started runs are drawn at their lineage's
cumulative compute, so a chain of stages reads as one line. Colour = the run-and-gun's
look (classic / jungle / random / styles). Training loss is a running mean of log-loss
over 5 log lines (250 steps).

Sources: history.json from the Modal volume (runs since 2026-11-30), train.log saved
in artifacts/runs/ (older gunner stages), docs/assets/losses.js (dino, explorer),
artifacts/bench-curves/sweep-4k-losses.json (the size sweep). No curve survives for
the mixed run, the 256 run past 4k, the first styles-continue, or the Colab dino runs.
"""

import json
import re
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
HIST = REPO / "artifacts/hist"
OUT = Path(sys.argv[1])
USD_PER_FLOP = 6.2e-18
B = 64


def fpc(dim, depth, heads, h=64, w=96, ch=4, ref=False):
    return DiTConfig(height=h, width=w, channels=ch, frames=34 if ref else 32,
                     dim=dim, depth=depth, heads=heads, reference=ref).flops_per_clip()


G512, R512, G1024 = fpc(512, 12, 8), fpc(512, 12, 8, ref=True), fpc(1024, 12, 16)
D256, E256 = fpc(256, 12, 4, 48, 128, 1), fpc(256, 12, 4)


def from_history(run):
    lineage = json.loads((HIST / f"{run}.json").read_text())
    rows = [e for e in lineage if e["run"] == run][-1]["history"]
    return [(r["step"], r["loss"]) for r in rows if r.get("loss")]


def from_log(run):
    pts = []
    for line in (REPO / "artifacts/runs" / run / "train.log").read_text().splitlines():
        m = re.match(r"step\s+(\d+)\s+loss\s+([0-9.]+)", line)
        if m:
            pts.append((int(m[1]), float(m[2])))
    return pts


def losses_js():
    js = ("global.window={};require('./docs/assets/losses.js');"
          "process.stdout.write(JSON.stringify(window.LOSSES))")
    return json.loads(subprocess.check_output(["node", "-e", js], cwd=REPO))


def smooth(pts, k=5):
    pts = [(s, v) for s, v in pts if v and np.isfinite(v) and v > 0]
    s = np.array([p[0] for p in pts], float)
    v = np.log(np.array([p[1] for p in pts], float))
    if len(s) < k:
        return s, np.exp(v)
    m = np.convolve(v, np.ones(k) / k, mode="valid")
    h = k // 2
    return s[h:len(s) - h], np.exp(m)


L = losses_js()
sweep = json.loads((REPO / "artifacts/bench-curves/sweep-4k-losses.json").read_text())

LOOK = {"classic": "#8c6d46", "jungle": "#2a9d6f", "random": "#9aa5b1", "styles": "#4c62d6",
        "styles+ref": "#d1495b"}

# (panel, label, points, flops per clip, lineage offset in steps x flops, colour, style)
runs = []


def add(panel, label, pts, per, offset_flops=0.0, colour="black", ls="-", lw=1.5, step0=0):
    runs.append((panel, label, [(s - step0, v) for s, v in pts], per, offset_flops, colour, ls, lw))


# dino
add("dino video", "dino 256x12 bidirectional (47.5k)", L["dino"]["bidirectional"]["train"], D256,
    colour="#4c8bd6")
add("dino world", "dino causal + clean prefix, then random keys", L["dino"]["causal"]["train"],
    D256,
    offset_flops=47500 * B * D256, colour="#4c8bd6", step0=47500)
# explorer
add("explorer world", "explorer, velocity", L["explore"]["velocity"]["train"], E256,
    colour="#9aa5b1")
add("explorer world", "explorer, data prediction", L["explore"]["data"]["train"], E256,
    colour="#2a9d6f")

# run-and-gun, video (key-free, bidirectional, whole clip from noise)
add("gunner video", "classic look (4 biomes)", from_log("gunner-classic-uncond-dit512x12"), G512,
    colour=LOOK["classic"])
add("gunner video", "styles", from_history("gunner-styles-uncond-dit512x12"), G512,
    colour=LOOK["styles"])
add("gunner video", "styles + reference", from_history("gunner-ref-uncond-dit512x12"), R512,
    colour=LOOK["styles+ref"])
add("gunner video", "styles + sprite-sheet card", from_history("gunner-sheet-uncond-dit512x12"),
    R512, colour="#e3a72f", lw=1.0)
plan = from_history("gunner-plan-ref-qk-dit512x12")
add("gunner video", "styles + reference, plan (QK-norm)", [p for p in plan if p[0] <= 8000], R512,
    colour=LOOK["styles+ref"], ls="--", lw=1.0)

# run-and-gun, world (causal, clean prefixes, random keys)
for k, (d, depth, h) in {"128": (128, 6, 2), "256": (256, 12, 4), "512": (512, 12, 8),
                     "768": (768, 12, 12)}.items():
    add("gunner world", f"random looks, {d}x{depth} (size sweep)", sweep[k]["train"],
        fpc(d, depth, h),
        colour=LOOK["random"], lw=0.8 + 0.4 * ["128", "256", "512", "768"].index(k))
s = 4000 * B * G512
add("gunner world", "classic, keys (from classic video 4k)",
    from_log("gunner-classic-buttons-dit512x12-causal"), G512, s, LOOK["classic"])
s += 4000 * B * G512
add("gunner world", "JUNGLE only, keys (from classic 4k)",
    from_log("gunner-jungle-buttons-dit512x12-causal"), G512, s, LOOK["jungle"], lw=2.2)
s += 10000 * B * G512
add("gunner world", "styles, keys (from jungle 10k)", from_log("gunner-styles-dit512x12"), G512, s,
    LOOK["styles"], lw=1.8)
s += 10000 * B * G512
for lr, ls in (("3e-4", ":"), ("1e-3", "-."), ("3e-3", "--")):
    add("gunner world", f"styles, keys, lr {lr} (5k)",
        from_history(f"gunner-styles-dit512x12-lr{lr}"), G512, s, LOOK["styles"], ls, 0.8)
s = 8000 * B * G512
add("gunner world", "styles, no keys (from styles video 8k)",
    from_history("gunner-styles-continue2-dit512x12"), G512, s, "#7d8fe0")
s += 8000 * B * G512
add("gunner world", "styles, keys (curriculum)", from_history("gunner-styles-keys-dit512x12"), G512,
    s, LOOK["styles"], lw=1.8)
s += 15000 * B * G512
add("gunner world", "styles, keys, lower lr", from_history("gunner-styles-keys-low-dit512x12"),
    G512, s, LOOK["styles"], ":", 1.0)
s += 5000 * B * G512
add("gunner world", "styles, keys, warm-up again", from_history("gunner-styles-ctrl-dit512x12"),
    G512, s, LOOK["styles"], "-.", 1.0)
add("gunner world", "styles, keys, grown to 1024 wide",
    from_history("gunner-styles-wide-dit1024x12"),
    G1024, s, "#22308f", "-", 1.0)
s = 8000 * B * R512
add("gunner world", "styles + reference, no keys", from_history("gunner-ref-continue-dit512x12"),
    R512, s, "#e88b98")
s += 8000 * B * R512
add("gunner world", "styles + reference, keys", from_history("gunner-ref-keys-dit512x12"), R512, s,
    LOOK["styles+ref"], lw=1.8)
add("gunner world", "styles + reference, plan (QK-norm), phases 2-3",
    [p for p in plan if p[0] > 8000], R512, colour=LOOK["styles+ref"], ls="--", lw=1.0)

PANELS = [("dino video", "Dino: video (bidirectional, from noise)"),
          ("dino world", "Dino: world (causal, clean prefix)"),
          ("explorer world", "Explorer: world (causal, keys)"),
          ("gunner video", "Run-and-gun: video (key-free, from noise), 512 x 12"),
          ("gunner world", "Run-and-gun: world (causal, clean prefix, keys)")]
fig = plt.figure(figsize=(20, 12))
grid = fig.add_gridspec(2, 6)
axes = {PANELS[0][0]: fig.add_subplot(grid[0, 0:2]), PANELS[1][0]: fig.add_subplot(grid[0, 2:4]),
        PANELS[2][0]: fig.add_subplot(grid[0, 4:6]), PANELS[3][0]: fig.add_subplot(grid[1, 0:2]),
        PANELS[4][0]: fig.add_subplot(grid[1, 2:6])}
summary = []
for panel, label, pts, per, off, colour, ls, lw in runs:
    s, v = smooth(pts)
    ax = axes[panel]
    ax.plot(off + s * B * per, v, ls, color=colour, lw=lw, label=label)
    tail = v[-4:].mean() if len(v) else float("nan")
    summary.append((panel, label, (off + s[-1] * B * per) if len(s) else 0, tail))
for key, title in PANELS:
    ax = axes[key]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=11)
    ax.grid(True, which="both", alpha=0.25)
    ax.set_xlabel("training FLOPs, cumulative over warm starts")
    top = ax.secondary_xaxis("top", functions=(lambda c: c * USD_PER_FLOP,
                                                lambda d: d / USD_PER_FLOP))
    lo, hi = (x * USD_PER_FLOP for x in ax.get_xlim())
    ticks = [t for t in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30) if lo <= t <= hi]
    top.set_xticks(ticks, [f"\\${t:g}" for t in ticks])
    top.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.legend(fontsize=7.5 if key != "gunner world" else 7.2,
              loc="lower left",
              ncol=2 if key == "gunner world" else 1)
for key in ("dino video", "gunner video"):
    axes[key].set_ylabel("training loss (running mean of 250 steps)")
fig.suptitle("Training loss against compute, every run with a surviving curve "
             "(top axis: cost at ~\\$6 per 1e18 FLOPs). Compare runs only within a panel.",
             fontsize=12)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=120)
for panel, label, c, tail in summary:
    print(f"{panel:15s} {label:52s} end {c:8.2e} FLOPs  last-200-steps loss {tail:.4f}")
print("wrote", OUT)
