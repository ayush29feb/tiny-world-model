"""A run's training curves, kept with its weights, in TensorBoard and as one PNG.

Every log line (`Trainer.log`: train loss, learning rate, gradient norm, clips/s,
GPU busy, validation losses) is appended to the run's `history`, which is saved
inside each checkpoint. A run warm-started from another (`checkpoint.init_from`)
also saves that run's history -- and its parent's, and so on -- as its `lineage`,
so the curves of every run that led to these weights travel with them:

    lineage = [{"run": "gunner-classic", "source": ".../checkpoint.pt", "end": 20000,
                "history": [{"step": 50, "loss": 0.41, "lr": 1e-4, ...}, ...]}, ...]

`end` is the step the next run started from. Both views put every run of the
lineage on one step axis, counted from the start of the oldest:

- **TensorBoard** (`<run folder>/tb/`, live): the trainer rebuilds one sub-folder per
  run of the lineage from the saved histories when it starts (`0-gunner-classic`,
  `1-gunner-jungle`, ...), then adds each log line to its own as it trains. Each run
  is its own colour; the smoothing slider shows whether a noisy curve still falls.

      tensorboard --logdir runs/jungle/tb

- **`losses.png`** and **`history.json`** (written at each save): a static snapshot,
  and the same curves small enough to fetch from Modal without the checkpoint.

    python -m tiny_world_model.history runs/jungle/checkpoint.pt      # -> runs/jungle/losses.png
    python -m tiny_world_model.history runs/jungle/history.json --tensorboard tb/jungle
    python -m tiny_world_model.history CKPT --log gunner-classic=classic.log

Checkpoints saved before history existed have none; `--log RUN=FILE` fills a run's
curves from its training log (`PrintMonitor` lines, e.g. `modal app logs ap-...`).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
from pathlib import Path

PNG = "losses.png"
JSON = "history.json"


# --- what a checkpoint carries -------------------------------------------------------


def run_name(state: dict, path: Path) -> str:
    """The run a checkpoint belongs to: its checkpoint folder's name."""
    cfg = state.get("config", {})
    folder = cfg.get("checkpoint", {}).get("dir") or cfg.get("checkpoint_dir")
    if folder:
        return Path(folder).name
    return state.get("source") or Path(path).parent.name  # exported weights name their run


def segment(state: dict, path: Path) -> dict:
    """A checkpoint's own run, as one entry of a lineage: its history up to its step."""
    end = state.get("step")
    history = [h for h in state.get("history", []) if end is None or h["step"] <= end]
    cfg = state.get("config", {})
    clip = cfg.get("optim", {}).get("grad_clip", cfg.get("grad_clip"))
    return {"run": run_name(state, path), "source": str(path), "end": end,
            "grad_clip": clip, "history": history}


def ancestors(state: dict) -> list[dict]:
    """The runs before this checkpoint's own, oldest first. A checkpoint saved before
    lineages were kept still names its parent (`init_from`); if that file is here, its
    lineage is read from it -- though a parent that trained on since may now end later
    than the step this run started from."""
    if "lineage" in state:
        return state["lineage"]
    cfg = state.get("config", {})
    parent = find(cfg.get("checkpoint", {}).get("init_from") or cfg.get("init_from"))
    return lineage_of(parent) if parent else []


# Where run folders are on this machine. A parent named by its path on the Modal
# volume (/vol/runs/<run>/<file>) is looked for at <root>/<run>/<file>, where
# `modal volume get tiny-world-model runs/<run>/<file> artifacts/runs/<run>/` puts it.
RUN_ROOTS = [Path("artifacts/runs")]


def find(parent: str | None) -> Path | None:
    """A parent checkpoint on this machine: its own path, or its run folder and file
    name under one of RUN_ROOTS."""
    if not parent:
        return None
    path = Path(parent)
    if path.exists():
        return path
    return next((root / path.parent.name / path.name for root in RUN_ROOTS
                 if (root / path.parent.name / path.name).exists()), None)


def lineage_of(path: Path) -> list[dict]:
    """Every run that led to the weights in `path`, oldest first, `path`'s own last."""
    import torch

    # mmap: only the small history and config are read, not a GB of weights.
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return [*ancestors(state), segment(state, path)]


# --- reading old training logs -------------------------------------------------------

_LINE = re.compile(r"^step\s+(\d+)\s+loss\s+([\d.eE+-]+|nan|inf)\s")
_FIELDS = {
    "clips_per_sec": r"([\d.]+) clips/s",
    "tflops": r"([\d.]+) TFLOPS",
    "lr": r"lr ([\d.eE+-]+)",
    "grad_norm": r"grad ([\d.eE+-]+|nan|inf)",
    "gpu_util": r"GPU busy ([\d.]+)%",
    "gpu_mem_gb": r"([\d.]+) GB",
    "val_loss": r"val ([\d.]+)",
    "val_loss_ema": r"val [\d.]+ \(EMA ([\d.]+)\)",
    "val_rollout": r"rollout ([\d.]+)",
    "val_rollout_ema": r"rollout [\d.]+ \(EMA ([\d.]+)\)",
}


def parse_log(text: str) -> list[dict]:
    """A history from a training log's `step N  loss X ...` lines (PrintMonitor's).
    A step logged twice (a run restarted) keeps its last reading."""
    out: dict[int, dict] = {}
    for line in text.splitlines():
        line = line.strip()
        m = _LINE.match(line)
        if not m:
            continue
        entry = {"step": int(m.group(1)), "loss": float(m.group(2))}
        for key, pattern in _FIELDS.items():
            if f := re.search(pattern, line):
                entry[key] = float(f.group(1))
        out[entry["step"]] = entry
    return [out[s] for s in sorted(out)]


# --- the picture ---------------------------------------------------------------------

# One colour per curve, the same in every run of the lineage.
COLOURS = {
    "loss": "#b8b8b8", "smooth": "#2a6fdb", "val_loss": "#e07b39", "val_loss_ema": "#2e9e5b",
    "val_rollout": "#c0392b", "val_rollout_ema": "#8e44ad", "lr": "#2a6fdb",
    "grad_norm": "#2a6fdb", "clip": "#c0392b", "clips_per_sec": "#2a6fdb", "gpu_util": "#e07b39",
}


def _series(history: list[dict], key: str, offset: int) -> tuple[list, list]:
    pts = [(h["step"] + offset, h[key]) for h in history
           if key in h and h[key] is not None and math.isfinite(h[key])]
    return ([p[0] for p in pts], [p[1] for p in pts]) if pts else ([], [])


def _smoothed(values: list[float], weight: float = 0.8) -> list[float]:
    out, v = [], None
    for x in values:
        v = x if v is None else weight * v + (1 - weight) * x
        out.append(v)
    return out


def _last(history: list[dict], key: str):
    return next((h[key] for h in reversed(history) if h.get(key) is not None), None)


def plot(segments: list[dict], grad_clip: float | None = None) -> bytes:
    """The lineage's curves as a PNG: train loss, validation, learning rate, gradient
    norm, throughput, and which run is which. The clipping line is the newest run's."""
    grad_clip = grad_clip or segments[-1].get("grad_clip")
    from matplotlib.figure import Figure  # no pyplot: nothing is shown, no GUI backend

    fig = Figure(figsize=(14, 9.5), dpi=100, layout="constrained")
    axes = fig.subplots(3, 2, sharex=True)
    train_ax, val_ax = axes[0]
    lr_ax, grad_ax = axes[1]
    speed_ax, about_ax = axes[2]
    about_ax.remove()
    about_ax = fig.add_subplot(3, 2, 6)
    about_ax.axis("off")
    util_ax = speed_ax.twinx()

    offset, bands = 0, []
    for i, seg in enumerate(segments):
        h = seg["history"]
        steps = [e["step"] for e in h]
        end = seg["end"] if seg["end"] is not None else (steps[-1] if steps else 0)
        bands.append((offset, offset + end, seg["run"]))
        first = i == len(segments) - 1  # label curves once, on the newest run
        label = (lambda s: s) if first else (lambda s: None)  # noqa: E731

        x, y = _series(h, "loss", offset)
        train_ax.plot(x, y, color=COLOURS["loss"], lw=0.8, label=label("train"))
        train_ax.plot(x, _smoothed(y), color=COLOURS["smooth"], lw=1.8,
                      label=label("train, smoothed"))
        for key, name, mark in [("val_loss", "val", "o"), ("val_loss_ema", "val, EMA", "s"),
                                ("val_rollout", "rollout", "^"),
                                ("val_rollout_ema", "rollout, EMA", "v")]:
            x, y = _series(h, key, offset)
            if x:
                val_ax.plot(x, y, marker=mark, ms=3, lw=1.3, color=COLOURS[key],
                            label=label(name))
        x, y = _series(h, "lr", offset)
        lr_ax.plot(x, y, color=COLOURS["lr"], lw=1.8)
        x, y = _series(h, "grad_norm", offset)
        grad_ax.plot(x, y, color=COLOURS["grad_norm"], lw=1, label=label("mean"))
        x, y = _series(h, "grad_norm_max", offset)
        if x:
            grad_ax.plot(x, y, color=COLOURS["grad_norm"], lw=0.6, alpha=0.4, label=label("max"))
        x, y = _series(h, "clips_per_sec", offset)
        speed_ax.plot(x, y, color=COLOURS["clips_per_sec"], lw=1)
        x, y = _series(h, "gpu_util", offset)
        if x:
            util_ax.plot(x, y, color=COLOURS["gpu_util"], lw=0.6, alpha=0.6)
        offset += end

    # One shaded band per run, named on the top panels.
    for i, (lo, hi, run) in enumerate(bands):
        for ax in (train_ax, val_ax, lr_ax, grad_ax, speed_ax):
            if i % 2:
                ax.axvspan(lo, hi, color="#000000", alpha=0.04, lw=0)
            if i:
                ax.axvline(lo, color="#555555", lw=0.8, ls="--")
        for ax in (train_ax, val_ax):
            ax.text((lo + hi) / 2, 0.98, run, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color="#444444", in_layout=False)

    if grad_clip:
        grad_ax.axhline(grad_clip, color=COLOURS["clip"], lw=0.8, ls=":",
                        label=f"clip at {grad_clip:g}")
    train_ax.set_ylabel("train loss")
    val_ax.set_ylabel("validation loss")
    lr_ax.set_ylabel("learning rate")
    grad_ax.set_ylabel("gradient norm (before clipping)")
    speed_ax.set_ylabel("clips/s", color=COLOURS["clips_per_sec"])
    if util_ax.get_lines():
        util_ax.set_ylabel("GPU busy %", color=COLOURS["gpu_util"])
        util_ax.set_ylim(0, 105)
    else:
        util_ax.remove()  # no nvidia-smi: CPU, MPS
    speed_ax.set_ylim(bottom=0)
    for ax in (train_ax, val_ax, grad_ax):
        if any(len(line.get_xdata()) for line in ax.get_lines()):
            ax.set_yscale("log")
    lr_ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    for ax in (train_ax, val_ax, lr_ax, grad_ax, speed_ax):
        ax.grid(alpha=0.3, which="both")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    for ax in (lr_ax, speed_ax):
        ax.set_xlabel("step" + (" (from the start of the first run)" if len(bands) > 1 else ""))
    grad_ax.tick_params(labelbottom=True)
    grad_ax.set_xlabel(lr_ax.get_xlabel())

    about_ax.text(0, 1, _summary(segments, bands), va="top", ha="left", family="monospace",
                  fontsize=8.5, transform=about_ax.transAxes, in_layout=False)
    fig.suptitle(" -> ".join(b[2] for b in bands), fontsize=11, fontweight="bold")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def _summary(segments: list[dict], bands: list[tuple]) -> str:
    lines = ["lineage, oldest first:"]
    for seg, (lo, hi, run) in zip(segments, bands, strict=True):
        h = seg["history"]
        lines.append(f"  {run}")
        lines.append(f"    steps {lo:,}-{hi:,} ({hi - lo:,} of its own)")
        if not h:
            lines.append("    no history saved (a checkpoint from before it was kept)")
            continue
        last = [f"train {_last(h, 'loss'):.4f}"]
        for key, name in [("val_loss_ema", "val EMA"), ("val_rollout_ema", "rollout EMA")]:
            if (v := _last(h, key)) is not None:
                last.append(f"{name} {v:.4f}")
        lines.append("    last: " + ", ".join(last))
        if (lr := _last(h, "lr")) is not None:
            lines.append(f"    lr at the end {lr:.2e}")
    return "\n".join(lines)


def write(run_dir: Path, segments: list[dict]) -> Path:
    """history.json and losses.png into `run_dir`; returns the PNG's path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / JSON).write_text(json.dumps(segments))
    png = run_dir / PNG
    tmp = png.with_suffix(".tmp")
    tmp.write_bytes(plot(segments))
    tmp.replace(png)
    return png


# --- TensorBoard ---------------------------------------------------------------------

TB = "tb"  # the run folder's TensorBoard logdir: one sub-folder per run of the lineage

# history key -> TensorBoard tag. The prefix is the section the chart lands in.
TAGS = {
    "loss": "loss/train",
    "val_loss": "val/val", "val_loss_ema": "val/val_ema",
    "val_rollout": "val/rollout", "val_rollout_ema": "val/rollout_ema",
    "lr": "optim/lr", "grad_norm": "optim/grad_norm", "grad_norm_max": "optim/grad_norm_max",
    "grad_skipped": "optim/fp16_skipped_steps",
    "clips_per_sec": "speed/clips_per_sec", "tflops": "speed/tflops",
    "gpu_util": "speed/gpu_busy_pct", "gpu_mem_gb": "speed/gpu_mem_gb",
    "data_wait_pct": "speed/data_wait_pct",
}

# The "Custom Scalars" tab: curves that belong on one chart.
LAYOUT = {
    "training": {
        "validation: raw vs EMA": ["Multiline", [r"^val/val(_ema)?$"]],
        "rollout: raw vs EMA": ["Multiline", [r"^val/rollout(_ema)?$"]],
        "gradient norm: mean vs max": ["Multiline", [r"^optim/grad_norm(_max)?$"]],
    },
}


def board_name(index: int, run: str) -> str:
    """A run's sub-folder, numbered so TensorBoard lists the lineage oldest first."""
    return f"{index}-{run}"


def starts(segments: list[dict]) -> list[int]:
    """The step each segment starts at on the lineage's shared axis."""
    out, at = [], 0
    for seg in segments:
        out.append(at)
        steps = [h["step"] for h in seg["history"]]
        at += seg["end"] if seg["end"] is not None else (steps[-1] if steps else 0)
    return out


def board(logdir: Path, history: list[dict] = (), offset: int = 0):
    """A TensorBoard writer for one run, holding `history` already (steps shifted by
    `offset`, onto the lineage's axis). Left open, so a live run can keep adding."""
    from torch.utils.tensorboard import SummaryWriter  # needs the tensorboard package

    writer = SummaryWriter(str(logdir), flush_secs=20)
    writer.add_custom_scalars(LAYOUT)
    for entry in history:
        add(writer, entry, offset)
    return writer


def add(writer, entry: dict, offset: int = 0) -> None:
    """One log entry's numbers as scalars at its step on the lineage's axis."""
    for key, tag in TAGS.items():
        value = entry.get(key)
        if value is not None and math.isfinite(value):
            writer.add_scalar(tag, value, entry["step"] + offset, walltime=entry.get("time"))


def write_boards(root: Path, segments: list[dict]) -> None:
    """Every segment into root/<i>-<run>, replacing whatever `root` held: the events
    are rebuilt from the histories, which are the record."""
    import shutil

    shutil.rmtree(root, ignore_errors=True)
    for i, (seg, start) in enumerate(zip(segments, starts(segments), strict=True)):
        board(root / board_name(i, seg["run"]), seg["history"], start).close()


# --- command line --------------------------------------------------------------------


def load(path: Path) -> list[dict]:
    """A lineage from a checkpoint, a run folder or a history.json."""
    if path.is_dir():
        path = path / JSON if (path / JSON).exists() else path / "checkpoint.pt"
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return lineage_of(path)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("path", type=Path, help="a checkpoint, a run folder or a history.json")
    p.add_argument("--out", type=Path, help=f"where the PNG goes (default: {PNG} beside it)")
    p.add_argument("--log", action="append", default=[], metavar="RUN=FILE",
                   help="fill RUN's curves from its training log (repeatable)")
    p.add_argument("--tensorboard", type=Path, metavar="DIR",
                   help="also write the lineage as TensorBoard runs into DIR")
    p.add_argument("--runs", type=Path, action="append", default=[], metavar="DIR",
                   help="also look for parents saved on the Modal volume in DIR/<run>/ "
                        f"(default: {RUN_ROOTS[0]})")
    args = p.parse_args(argv)
    RUN_ROOTS[:0] = args.runs

    segments = load(args.path)
    for spec in args.log:
        run, _, file = spec.partition("=")
        match = [s for s in segments if s["run"] == run]
        if not match:
            raise SystemExit(f"no run {run!r} in the lineage: {[s['run'] for s in segments]}")
        parsed = parse_log(Path(file).read_text())
        end = match[0]["end"]
        match[0]["history"] = [h for h in parsed if end is None or h["step"] <= end]
    out = args.out or (args.path if args.path.is_dir() else args.path.parent) / PNG
    out.write_bytes(plot(segments))
    for s in segments:
        print(f"{s['run']}: {len(s['history'])} log entries, ended at step {s['end']}")
    print(f"wrote {out}")
    if args.tensorboard:
        write_boards(args.tensorboard, segments)
        print(f"wrote {len(segments)} runs into {args.tensorboard}; view with\n"
              f"  tensorboard --logdir {args.tensorboard}")


if __name__ == "__main__":
    main()
