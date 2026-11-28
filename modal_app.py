"""Submit a training run to a GPU on Modal, instead of babysitting a Colab notebook.

    modal setup                                     # once: log in to Modal
    modal run --detach modal_app.py --run my-run    # submit a job

`--detach` keeps the job running after the terminal closes; without it, Ctrl-C kills
it. Checkpoints and sample GIFs go to the `tiny-world-model` Modal volume under
`runs/<name>/`, so the same command run again resumes from the last checkpoint.

    modal app list                            # what is running, with app ids
    modal app logs ap-XXXX -f                 # follow a detached run
    modal app stop ap-XXXX                    # kill it
    modal volume ls tiny-world-model runs/my-run
    modal volume get tiny-world-model runs/my-run artifacts/   # bring the GIFs home

`modal run modal_app.py --help` lists the flags. They cover the knobs that get tuned;
anything else in TrainConfig goes through --config, as JSON merged over them:

    modal run --detach modal_app.py --run noisy --config '{"schedule": {"shift": 1.0}}'
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "tiny-world-model"
VOLUME_NAME = "tiny-world-model"
VOL = "/vol"  # where the volume is mounted inside the container
HOUR = 60 * 60

# Mirrors the "train" extra in pyproject.toml. pip's linux torch wheel is already a
# CUDA build, so nothing CUDA-specific is pinned here. No pygame, and no matplotlib:
# the live loss plot is a notebook thing, and a detached run only has its log.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.3", "numpy>=1.24", "pillow>=9")
    # The repo isn't pip-installed. These two packages are copied in at container
    # startup (copy=False), so editing them doesn't rebuild the ~3 GB torch image.
    .add_local_python_source("games", "tiny_world_model")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def build_overrides(
    steps: int = 20_000,
    batch_size: int = 64,
    lr: float = 1e-3,
    lr_decay: str = "wsd",
    dim: int = 128,
    depth: int = 8,
    heads: int = 4,
    positions: str = "rope",
    frames: int = 32,
    compile: bool = False,  # noqa: A002 - named after TrainConfig.compile
    num_workers: int = 2,
    config: str = "{}",
) -> dict:
    """TrainConfig settings from the command line: the flags, then `config` over them."""
    overrides: dict = {
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "lr_decay": lr_decay,
        "compile": compile,
        "num_workers": num_workers,
        "model": {
            "dim": dim,
            "depth": depth,
            "heads": heads,
            "positions": positions,
            "frames": frames,
        },
    }
    for key, value in json.loads(config).items():
        if isinstance(value, dict) and isinstance(overrides.get(key), dict):
            overrides[key].update(value)  # e.g. {"model": {"depth": 12}} keeps dim
        else:
            overrides[key] = value
    return overrides


def build_config(run: str, overrides: dict):
    """TrainConfig for `run`, checkpointing into the volume. Needs torch."""
    from tiny_world_model.dit import DiTConfig
    from tiny_world_model.flow import Schedule
    from tiny_world_model.train import TrainConfig

    overrides = dict(overrides)
    model = DiTConfig(**overrides.pop("model", {}))
    schedule = Schedule(**overrides.pop("schedule", {}))
    run_dir = str(Path(VOL) / "runs" / run)
    return TrainConfig(model=model, schedule=schedule, checkpoint_dir=run_dir, **overrides)


class GifMonitor:
    """Print each log line, and write the sample grids next to the checkpoint.

    The notebook's LiveMonitor updates a plot in place, which a detached job has
    nowhere to put; this keeps the GIFs and leaves the numbers in the log.
    """

    def __init__(self, run_dir: Path) -> None:
        from tiny_world_model.train import PrintMonitor

        self.run_dir = run_dir
        self.printer = PrintMonitor()

    def on_log(self, step: int, metrics: dict) -> None:
        self.printer.on_log(step, metrics)

    def on_samples(self, step: int, clips) -> None:
        from tiny_world_model.render import clips_to_gif

        path = self.run_dir / f"samples_{step:07d}.gif"
        path.write_bytes(clips_to_gif(clips))
        on = float(clips.float().mean())
        print(
            f"step {step:6d}  samples -> {path.name}  pixels on {on:.1%} "
            "(real clips: about 5%; near 50% means still noise)",
            flush=True,
        )
        # Background commits happen every few seconds anyway; this one makes the GIF
        # show up in `modal volume ls` at a predictable point.
        volume.commit()


# gpu, cpu and timeout are defaults here: the entrypoint sets them per submission.
@app.function(volumes={VOL: volume}, gpu="A10", cpu=4.0, timeout=24 * HOUR)
def run_training(run: str, overrides: dict) -> dict:
    """Train into <volume>/runs/<run>, resuming whatever is already there."""
    from tiny_world_model.train import train

    cfg = build_config(run, overrides)
    run_dir = Path(cfg.checkpoint_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run {run!r} -> {run_dir}", flush=True)

    train(cfg, monitor=GifMonitor(run_dir))
    volume.commit()
    return {
        "run_dir": str(run_dir),
        "steps": cfg.steps,
        "files": sorted(p.name for p in run_dir.iterdir()),
    }


@app.local_entrypoint()
def main(
    run: str = "dino-dit128-rope",
    # "T4" is the Colab GPU; "L4" is cheaper than "A10"; "H100" barely helps a 2.5M
    # parameter model. `modal run` prints what it starts and the dashboard link.
    gpu: str = "A10",
    cpu: float = 4.0,  # 2 data workers make far more clips than the GPU can train on
    timeout_hours: float = 24.0,  # Modal's maximum; a killed run resumes on re-submit
    steps: int = 20_000,
    batch_size: int = 64,
    lr: float = 1e-3,
    lr_decay: str = "wsd",
    dim: int = 128,
    depth: int = 8,
    heads: int = 4,
    positions: str = "rope",
    frames: int = 32,
    compile: bool = False,  # noqa: A002
    num_workers: int = 2,
    config: str = "{}",
) -> None:
    """Submit one training run and follow its log until it finishes."""
    overrides = build_overrides(
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        lr_decay=lr_decay,
        dim=dim,
        depth=depth,
        heads=heads,
        positions=positions,
        frames=frames,
        compile=compile,
        num_workers=num_workers,
        config=config,
    )
    print(f"submitting {run!r} on {gpu}: {json.dumps(overrides)}")
    result = run_training.with_options(
        gpu=gpu, cpu=cpu, timeout=round(timeout_hours * HOUR)
    ).remote(run, overrides)
    print(
        f"finished {result['steps']} steps; {len(result['files'])} files in "
        f"{result['run_dir']}\n"
        f"fetch them with: modal volume get {VOLUME_NAME} runs/{run} artifacts/"
    )
