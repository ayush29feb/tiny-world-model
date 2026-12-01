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
    python modal_board.py my-run                              # its curves, live, in TensorBoard

The run's settings are Hydra overrides of configs/train.yaml, composed here on your
machine (so a typo fails before a GPU is rented) and sent to the container whole:

    modal run --detach modal_app.py --run jungle-512 --gpu H100 --cpu 12 \
        --overrides "game=gunner task=world model=dit512x12 optim.lr=3e-4 steps=60000 \
                     data.workers=11 compile=true checkpoint.keep=30"

`python -m tiny_world_model.train --cfg job <overrides>` prints what they compose to.
"""

from __future__ import annotations

import shlex
from pathlib import Path

import modal

APP_NAME = "tiny-world-model"
VOLUME_NAME = "tiny-world-model"
VOL = "/vol"  # where the volume is mounted inside the container
HOUR = 60 * 60

# Mirrors the "train" extra in pyproject.toml. pip's linux torch wheel is already a
# CUDA build, so nothing CUDA-specific is pinned here. No pygame.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch>=2.3", "numpy>=1.24", "pillow>=9")
    # Its own layer, so adding it didn't rebuild the torch one. The container only
    # instantiates (data and task targets); composing happens on your machine.
    .uv_pip_install("hydra-core>=1.3")
    # For the run's curves (history.py): TensorBoard events in runs/<run>/tb, live
    # (watch them with modal_board.py), and losses.png at every checkpoint.
    .uv_pip_install("matplotlib>=3.7", "tensorboard>=2.14")
    # The repo isn't pip-installed. These two packages are copied in at container
    # startup (copy=False), so editing them doesn't rebuild the ~3 GB torch image.
    .add_local_python_source("games", "tiny_world_model")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def compose(run: str, overrides: str) -> dict:
    """configs/train.yaml with these Hydra `overrides` (one string, split like a shell
    line), checkpointing into the volume's runs/<run>: a plain dict, ready to send."""
    from dataclasses import asdict

    from tiny_world_model.config import compose as compose_config

    cfg = compose_config([*shlex.split(overrides), f"checkpoint.dir={VOL}/runs/{run}"])
    return asdict(cfg)


class GifMonitor:
    """Print each log line, and write the sample grids next to the checkpoint.

    The notebook's LiveMonitor updates a plot in place, which a detached job has
    nowhere to put; this keeps the GIFs. The curves are the trainer's TensorBoard
    events and losses.png (modal_board.py shows them live).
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
        from tiny_world_model.train import describe_samples

        path.write_bytes(clips_to_gif(clips))
        print(f"step {step:6d}  samples -> {path.name}  {describe_samples(clips)}", flush=True)
        # Background commits happen every few seconds anyway; this one makes the GIF
        # show up in `modal volume ls` at a predictable point.
        volume.commit()


# cpu and timeout here are defaults the entrypoint overrides per submission. `gpu` is
# different: Modal checks the account's GPU entitlement against *this* value when the
# app is created, before --gpu/with_options applies, so it has to be the least
# demanding GPU we would ever ask for.
@app.function(volumes={VOL: volume}, gpu="T4", cpu=4.0, timeout=24 * HOUR)
def run_training(run: str, settings: dict) -> dict:
    """Train into <volume>/runs/<run>, resuming whatever is already there."""
    import torch

    from tiny_world_model.config import TrainConfig
    from tiny_world_model.train import train

    cfg = TrainConfig.from_dict(settings)
    run_dir = Path(cfg.checkpoint.dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    # Name the card: --gpu is applied with with_options, so this is the only way to
    # confirm the job actually landed on what was asked for.
    card = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA"
    print(f"run {run!r} on {card} -> {run_dir}", flush=True)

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
    # Measured: T4 115 clips/s at width 128; A100-40GB 169 and H100 ~490 at 512 x 12
    # causal -- the H100 does the most steps per dollar there.
    gpu: str = "T4",
    cpu: float = 4.0,  # give the data workers (data.workers) a core each, plus one
    timeout_hours: float = 24.0,  # Modal's maximum; a killed run resumes on re-submit
    # Hydra overrides of configs/train.yaml, e.g. "game=gunner task=world
    # model=dit512x12 optim.lr=3e-4 steps=60000". Empty: the default dino run.
    overrides: str = "",
    # Wait here for the run to finish (and stream its log). Off by default: a call
    # made with .remote() belongs to this process, and when it went quiet -- the
    # laptop lid closed, the Mac asleep -- Modal cancelled the run (twice, at step
    # 21,450 of 31,000 the second time), --detach or not. A spawned call belongs to
    # the app, which --detach keeps alive without us.
    wait: bool = False,
) -> None:
    """Submit one training run. Follow it with `modal app logs <app id> -f`."""
    import json

    settings = compose(run, overrides)
    print(f"submitting {run!r} on {gpu}: {overrides or '(defaults)'}\n{json.dumps(settings)}")
    fn = run_training.with_options(gpu=gpu, cpu=cpu, timeout=round(timeout_hours * HOUR))
    if not wait:
        call = fn.spawn(run, settings)
        print(f"started {run!r} as call {call.object_id}; it runs on without this terminal "
              f"(with --detach). Follow it: modal app logs <the app id above> -f\n"
              f"fetch its files with: modal volume get {VOLUME_NAME} runs/{run} artifacts/")
        return
    result = fn.remote(run, settings)
    print(
        f"finished {result['steps']} steps; {len(result['files'])} files in "
        f"{result['run_dir']}\n"
        f"fetch them with: modal volume get {VOLUME_NAME} runs/{run} artifacts/"
    )
