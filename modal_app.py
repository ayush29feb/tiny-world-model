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
    attention: str = "full",  # or "factorized"; see DiTConfig
    causal: bool = False,  # block-causal in time, for a model that can be rolled forward
    actions: int = 0,  # 0 = unconditional; 3 conditions on the dino game's actions
    buttons: str = "",  # "" one vector per action; a layout ("gunner") one per button
    action_dropout: float = 0.1,
    guidance: float = 1.0,
    context_prob: float = 0.0,  # share of clips trained as a rollout step; see TrainConfig
    random_keys: float = 0.0,  # share of clips whose keys ignore the screen; see TrainConfig
    init_from: str = "",  # another run's checkpoint to start from, on the volume
    compile: bool = False,  # noqa: A002 - named after TrainConfig.compile
    num_workers: int = 2,
    config: str = "{}",
    game: str = "dino",  # "explore", "gunner", a "+" mix ("explore+gunner") or "all":
    # also sets the frame size and colours
) -> dict:
    """TrainConfig settings from the command line: the flags, then `config` over them."""
    overrides: dict = {
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "lr_decay": lr_decay,
        "compile": compile,
        "num_workers": num_workers,
        "action_dropout": action_dropout,
        "guidance": guidance,
        "context_prob": context_prob,
        "random_keys": random_keys,
        "init_from": init_from or None,
        "model": {
            "dim": dim,
            "depth": depth,
            "heads": heads,
            "positions": positions,
            "frames": frames,
            "attention": attention,
            "causal": causal,
            "actions": actions,
            "buttons": buttons,
        },
    }
    overrides["game"] = game
    if game in ("explore", "gunner") or game == "all" or "+" in game:  # 64 x 96, 16 colours
        # A 512-value colour token is wider than the model, so predict clean frames,
        # not velocity (see DiTConfig.predict).
        overrides["model"].update(height=64, width=96, channels=4, predict="data")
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
def run_training(run: str, overrides: dict) -> dict:
    """Train into <volume>/runs/<run>, resuming whatever is already there."""
    import torch

    from tiny_world_model.train import train

    cfg = build_config(run, overrides)
    run_dir = Path(cfg.checkpoint_dir)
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
    # "T4" is the cheapest and the only one measured: 115 clips/s at batch 64, but
    # only ~8% of its peak FLOPS, so bigger cards scale badly until that improves.
    # "A10" is the next step up; skip "L4", which has less bandwidth than a T4.
    gpu: str = "T4",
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
    attention: str = "full",  # or "factorized": cheaper per layer, less expressive
    # Block-causal attention in time: a tubelet-frame never sees a later one. Needed
    # for a world model that gets rolled forward, and the setting where conditioning
    # has to earn its keep. Causal in patch_t-frame steps, not frame by frame.
    causal: bool = False,
    # Condition on the keys pressed. 0 trains the unconditional model; for the dino
    # game pass 3, which is len(games.dino.Action) -- NOOP, JUMP and DUCK.
    actions: int = 0,
    # How an action becomes a vector: "" one learned vector per key combination; a
    # layout ("gunner", "controller", "explore", "dino") one per button, added up.
    buttons: str = "",
    action_dropout: float = 0.1,  # share of clips trained with no actions, for guidance
    guidance: float = 1.0,  # classifier-free guidance for the sample GIFs; 1 = off
    # Share of clips trained with a clean prefix, so the model can be rolled forward
    # one tubelet-frame at a time (flow.rollout). Pair with --causal.
    context_prob: float = 0.0,
    # Share of clips recorded with keys that ignore the screen. The bot's keys follow
    # the obstacles, so a model trained only on them learns its policy with the game.
    random_keys: float = 0.0,
    # Start from another run's weights rather than from scratch, e.g.
    # "/vol/runs/dino-dit256x12-rope/checkpoint.pt". Not a resume: step 0, new
    # optimizer, and the model may differ from the one that saved it.
    init_from: str = "",
    compile: bool = False,  # noqa: A002
    num_workers: int = 2,
    config: str = "{}",
    # "dino", or "explore" for the 16-colour explorer (sets the model to 64 x 96 with 4
    # colour planes; pass --actions 5, and --num-workers 4 with --cpu 6: a new map per
    # clip makes data ~2.5x dearer than dino's).
    game: str = "dino",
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
        attention=attention,
        causal=causal,
        actions=actions,
        buttons=buttons,
        action_dropout=action_dropout,
        guidance=guidance,
        context_prob=context_prob,
        random_keys=random_keys,
        init_from=init_from,
        compile=compile,
        num_workers=num_workers,
        config=config,
        game=game,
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
