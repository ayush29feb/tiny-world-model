"""Everything a training run is set by, grouped by what it controls.

These dataclasses are the schema. Runs are composed with Hydra from `configs/`: one
`train.yaml`, and config groups for the parts that come in kinds -- `game` (its clips
and the model shape they need), `task` (video or world) and `model` (sizes):

    python -m tiny_world_model.train game=gunner task=world model=dit512x12 \
        data.look=jungle optim.lr=3e-4 steps=60000

    cfg = compose(["game=gunner", "task=world"])        # the same, in Python

Things that come in kinds are named by `_target_` and built with Hydra's
`instantiate`: the game's training dataset and fixed-clip stream (`data.dataset`,
`data.stream`) and the task (`eval.task`), so adding a game or a task is a YAML file,
not another branch in the trainer. `TrainConfig()` with no Hydra at all is a dino
video run.

- `model` -- the network (tiny_world_model.dit.DiTConfig).
- `data` -- which game's clips, in which look, with how many random keys.
- `loss` -- what the model is trained to do: the noise levels, the clean-prefix share,
  the action dropout.
- `optim` -- the learning rate and its schedule, gradient clipping, the EMA.
- `eval` -- what the run is for (the task) and how it is watched: validation, samples.
- `checkpoint` -- where it saves, how often, how many it keeps, what it starts from.
- the run itself: steps, where to stop, batch size, device, precision, compile.

Checkpoints store `asdict(TrainConfig)`. `TrainConfig.from_dict` reads those back,
including the flat configs of checkpoints saved before the sections existed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tiny_world_model.dit import DiTConfig
from tiny_world_model.flow import Schedule


@dataclass
class DataConfig:
    # "dino" (48 x 128, black and white, 3 actions), "explore" (64 x 96, 16 colours,
    # 5), "gunner" (64 x 96, 16 colours, 12), or a mix of colour games through the
    # shared 20-key controller ("explore+gunner", "all"). The model must fit; see
    # tiny_world_model.data.
    game: str = "dino"
    # The world's look, where the game has several: "random" (each level its own),
    # "classic", or for the run-and-gun one biome ("jungle", ...).
    look: str = "random"
    # Share of clips whose keys ignore the screen. A bot's keys follow the screen, so
    # trained on it alone the model learns the bot's habits with the game.
    random_keys: float = 0.0
    seed: int = 0
    workers: int = 2  # DataLoader processes making clips
    # How to make the clips, as Hydra targets (partial: the trainer adds the seed and
    # clip_len). `dataset` is the training stream, an IterableDataset given
    # random_keys; `stream` the fixed clips for validation and samples. Set per game
    # by configs/game/*.yaml.
    dataset: Any = field(default_factory=lambda: {
        "_target_": "games.dino.dataset.DinoClips", "_partial_": True})
    stream: Any = field(default_factory=lambda: {
        "_target_": "games.dino.clip_stream", "_partial_": True})


@dataclass
class LossConfig:
    # Which noise levels training spends its steps on; see flow.Schedule.
    schedule: Schedule = field(default_factory=Schedule)
    # Share of clips trained as a rollout step: a clean prefix of 1..gt-1 tubelet-frames,
    # out of the loss, the rest at one noise level. Needed to roll a causal model forward.
    context_prob: float = 0.0
    # Share of clips whose actions are replaced by the null action, so classifier-free
    # guidance has an unconditional branch. Ignored without actions.
    action_dropout: float = 0.1


@dataclass
class OptimConfig:
    lr: float = 1e-3  # peak, reached at the end of warmup
    warmup_steps: int = 500
    # After warmup: "wsd" flat, then down to lr * min_lr_ratio over the last
    # cooldown_frac of the steps (extendable: raise `steps` and resume); "cosine" over
    # all the steps; "constant". Or "points": the rate drawn point by point in
    # `lr_points`, [[step, rate], ...], straight lines between them and flat beyond
    # the ends (warmup included: `lr` and `warmup_steps` are then not used).
    lr_decay: str = "wsd"
    lr_points: list[Any] = field(default_factory=list)
    min_lr_ratio: float = 0.1
    cooldown_frac: float = 0.2
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.999  # samples and validation use an EMA of the weights
    # Parameters `checkpoint.init_from` did not fill train at this many times the rate,
    # with no weight decay: at 1x a fresh action embedding shrank and stalled.
    fresh_param_lr_mult: float = 10.0
    # Stop the run when the logged loss is NaN or infinite this many log lines in a row
    # (fp16 overflows make the odd one, which the GradScaler skips), or at once when the
    # weights themselves are no longer finite. 0 never stops. A run that went NaN at a
    # rate too high kept training -- and billing -- for 2,900 steps on dead weights.
    nan_patience: int = 3


@dataclass
class EvalConfig:
    # What the run is for, a Hydra target (tiny_world_model/tasks.py): VideoTask
    # (whole clips from noise) or WorldTask (rolled forward from real frames, as
    # played). Set by configs/task/*.yaml.
    task: Any = field(default_factory=lambda: {
        "_target_": "tiny_world_model.tasks.VideoTask", "_partial_": True})
    log_every: int = 50
    val_every: int = 250  # 0 turns validation off
    val_clips: int = 32
    val_seed: int = 1  # a different seed from the training data
    sample_every: int = 1000
    sample_clips: int = 8
    sample_steps: int = 50  # Euler steps for clips from noise
    sample_seed: int = 1234  # the same noise every time, so samples are comparable
    sample_shift: float | None = None  # the sampling grid's shift; None = the schedule's
    guidance: float = 1.0  # classifier-free guidance for samples; 1 = off
    rollout_prompt: int = 8  # real frames a world-task rollout starts from
    rollout_steps: int = 4  # Euler steps per tubelet in a rollout, as played


@dataclass
class CheckpointConfig:
    dir: str | None = None  # None: no checkpoints, no resume
    every: int = 1000
    # Numbered copies kept beside checkpoint.pt, newest first: a loss spike is only
    # recoverable if a checkpoint from before it survives.
    keep: int = 5
    # Start from another run's checkpoint (its step count restarts at 0). Ignored once
    # `dir` holds a checkpoint of this run's own.
    init_from: str | None = None
    # What the new run carries over from init_from. "all": the weights, the optimizer's
    # state (AdamW's moments) and the EMA for every tensor whose name and shape match,
    # and the learning rate continues from the parent's last one instead of warming up
    # from 0 -- a continuation, not a shake. "weights": the weights only, a fresh
    # optimizer, EMA and warmup from 0 -- for when the task itself changes.
    carry: str = "all"
    # Continue from the parent's checkpoint_before_cooldown.pt when the parent had
    # already started cooling down: cooled weights restarted at a full rate lose what
    # the cooldown bought and bounce out of it (the run-to-run "shakes").
    from_before_cooldown: bool = True
    reset_ema: bool = False  # on resume, restart the EMA from the trained weights


@dataclass
class Phase:
    """One stretch of a training plan (`TrainConfig.phases`): it runs from the end of
    the phase before it to step `until`, with these settings in force; None leaves a
    setting as the rest of the config has it. Only settings that keep the shape of the
    weights can change, so the network is built once, in its final form, for the
    whole plan -- the plan's own model settings include everything any phase uses
    (model.causal=true if any phase is causal; the keys' vectors exist from step 0
    and get only the null key while `keys` is off)."""

    name: str = ""
    until: int = 0
    causal: bool | None = None  # the block-causal mask on or off
    keys: bool | None = None  # False: every clip trains (and validates) with no keys
    context_prob: float | None = None
    action_dropout: float | None = None
    random_keys: float | None = None
    look: str | None = None  # the game's look, where its data takes one
    task: str | None = None  # "video" or "world": how the phase is validated and sampled


@dataclass
class ProfileConfig:
    """torch.profiler over a few steps of the real loop, for when a run is slow.

    Off unless `at` is set: `profile.at=300` records steps 300 .. 300 + `steps` - 1
    after `warmup` steps that run under the profiler without being kept (it settles,
    and torch.compile has long finished by step ~100). Everything those steps do is in
    it -- the data loader, the compiled model, the optimizer, the EMA -- on the CPU and,
    on CUDA, the GPU. It writes into the run folder's profile/ (or ./profile without a
    checkpoint.dir): trace_step<N>.json, the timeline (open it in ui.perfetto.dev or
    chrome://tracing), and kernels_step<N>.txt, the ops by device time, which the log
    also prints. A traced step is slower than a plain one, so the window's clips/s is
    not a speed reading.
    """

    at: int | None = None  # the first step recorded; None: no profiling
    steps: int = 5  # steps recorded
    warmup: int = 2  # steps before `at` run under the profiler and thrown away
    record_shapes: bool = False  # each op's input shapes (bigger trace, slower)
    with_stack: bool = False  # Python stack per op (much bigger trace)


@dataclass
class TrainConfig:
    model: DiTConfig = field(default_factory=DiTConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    profile: ProfileConfig = field(default_factory=ProfileConfig)
    steps: int = 20_000  # the length of the learning-rate schedule
    # End this call at this step without changing the schedule; a later call carries on.
    stop_at: int | None = None
    batch_size: int = 64
    device: str | None = None  # None: cuda, else mps, else cpu
    amp: bool = True  # fp16 mixed precision on CUDA; ignored elsewhere
    compile: bool = False  # torch.compile: faster steps after a few minutes
    # A plan: phases that switch settings at given steps, for a curriculum in one run
    # (configs/plan/*.yaml). Empty: the settings above, the whole way.
    phases: list[Phase] = field(default_factory=list)

    @property
    def end(self) -> int:
        """The step this call trains up to."""
        return self.steps if self.stop_at is None else min(self.stop_at, self.steps)

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        """A config from `asdict` output -- nested, or the flat layout of checkpoints
        saved before the sections existed (see FLAT). Unknown keys are an error."""
        d = nest(d)
        sections = {name: _build(kind, d.pop(name, {})) for name, kind in SECTIONS.items()}
        phases = [p if isinstance(p, Phase) else Phase(**p) for p in d.pop("phases", [])]
        return cls(model=_build(DiTConfig, d.pop("model", {})), **sections, phases=phases, **d)


SECTIONS = {"data": DataConfig, "loss": LossConfig, "optim": OptimConfig,
            "eval": EvalConfig, "checkpoint": CheckpointConfig, "profile": ProfileConfig}

# Where each setting of the old flat TrainConfig lives now: old name -> (section, name).
FLAT = {
    "game": ("data", "game"), "look": ("data", "look"),
    "random_keys": ("data", "random_keys"), "data_seed": ("data", "seed"),
    "num_workers": ("data", "workers"),
    "context_prob": ("loss", "context_prob"), "action_dropout": ("loss", "action_dropout"),
    **{k: ("optim", k) for k in ("lr", "warmup_steps", "lr_decay", "lr_points", "min_lr_ratio",
                                 "cooldown_frac", "weight_decay", "grad_clip", "ema_decay",
                                 "fresh_param_lr_mult")},
    **{k: ("eval", k) for k in ("task", "log_every", "val_every", "val_clips", "val_seed",
                                "sample_every", "sample_clips", "sample_steps",
                                "sample_seed", "sample_shift", "guidance",
                                "rollout_prompt", "rollout_steps")},
    "checkpoint_dir": ("checkpoint", "dir"), "checkpoint_every": ("checkpoint", "every"),
    "keep_checkpoints": ("checkpoint", "keep"), "init_from": ("checkpoint", "init_from"),
    "reset_ema": ("checkpoint", "reset_ema"), "carry": ("checkpoint", "carry"),
    "from_before_cooldown": ("checkpoint", "from_before_cooldown"),
}


def nest(d: dict) -> dict:
    """Settings in their sections: flat names (FLAT, as the checkpoints before the
    sections and the command line use them) moved in; a top-level `schedule`
    belongs to `loss`."""
    d = {k: (dict(v) if k in SECTIONS and isinstance(v, dict) else v) for k, v in d.items()}
    for old, (section, name) in FLAT.items():
        if old in d:
            d.setdefault(section, {})[name] = d.pop(old)
    if "schedule" in d:
        d.setdefault("loss", {})["schedule"] = d.pop("schedule")
    return d


def _build(kind, values):
    """A dataclass from a dict of its fields, the nested ones too; an instance as is."""
    if not isinstance(values, dict):
        return values
    from tiny_world_model.tokenizer import Patching

    inner = {DiTConfig: {"patching": Patching}, LossConfig: {"schedule": Schedule}}
    values = {k: _build(inner.get(kind, {})[k], v) if k in inner.get(kind, {}) else v
              for k, v in values.items()}
    return kind(**values)


def merge(base: dict, over: dict) -> dict:
    """`over` on top of `base`, section by section: {"model": {"depth": 12}} keeps
    the model's other settings."""
    out = dict(base)
    for key, value in over.items():
        out[key] = (merge(out[key], value) if isinstance(value, dict)
                    and isinstance(out.get(key), dict) else value)
    return out


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def register() -> None:
    """Make TrainConfig the schema configs/train.yaml builds on ("train_schema")."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(name="train_schema", node=TrainConfig)


def compose(overrides: list[str] | tuple[str, ...] = ()) -> TrainConfig:
    """configs/train.yaml with Hydra `overrides` ("game=gunner", "optim.lr=3e-4"), as
    a TrainConfig -- what `python -m tiny_world_model.train` would train."""
    from hydra import compose as hydra_compose
    from hydra import initialize_config_dir
    from omegaconf import OmegaConf

    register()
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        return OmegaConf.to_object(hydra_compose("train", overrides=list(overrides)))
