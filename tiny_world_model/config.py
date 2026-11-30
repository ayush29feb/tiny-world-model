"""Everything a training run is set by, grouped by what it controls.

    TrainConfig(
        model=DiTConfig(dim=512, depth=12, heads=8, causal=True, actions=12),
        data=DataConfig(game="gunner", look="jungle", random_keys=0.5),
        loss=LossConfig(context_prob=0.5),
        optim=OptimConfig(lr=3e-4),
        steps=60_000,
    )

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
    # all the steps; "constant".
    lr_decay: str = "wsd"
    min_lr_ratio: float = 0.1
    cooldown_frac: float = 0.2
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.999  # samples and validation use an EMA of the weights
    # Parameters `checkpoint.init_from` did not fill train at this many times the rate,
    # with no weight decay: at 1x a fresh action embedding shrank and stalled.
    fresh_param_lr_mult: float = 10.0


@dataclass
class EvalConfig:
    # What the run is for (tiny_world_model/tasks.py): "video" (whole clips from
    # noise), "world" (rolled forward from real frames, as played), or "auto" (world
    # for a causal model trained on clean prefixes).
    task: str = "auto"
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
    # Start from another run's weights (not a resume: new step count, optimizer, EMA).
    # Ignored once `dir` holds a checkpoint of this run's own.
    init_from: str | None = None
    reset_ema: bool = False  # on resume, restart the EMA from the trained weights


@dataclass
class TrainConfig:
    model: DiTConfig = field(default_factory=DiTConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    steps: int = 20_000  # the length of the learning-rate schedule
    # End this call at this step without changing the schedule; a later call carries on.
    stop_at: int | None = None
    batch_size: int = 64
    device: str | None = None  # None: cuda, else mps, else cpu
    amp: bool = True  # fp16 mixed precision on CUDA; ignored elsewhere
    compile: bool = False  # torch.compile: faster steps after a few minutes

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
        return cls(model=_build(DiTConfig, d.pop("model", {})), **sections, **d)


SECTIONS = {"data": DataConfig, "loss": LossConfig, "optim": OptimConfig,
            "eval": EvalConfig, "checkpoint": CheckpointConfig}

# Where each setting of the old flat TrainConfig lives now: old name -> (section, name).
FLAT = {
    "game": ("data", "game"), "look": ("data", "look"),
    "random_keys": ("data", "random_keys"), "data_seed": ("data", "seed"),
    "num_workers": ("data", "workers"),
    "context_prob": ("loss", "context_prob"), "action_dropout": ("loss", "action_dropout"),
    **{k: ("optim", k) for k in ("lr", "warmup_steps", "lr_decay", "min_lr_ratio",
                                 "cooldown_frac", "weight_decay", "grad_clip", "ema_decay",
                                 "fresh_param_lr_mult")},
    **{k: ("eval", k) for k in ("task", "log_every", "val_every", "val_clips", "val_seed",
                                "sample_every", "sample_clips", "sample_steps",
                                "sample_seed", "sample_shift", "guidance",
                                "rollout_prompt", "rollout_steps")},
    "checkpoint_dir": ("checkpoint", "dir"), "checkpoint_every": ("checkpoint", "every"),
    "keep_checkpoints": ("checkpoint", "keep"), "init_from": ("checkpoint", "init_from"),
    "reset_ema": ("checkpoint", "reset_ema"),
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
