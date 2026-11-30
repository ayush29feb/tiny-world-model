"""Training loop for the flow-matching DiT on clips generated on the fly.

    from tiny_world_model.train import TrainConfig, train
    train(TrainConfig(steps=20_000, checkpoint_dir="/content/drive/MyDrive/twm/run1"))

Every `log_every` steps it reports the loss and throughput, and every
`sample_every` steps it generates clips from noise with the EMA weights. Pass
`monitor=` an object with `on_log(step, metrics)` and `on_samples(step, clips)`
methods to receive them (see tiny_world_model.notebook.LiveMonitor for Colab).

With `checkpoint_dir` set, it saves a checkpoint every `checkpoint_every` steps
and resumes from it automatically, so a dropped Colab session only loses the
steps since the last save. The newest `keep_checkpoints` saves are also kept under
numbered names, to rewind to when a run goes wrong.

To train longer than planned, raise `steps` and call `train` again with the same
`checkpoint_dir`. With the default "wsd" learning rate (flat, then a cooldown over
the last 20% of steps) it goes back to the copy saved when the cooldown began,
trains on at the full rate, and cools down again at the new end.
"""

from __future__ import annotations

import copy
import itertools
import math
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tiny_world_model.dit import DiT, DiTConfig
from tiny_world_model.flow import Schedule, flow_matching_loss, sample, validation_loss


@dataclass
class TrainConfig:
    model: DiTConfig = field(default_factory=DiTConfig)
    steps: int = 20_000
    # End this call at this step and leave the schedule alone: the lr still follows
    # `steps`, so a later call without it carries on exactly where this one stopped.
    # For runs of several sizes on one schedule, compared at the same step.
    stop_at: int | None = None
    batch_size: int = 64  # width-128 matmuls are small; bigger batches keep a GPU busier
    lr: float = 1e-3  # peak learning rate, reached at the end of warmup
    warmup_steps: int = 500
    # After warmup:
    #   "wsd"      (warmup-stable-decay) stays at lr, then in the last cooldown_frac of
    #              the steps falls linearly to lr * min_lr_ratio. Extendable: a run that
    #              finished can be continued by raising `steps` (see `train`).
    #   "cosine"   decays from lr to lr * min_lr_ratio over all the steps after warmup.
    #   "constant" stays at lr.
    lr_decay: str = "wsd"
    min_lr_ratio: float = 0.1
    cooldown_frac: float = 0.2
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.999  # samples come from an exponential moving average of weights
    reset_ema: bool = False  # on resume, restart the EMA from the trained weights
    amp: bool = True  # fp16 mixed precision on CUDA; ignored elsewhere
    compile: bool = False  # torch.compile the model: faster steps, a few minutes to compile

    # Which noise levels training uses; see tiny_world_model.flow.Schedule.
    schedule: Schedule = field(default_factory=Schedule)
    # Share of training clips whose action sequence is replaced by the null action.
    # Ignored unless the model is action-conditioned. This is what gives `guidance`
    # an unconditional branch to steer away from at sampling time.
    action_dropout: float = 0.1
    # Share of clips trained as a rollout step: a clean prefix of 1..gt-1
    # tubelet-frames, out of the loss, the rest at one noise level. 0 trains every
    # clip at a single noise level, as before. Needed for `flow.rollout`; meant for a
    # causal model. See `flow.flow_matching_loss`.
    context_prob: float = 0.0
    # Share of training clips whose keys ignore the screen (games.dino.rollout). The
    # bot's keys follow the obstacles, so without these the model learns its policy
    # with the game. The validation clips stay bot-only, so val losses remain
    # comparable with every earlier run.
    random_keys: float = 0.0

    # Which game's clips to train on: "dino" (48 x 128, black and white, 3 actions),
    # "explore" (64 x 96, 16 colours, 5 actions), "gunner" (64 x 96, 16 colours, 12
    # key combinations), or a mix of colour games ("explore+gunner", "skyraid+glide",
    # "all": keys from one shared controller, 20 combinations). The model must match;
    # see GAMES and MIXED.
    game: str = "dino"
    # The run-and-gun's worlds: "random" (each level its own look and physics),
    # "classic" (the hand-made look and one set of physics, nothing hidden per world),
    # or one classic biome everywhere ("jungle", "desert", "snow", "fortress").
    look: str = "random"
    data_seed: int = 0
    num_workers: int = 2

    log_every: int = 50
    sample_every: int = 1000
    sample_clips: int = 8
    sample_steps: int = 50
    sample_seed: int = 1234  # the same noise every time, so you can watch samples improve
    sample_shift: float | None = None  # shift of the sampling time grid; None = schedule's
    guidance: float = 1.0  # classifier-free guidance for samples; 1 = off, 2-3 is typical

    # Validation loss on fixed clips, fixed noise and evenly spaced noise levels. Unlike
    # the training loss it doesn't depend on the schedule, so runs can be compared.
    val_every: int = 250  # 0 turns it off
    val_clips: int = 32
    val_seed: int = 1  # a different seed from training data

    # Start from another run's weights instead of from scratch. Not a resume: the
    # step counter, the optimizer and the schedule all start at zero, and the model
    # may differ from the one that saved it -- which is the point. A conditioned
    # model inherits an unconditional one this way, so the only thing it has to
    # learn is what the actions mean, rather than how to draw the game again.
    # Ignored once `checkpoint_dir` holds a checkpoint of this run's own.
    init_from: str | None = None
    # Parameters `init_from` did not fill are training from scratch beside weights
    # that are already converged, and sharing their rate is not neutral: measured on
    # the action embedding, at 1x it *shrank* (weight decay beating the gradient) and
    # action sensitivity stalled at 0.4%, while at 10x with no decay it grew 2.5x and
    # sensitivity reached 1.6% in fewer steps. Set to 1.0 for one rate throughout.
    fresh_param_lr_mult: float = 10.0

    checkpoint_dir: str | None = None
    checkpoint_every: int = 1000
    # Numbered copies kept beside checkpoint.pt, newest first; 0 keeps none.
    # checkpoint.pt is overwritten every save, so without these a run that goes wrong
    # has nothing to rewind to: by the time a loss spike shows up in the validation
    # loss, the checkpoint from before it has already been overwritten.
    keep_checkpoints: int = 5
    device: str | None = None


class PrintMonitor:
    """Default monitor: print a line per log, and a note when samples are made."""

    def on_log(self, step: int, metrics: dict) -> None:
        gpu = ""
        if "gpu_util" in metrics:
            gpu += f"  GPU busy {metrics['gpu_util']:.0f}%"
        if "gpu_mem_gb" in metrics:
            gpu += f"  {metrics['gpu_mem_gb']:.1f} GB"
        if "val_loss" in metrics:
            gpu += f"  val {metrics['val_loss']:.4f} (EMA {metrics['val_loss_ema']:.4f})"
        print(
            f"step {step:6d}  loss {metrics['loss']:.4f}  "
            f"{metrics['clips_per_sec']:.0f} clips/s  {metrics['tflops']:.1f} TFLOPS  "
            f"lr {metrics['lr']:.2e}{gpu}",
            flush=True,
        )

    def on_samples(self, step: int, clips: torch.Tensor) -> None:
        print(f"step {step:6d}  generated {len(clips)} clips  {describe_samples(clips)}",
              flush=True)


def describe_samples(clips) -> str:
    """One line on whether samples look like data yet. Black and white: the share of
    pixels on (real clips ~5%; ~50% is still noise). Colour: how many of the 16
    colours appear, and how much of the picture the commonest one covers."""
    clips = torch.as_tensor(clips)
    if clips.dtype == torch.bool:
        return f"pixels on {clips.float().mean():.1%} (real clips: about 5%; near 50% is noise)"
    counts = torch.bincount(clips.flatten().long(), minlength=16)
    return (f"{int((counts > 0).sum())} colours, commonest covers "
            f"{counts.max() / counts.sum():.0%} (noise spreads evenly over all 16)")


# What each game's clips are, which the model's shape has to match.
GAMES = {
    "dino": {"height": 48, "width": 128, "channels": 1, "actions": 3},
    "explore": {"height": 64, "width": 96, "channels": 4, "actions": 5},
    "gunner": {"height": 64, "width": 96, "channels": 4, "actions": 12},
}
# Several at once, one model, its keys the shared controller (games/controller.py): a
# d-pad and buttons A and B, 20 combinations, the same tokens in every game. Any
# "+"-joined list of games.registry.MIX ("explore+gunner", "skyraid+glide"), or "all".
MIXED = {"height": 64, "width": 96, "channels": 4, "actions": 20}


def is_mix(game: str) -> bool:
    return game == "all" or "+" in game


def game_shape(game: str) -> dict:
    if is_mix(game):
        from games.mixed import parse

        parse(game)  # unknown names fail here, before any GPU starts
        return MIXED
    if game not in GAMES:
        raise ValueError(f"game must be one of {sorted(GAMES)}, a '+' mix, or 'all'; got {game!r}")
    return GAMES[game]


def check_game(cfg: TrainConfig) -> None:
    """Refuse a model whose frame shape or actions don't fit the game's clips."""
    want, m = game_shape(cfg.game), cfg.model
    wrong = [f"{k}={getattr(m, k)} (the game needs {v})" for k, v in want.items()
             if getattr(m, k) != v and not (k == "actions" and m.actions == 0)]
    if wrong:
        raise ValueError(f"model doesn't fit {cfg.game!r} clips: " + ", ".join(wrong))


def game_dataset(cfg: TrainConfig, seed: int):
    """The training stream for cfg.game. Clips have one more frame than actions."""
    if cfg.game == "explore":
        from games.explore.dataset import ExploreClips

        return ExploreClips(seed=seed, clip_len=cfg.model.frames - 1, random_keys=cfg.random_keys)
    if is_mix(cfg.game):
        from games.mixed import parse
        from games.mixed_dataset import MixedClips

        return MixedClips(seed=seed, clip_len=cfg.model.frames - 1, random_keys=cfg.random_keys,
                          games=parse(cfg.game))
    if cfg.game == "gunner":
        from games.gunner.dataset import GunnerClips

        return GunnerClips(seed=seed, clip_len=cfg.model.frames - 1, random_keys=cfg.random_keys,
                           look=cfg.look)
    from games.dino.dataset import DinoClips

    return DinoClips(seed=seed, clip_len=cfg.model.frames - 1, random_keys=cfg.random_keys)


def game_clips(cfg: TrainConfig, seed: int, n: int) -> list:
    """The first `n` clips of cfg.game's stream for `seed`: fixed validation clips and
    the keys the sample GIFs ask for. Dino's are bot-only; the explorer's are its
    usual half-random mix (its data has no bot-only past to stay comparable with)."""
    if is_mix(cfg.game):
        from games.mixed import interleaved, parse  # each game in turn

        clips = interleaved(seed, clip_len=cfg.model.frames - 1, games=parse(cfg.game))
        return list(itertools.islice(clips, n))
    if cfg.game == "explore":
        from games.explore.rollout import clip_stream
    elif cfg.game == "gunner":
        from games.gunner.rollout import clip_stream

        clips = clip_stream(seed, clip_len=cfg.model.frames - 1, look=cfg.look)
        return list(itertools.islice(clips, n))
    else:
        from games.dino import clip_stream
    return list(itertools.islice(clip_stream(seed, clip_len=cfg.model.frames - 1), n))


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


LR_DECAYS = ("wsd", "cosine", "constant")


def cooldown_start(cfg: TrainConfig) -> int:
    """The step where a "wsd" schedule starts to cool down (cfg.steps for others)."""
    if cfg.lr_decay != "wsd":
        return cfg.steps
    return max(cfg.steps - round(cfg.cooldown_frac * cfg.steps), cfg.warmup_steps)


def _lr_at(step: int, cfg: TrainConfig) -> float:
    """The learning rate for `step` (0-based): linear warmup to cfg.lr, then cfg.lr_decay."""
    if cfg.lr_decay not in LR_DECAYS:
        raise ValueError(f"lr_decay must be one of {LR_DECAYS}, got {cfg.lr_decay!r}")
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    low = cfg.lr * cfg.min_lr_ratio
    if cfg.lr_decay == "constant":
        return cfg.lr
    if cfg.lr_decay == "wsd":
        start = cooldown_start(cfg)
        if step < start:
            return cfg.lr
        progress = min((step + 1 - start) / max(cfg.steps - start, 1), 1.0)
        return cfg.lr + (low - cfg.lr) * progress
    decay_steps = max(cfg.steps - cfg.warmup_steps, 1)
    progress = min((step + 1 - cfg.warmup_steps) / decay_steps, 1.0)
    return low + (cfg.lr - low) * 0.5 * (1 + math.cos(math.pi * progress))


# Learning-rate settings added after the first checkpoints, and what those used.
_LEGACY_LR_SETTINGS = {"lr_decay": "constant", "min_lr_ratio": 0.1, "cooldown_frac": 0.2}
_LR_KEYS = ("steps", "lr", "warmup_steps", "lr_decay", "min_lr_ratio", "cooldown_frac")


def _saved_plan(saved_cfg: dict, cfg: TrainConfig) -> TrainConfig:
    """The learning-rate plan a checkpoint was trained under."""
    return replace(
        cfg, **{k: saved_cfg.get(k, _LEGACY_LR_SETTINGS.get(k, getattr(cfg, k))) for k in _LR_KEYS}
    )


def ema_decay_at(updates: int, max_decay: float) -> float:
    """EMA decay after `updates` updates: low at first, rising to `max_decay`.

    A fixed 0.999 from step 0 keeps 0.999^n of the untrained model, which is still
    37% after 1,000 steps. That model's output layer starts at zero, so the EMA
    predicts velocities that are far too small and samples stay close to the starting
    noise. Warming up the decay makes the EMA follow training closely at first.
    """
    return min(max_decay, (1 + updates) / (10 + updates))


@torch.no_grad()
def _update_ema(ema: DiT, model: DiT, decay: float) -> None:
    # One batched operation over all weight tensors, not one GPU launch per tensor.
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)


def gpu_stats(device: str) -> dict:
    """How busy the GPU was recently (nvidia-smi) and peak memory PyTorch allocated."""
    if device != "cuda":
        return {}
    stats = {"gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=True,
        ).stdout
        stats["gpu_util"] = float(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass  # no nvidia-smi: report memory only
    return stats


def _checkpoint_path(cfg: TrainConfig) -> Path | None:
    return Path(cfg.checkpoint_dir) / "checkpoint.pt" if cfg.checkpoint_dir else None


BEFORE_COOLDOWN = "checkpoint_before_cooldown.pt"
SNAPSHOT = re.compile(r"^checkpoint_step(\d+)\.pt$")


def snapshots(run_dir: Path) -> list[Path]:
    """The numbered checkpoints in a run folder, oldest first."""
    found = [
        (int(m.group(1)), p)
        for p in run_dir.glob("checkpoint_step*.pt")
        if (m := SNAPSHOT.match(p.name))
    ]
    return [p for _, p in sorted(found)]


def archive_checkpoint(ckpt: Path, step: int, keep: int) -> Path | None:
    """Copy the checkpoint just saved to checkpoint_step<step>.pt, keeping `keep` newest.

    Copied after the real save rather than renaming before it, so checkpoint.pt is
    never briefly absent: a run killed mid-archive still resumes. To rewind a run,
    copy one of these over checkpoint.pt and start it again.
    """
    if keep <= 0:
        return None
    kept = ckpt.parent / f"checkpoint_step{step}.pt"
    shutil.copyfile(ckpt, kept)
    for old in snapshots(ckpt.parent)[:-keep]:
        old.unlink()
    return kept


def _pick_resume(ckpt: Path, cfg: TrainConfig, device) -> tuple[dict, Path]:
    """Load the checkpoint to resume, rewinding to before the cooldown if the run grew.

    A "wsd" run that has started (or finished) its cooldown has a low learning rate.
    If `steps` is then raised, the new plan wants the full learning rate again at that
    step. Instead of jumping back up from the cooled-down weights, resume from the copy
    saved when the cooldown began, keep training at the full rate, and cool down again
    at the new end. The cooled-down checkpoint is kept as checkpoint_cooled_step<N>.pt
    -- a name of its own, so `keep_checkpoints` pruning cannot delete it.
    """
    state = torch.load(ckpt, map_location=device, weights_only=False)
    old = _saved_plan(state["config"], cfg)
    step = state["step"]
    grew = cfg.steps > old.steps
    if old.lr_decay == "wsd" and step > cooldown_start(old) and grew:
        before = ckpt.parent / BEFORE_COOLDOWN
        if before.exists():
            earlier = torch.load(before, map_location=device, weights_only=False)
            if earlier["step"] <= cooldown_start(cfg):
                kept = ckpt.parent / f"checkpoint_cooled_step{step}.pt"
                # Copied, not moved: checkpoint.pt stays until the next save replaces it,
                # so a crash before then just rewinds again.
                shutil.copyfile(ckpt, kept)
                print(
                    f"steps raised {old.steps} -> {cfg.steps}: rewinding from step {step} "
                    f"(cooling down) to step {earlier['step']} (before cooldown). "
                    f"The cooled-down weights are kept in {kept.name}.",
                    flush=True,
                )
                return earlier, before
    was, now = _lr_at(step, old), _lr_at(step, cfg)
    if step < cfg.steps and abs(now - was) > 0.1 * was:
        print(
            f"warning: the learning rate at step {step} changes from {was:.2e} to {now:.2e} "
            "because the learning-rate settings changed since this checkpoint.",
            flush=True,
        )
    return state, ckpt


# Model settings added after the first checkpoints were saved, and what those older
# checkpoints used. A checkpoint without a setting was trained with this value.
_LEGACY_MODEL_SETTINGS = {
    "positions": "learned",
    "rope_theta": 100.0,
    "attention": "full",
    "actions": 0,
    "causal": False,
    "channels": 1,
    "predict": "velocity",
}


def check_same_model(saved: dict, current: DiTConfig, path: Path) -> None:
    """Refuse to resume a checkpoint that was trained with a different model.

    Loading weights into a different architecture either fails with a confusing
    error, or worse, succeeds silently (learned and "both" positions share weight
    names).
    """
    now = asdict(current)
    differences = [
        f"{key}: checkpoint has {saved.get(key, _LEGACY_MODEL_SETTINGS.get(key))!r}, "
        f"config has {value!r}"
        for key, value in now.items()
        if saved.get(key, _LEGACY_MODEL_SETTINGS.get(key)) != value
    ]
    if differences:
        raise ValueError(
            f"{path} was trained with a different model, so it can't be resumed:\n  "
            + "\n  ".join(differences)
            + "\nUse a new checkpoint_dir to start a fresh run, or match the config."
        )


def save_checkpoint(
    path: Path,
    step: int,
    model,
    ema,
    opt,
    scaler,
    cfg: TrainConfig,
    ema_updates: int,
    fresh: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    # Write, then rename: a runtime killed mid-save leaves the previous checkpoint intact.
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "ema_updates": ema_updates,
            "fresh_params": fresh or [],
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "config": asdict(cfg),
        },
        tmp,
    )
    tmp.replace(path)


def seed_from_checkpoint(model: DiT, ema: DiT, path: Path) -> list[str]:
    """Copy another run's weights into this model, and say what did not fit.

    Every tensor the checkpoint holds must have a place in this model, or the two
    are not related closely enough for this to mean anything and it raises. Tensors
    this model has and the checkpoint does not -- an action embedding, say -- keep
    their fresh init, and their names are returned so the caller can report them.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected:
        raise ValueError(
            f"{path} was saved by a different model: it has weights this one has no "
            f"place for ({', '.join(sorted(unexpected))})"
        )
    ema.load_state_dict(model.state_dict())
    return sorted(missing)


def param_groups(model: DiT, fresh: list[str], cfg: TrainConfig) -> list[dict]:
    """One group, or two when some parameters are training from scratch.

    The fresh ones get `fresh_param_lr_mult` times the rate and no weight decay. The
    group order is fixed -- fresh first -- so a resumed optimizer state lines up.
    """
    named = dict(model.named_parameters())
    chosen = [named[name] for name in fresh if name in named]
    if not chosen or cfg.fresh_param_lr_mult == 1.0:
        return [{"params": list(model.parameters()), "lr_mult": 1.0}]
    rest = [p for n, p in named.items() if n not in set(fresh)]
    return [
        {"params": chosen, "lr_mult": cfg.fresh_param_lr_mult, "weight_decay": 0.0},
        {"params": rest, "lr_mult": 1.0},
    ]


def train(cfg: TrainConfig | None = None, monitor=None) -> DiT:
    """Train and return the EMA model."""
    cfg = cfg or TrainConfig()
    from games.gunner.game import THEMES

    if cfg.look not in THEMES or (cfg.look != "random" and cfg.game != "gunner"):
        raise ValueError(f"look {cfg.look!r}: 'random', or for the run-and-gun one of {THEMES}")
    monitor = monitor or PrintMonitor()
    device = cfg.device or default_device()
    use_amp = cfg.amp and device == "cuda"

    model = DiT(cfg.model).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start, ema_updates, fresh = 0, 0, []
    state = None
    ckpt = _checkpoint_path(cfg)
    if ckpt is not None and ckpt.exists():
        state, loaded = _pick_resume(ckpt, cfg, device)
        check_same_model(state["config"]["model"], cfg.model, loaded)
        model.load_state_dict(state["model"])
        scaler.load_state_dict(state["scaler"])
        start = state["step"]
        # Which parameters started from scratch is a property of the run, not of this
        # invocation, so it rides in the checkpoint and survives every resume.
        fresh = state.get("fresh_params", [])
        # Checkpoints from before the EMA warmup have no "ema_updates", and their EMA
        # still holds a large share of the untrained model. Restart it from the
        # trained weights instead.
        if cfg.reset_ema or "ema_updates" not in state:
            ema.load_state_dict(state["model"])
            why = "asked to" if cfg.reset_ema else "checkpoint predates EMA warmup"
            print(f"resumed from {loaded} at step {start}; EMA restarted ({why})", flush=True)
        else:
            ema.load_state_dict(state["ema"])
            ema_updates = state["ema_updates"]
            print(f"resumed from {loaded} at step {start}", flush=True)

    if start == 0 and cfg.init_from:
        fresh = seed_from_checkpoint(model, ema, Path(cfg.init_from))
        kept = f"; left at their fresh init: {', '.join(fresh)}" if fresh else ""
        print(
            f"starting from the weights in {cfg.init_from} at step 0 "
            f"(new optimizer, new EMA){kept}",
            flush=True,
        )

    # Fused AdamW on CUDA runs the step as one kernel, and checks fp16 overflow on the
    # GPU instead of GradScaler reading it back to the CPU every step.
    opt = torch.optim.AdamW(
        param_groups(model, fresh, cfg),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        fused=device == "cuda",
    )
    if state is not None:
        opt.load_state_dict(state["opt"])

    # Clips have one more frame than actions; clip_len = frames - 1 gives the model's size.
    # Offsetting the seed by the resume step avoids replaying clips already trained on.
    check_game(cfg)
    dataset = game_dataset(cfg, cfg.data_seed + start)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=device == "cuda",
        persistent_workers=cfg.num_workers > 0,
    )
    batches = iter(loader)

    # A fixed validation set: clips from a different seed, and fixed noise to go with them.
    val_frames = val_noise = val_actions = None
    if cfg.val_every > 0:
        clips = game_clips(cfg, cfg.val_seed, cfg.val_clips)
        val_frames = torch.stack([torch.from_numpy(c.frames) for c in clips]).to(device)
        if cfg.model.actions:
            val_actions = torch.stack([torch.from_numpy(c.actions) for c in clips]).to(device)
        gen = torch.Generator(device=device).manual_seed(cfg.val_seed)
        val_noise = torch.randn(
            cfg.val_clips, cfg.model.num_tokens, cfg.model.token_dim,
            generator=gen, device=device,
        )

    # Actions for the sample clips, fixed so the same thing is asked for every time.
    # Taken from the start of the validation seed's stream, so a sample can be held up
    # against the real clip that followed the same key presses.
    sample_actions = None
    if cfg.model.actions:
        shown = game_clips(cfg, cfg.val_seed, cfg.sample_clips)
        sample_actions = torch.stack([torch.from_numpy(c.actions) for c in shown]).to(device)

    # Compile a wrapper and keep `model` itself for checkpoints, so saved weights don't
    # get the wrapper's "_orig_mod." prefix and load either way.
    step_model = torch.compile(model) if cfg.compile else model

    print(
        f"device={device}  amp={use_amp}  params={model.num_params():,}  "
        f"tokens/clip={cfg.model.num_tokens}  batch={cfg.batch_size}  compile={cfg.compile}",
        flush=True,
    )

    # Matmul FLOPs per clip, so each log can report the arithmetic actually achieved.
    # nvidia-smi's "GPU busy" only says a kernel was resident; TFLOPS against the
    # card's peak says whether it was doing anything.
    flops_per_clip = cfg.model.flops_per_clip()

    _lr_at(0, cfg)  # fail now, not mid-run, on an unknown lr_decay
    keep_before_cooldown = cfg.lr_decay == "wsd" and cooldown_start(cfg) < cfg.steps

    async_copy = device == "cuda"
    model.train()
    # The running loss stays on the device and is read only when logging, so the CPU
    # never waits for the GPU between steps and can queue work ahead.
    window_loss = torch.zeros((), device=device)
    window_steps, window_clips = 0, 0
    window_start, paused = time.perf_counter(), 0.0
    end = cfg.steps if cfg.stop_at is None else min(cfg.stop_at, cfg.steps)
    for step in range(start, end):
        batch = next(batches)
        # Async copies only from pinned memory on CUDA. On MPS a non_blocking copy of an
        # unpinned batch hung the next .cpu() (a checkpoint save) for good.
        frames = batch["frames"].to(device, non_blocking=async_copy)
        actions = None
        if cfg.model.actions:
            actions = batch["actions"].to(device, non_blocking=async_copy)

        for group in opt.param_groups:
            group["lr"] = _lr_at(step, cfg) * group.get("lr_mult", 1.0)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = flow_matching_loss(
                step_model, frames, actions, cfg.schedule, cfg.action_dropout, cfg.context_prob
            )
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        _update_ema(ema, model, ema_decay_at(ema_updates, cfg.ema_decay))
        ema_updates += 1

        window_loss += loss.detach()
        window_steps += 1
        window_clips += frames.shape[0]
        done = step + 1

        val = {}
        if cfg.val_every > 0 and (done % cfg.val_every == 0 or done == end):
            val_start = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                model.eval()
                val["val_loss"] = validation_loss(model, val_frames, val_noise, val_actions)
                model.train()
                ema.eval()
                val["val_loss_ema"] = validation_loss(ema, val_frames, val_noise, val_actions)
            paused += time.perf_counter() - val_start

        if done % cfg.log_every == 0 or done == end or val:
            mean_loss = window_loss.item() / window_steps  # waits for queued GPU work
            elapsed = time.perf_counter() - window_start - paused  # training time only
            clips_per_sec = window_clips / max(elapsed, 1e-9)
            monitor.on_log(
                done,
                {
                    "loss": mean_loss,
                    "clips_per_sec": clips_per_sec,
                    "tflops": clips_per_sec * flops_per_clip / 1e12,
                    # The base rate. In a warm-started run group 0 is the fresh
                    # parameters at fresh_param_lr_mult times it, which would read
                    # 10x high here and on the lr plot.
                    "lr": _lr_at(step, cfg),
                    **gpu_stats(device),
                    **val,
                },
            )
            window_loss = torch.zeros((), device=device)
            window_steps, window_clips = 0, 0
            window_start, paused = time.perf_counter(), 0.0

        if done % cfg.sample_every == 0 or done == end:
            sampling_start = time.perf_counter()
            ema.eval()
            gen = torch.Generator(device=device).manual_seed(cfg.sample_seed)
            shift = cfg.schedule.shift if cfg.sample_shift is None else cfg.sample_shift
            clips = sample(
                ema,
                cfg.sample_clips,
                steps=cfg.sample_steps,
                generator=gen,
                shift=shift,
                actions=sample_actions,
                guidance=cfg.guidance,
            )
            monitor.on_samples(done, clips.cpu())
            paused += time.perf_counter() - sampling_start

        if ckpt is not None and (done % cfg.checkpoint_every == 0 or done == end):
            save_checkpoint(ckpt, done, model, ema, opt, scaler, cfg, ema_updates, fresh)
            archive_checkpoint(ckpt, done, cfg.keep_checkpoints)
        if ckpt is not None and keep_before_cooldown and done == cooldown_start(cfg):
            # What a longer run would continue from; see _pick_resume.
            before = ckpt.parent / BEFORE_COOLDOWN
            save_checkpoint(before, done, model, ema, opt, scaler, cfg, ema_updates, fresh)

    return ema
