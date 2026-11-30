"""Training loop for the flow-matching DiT on clips generated on the fly.

    from tiny_world_model.config import DataConfig, TrainConfig
    from tiny_world_model.train import train
    train(TrainConfig(steps=20_000, data=DataConfig(game="dino"),
                      checkpoint=CheckpointConfig(dir="/content/drive/MyDrive/twm/run1")))

`Trainer` is one run: it builds the model, its EMA copy, the optimizer, the game's
data stream and the task (what the run is for and how it is watched;
tiny_world_model/tasks.py), resumes or warm-starts from a checkpoint, then runs
the loop. `train(cfg, monitor)` is `Trainer(cfg, monitor).run()`. A monitor is any
object with `on_log(step, metrics)` and `on_samples(step, clips)` (see
tiny_world_model.notebook.LiveMonitor for Colab).

With `checkpoint.dir` set it saves every `checkpoint.every` steps and resumes from
there automatically, and each save also draws the run's curves -- and those of the
runs it was warm-started from -- into losses.png (tiny_world_model/history.py). The
newest `checkpoint.keep` saves are also kept under numbered names, to rewind to. To
train longer than planned, raise `steps` and train again with the same directory:
with the "wsd" learning rate it goes back to the copy saved when the cooldown began,
trains on at the full rate, and cools down again at the new end.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import math
import re
import shutil
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader

from tiny_world_model import history
from tiny_world_model.config import (  # noqa: F401 - re-exported for callers
    CheckpointConfig,
    DataConfig,
    EvalConfig,
    LossConfig,
    OptimConfig,
    TrainConfig,
)
from tiny_world_model.dit import DiT, DiTConfig
from tiny_world_model.flow import flow_matching_loss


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
        if "grad_norm" in metrics:
            gpu += f"  grad {metrics['grad_norm']:.3f}"
        if "val_rollout" in metrics:
            gpu += (f"  rollout {metrics['val_rollout']:.4f} "
                    f"(EMA {metrics['val_rollout_ema']:.4f})")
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


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


LR_DECAYS = ("wsd", "cosine", "constant")


def cooldown_start(cfg: TrainConfig) -> int:
    """The step where a "wsd" schedule starts to cool down (cfg.steps for others)."""
    o = cfg.optim
    if o.lr_decay != "wsd":
        return cfg.steps
    return max(cfg.steps - round(o.cooldown_frac * cfg.steps), o.warmup_steps)


def lr_at(step: int, cfg: TrainConfig, start: float = 0.0) -> float:
    """The learning rate for `step` (0-based): linear warmup from `start` (0 for a fresh
    run, the parent's last rate for a continued one) to the peak, then the decay."""
    o = cfg.optim
    if o.lr_decay not in LR_DECAYS:
        raise ValueError(f"lr_decay must be one of {LR_DECAYS}, got {o.lr_decay!r}")
    if step < o.warmup_steps:
        return start + (o.lr - start) * (step + 1) / o.warmup_steps
    low = o.lr * o.min_lr_ratio
    if o.lr_decay == "constant":
        return o.lr
    if o.lr_decay == "wsd":
        start = cooldown_start(cfg)
        if step < start:
            return o.lr
        progress = min((step + 1 - start) / max(cfg.steps - start, 1), 1.0)
        return o.lr + (low - o.lr) * progress
    progress = min((step + 1 - o.warmup_steps) / max(cfg.steps - o.warmup_steps, 1), 1.0)
    return low + (o.lr - low) * 0.5 * (1 + math.cos(math.pi * progress))


def saved_plan(saved: dict) -> TrainConfig:
    """The config a checkpoint was trained under. The first checkpoints predate
    learning-rate decay: without a saved `lr_decay` they ran at a constant rate."""
    cfg = TrainConfig.from_dict(saved)
    if "lr_decay" not in saved and "lr_decay" not in saved.get("optim", {}):
        cfg = replace(cfg, optim=replace(cfg.optim, lr_decay="constant"))
    return cfg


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
    old = saved_plan(state["config"])
    step = state["step"]
    grew = cfg.steps > old.steps
    if old.optim.lr_decay == "wsd" and step > cooldown_start(old) and grew:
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
    was, now = lr_at(step, old), lr_at(step, cfg)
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
    history: list[dict] | None = None,
    lineage: list[dict] | None = None,
    start_lr: float = 0.0,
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
            "start_lr": start_lr,  # where warmup began: the parent's last rate, or 0
            # Every log line of this run, and the runs it was warm-started from:
            # the curves travel with the weights (tiny_world_model/history.py).
            "history": history or [],
            "lineage": lineage or [],
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "config": asdict(cfg),
        },
        tmp,
    )
    tmp.replace(path)


def seed_from_checkpoint(model: DiT, ema: DiT, path: Path,
                         state: dict | None = None) -> list[str]:
    """Copy another run's weights into this model, and say what did not fit.

    Every tensor the checkpoint holds must have a place in this model, or the two
    are not related closely enough for this to mean anything and it raises. Tensors
    this model has and the checkpoint does not -- an action embedding, say -- keep
    their fresh init, and their names are returned so the caller can report them.
    """
    if state is None:
        state = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected:
        raise ValueError(
            f"{path} was saved by a different model: it has weights this one has no "
            f"place for ({', '.join(sorted(unexpected))})"
        )
    ema.load_state_dict(model.state_dict())
    return sorted(missing)


def carry_ema(ema: DiT, model: DiT, state: dict) -> int:
    """The parent's EMA for every tensor it has (the model's own weights for the rest),
    and how many updates it has had, so its decay stays where it was."""
    own = model.state_dict()
    parent = state.get("ema", {})
    ema.load_state_dict({k: (parent[k] if k in parent and parent[k].shape == v.shape else v)
                         for k, v in own.items()})
    return int(state.get("ema_updates", 0))


def group_order(names: list[str], fresh: list[str], mult: float) -> list[list[str]]:
    """Parameter names as the optimizer groups them: one group, or the fresh ones first
    (when they train at `mult` times the rate) and the rest after. This order is how
    an optimizer's saved state is indexed, so it also reads a parent's back by name."""
    chosen = [n for n in fresh if n in names]
    if not chosen or mult == 1.0:
        return [list(names)]
    return [chosen, [n for n in names if n not in set(chosen)]]


def param_groups(model: DiT, fresh: list[str], mult: float) -> list[dict]:
    """One group, or two when some parameters are training from scratch.

    The fresh ones get `mult` times the rate and no weight decay. The group order is
    fixed -- fresh first -- so a resumed optimizer state lines up.
    """
    named = dict(model.named_parameters())
    groups = group_order(list(named), fresh, mult)
    if len(groups) == 1:
        return [{"params": [named[n] for n in groups[0]], "lr_mult": 1.0}]
    return [
        {"params": [named[n] for n in groups[0]], "lr_mult": mult, "weight_decay": 0.0},
        {"params": [named[n] for n in groups[1]], "lr_mult": 1.0},
    ]


def optimizer_state_by_name(state: dict) -> dict[str, dict]:
    """A checkpoint's AdamW state per parameter name (moments and step count)."""
    plan = saved_plan(state["config"])
    # A DiT's state_dict is its parameters, in order: every buffer it has is rebuilt
    # from the config (persistent=False), so the names line up with the optimizer's.
    names = list(state["model"])
    order = [n for g in group_order(names, state.get("fresh_params", []),
                                    plan.optim.fresh_param_lr_mult) for n in g]
    return {order[i]: s for i, s in state["opt"]["state"].items()}


class Diverged(RuntimeError):
    """Training stopped because the loss or the weights stopped being finite numbers."""


class _Window:
    """The loss, gradient norm and throughput since the last log. The running sums
    stay on the device and are read only at log time, so the CPU never waits for the
    GPU between steps. Time spent validating and sampling is left out of clips/s."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.loss = torch.zeros((), device=self.device)
        # Gradient norm before clipping: mean and max over the finite ones (an fp16
        # overflow gives inf, and GradScaler skips that step), and how many there were.
        self.grad = torch.zeros((), device=self.device)
        self.grad_max = torch.zeros((), device=self.device)
        self.grad_finite = torch.zeros((), device=self.device)
        self.steps = self.clips = self.grads = 0
        self.start, self.paused = time.perf_counter(), 0.0

    def add(self, loss: torch.Tensor, clips: int, grad_norm: torch.Tensor | None = None) -> None:
        self.loss += loss.detach()
        if grad_norm is not None:
            finite = torch.isfinite(grad_norm)
            norm = torch.where(finite, grad_norm.detach().float(), 0.0)
            self.grad += norm
            self.grad_max = torch.maximum(self.grad_max, norm)
            self.grad_finite += finite
            self.grads += 1
        self.steps += 1
        self.clips += clips

    @contextlib.contextmanager
    def pause(self):
        started = time.perf_counter()
        yield
        self.paused += time.perf_counter() - started

    def read(self) -> dict:
        elapsed = time.perf_counter() - self.start - self.paused
        out = {"loss": self.loss.item() / max(self.steps, 1),  # waits for queued GPU work
               "clips_per_sec": self.clips / max(elapsed, 1e-9)}
        finite = int(self.grad_finite.item())
        if finite:
            out |= {"grad_norm": self.grad.item() / finite, "grad_norm_max": self.grad_max.item()}
        if finite < self.grads:
            out["grad_skipped"] = self.grads - finite  # fp16 overflows: GradScaler skipped
        self.reset()
        return out


class Trainer:
    """One training run; see the module docstring."""

    def __init__(self, cfg: TrainConfig | None = None, monitor=None) -> None:
        self.cfg = cfg = cfg or TrainConfig()
        self.monitor = monitor or PrintMonitor()
        self.device = cfg.device or default_device()
        self.amp = cfg.amp and self.device == "cuda"
        lr_at(0, cfg)  # fail now, not mid-run, on an unknown lr_decay

        self.model = DiT(cfg.model).to(self.device)
        self.ema = copy.deepcopy(self.model).requires_grad_(False)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.ckpt = Path(cfg.checkpoint.dir) / "checkpoint.pt" if cfg.checkpoint.dir else None
        self.start, self.ema_updates, self.fresh = 0, 0, []
        self.start_lr = 0.0  # where warmup starts: 0, or the parent's last rate
        self.carried_opt: dict[str, dict] = {}  # a parent's AdamW state, by name
        # What was logged so far (this run), and the runs it was warm-started from.
        self.history: list[dict] = []
        self.lineage: list[dict] = []
        state = self._resume() or self._warm_start()

        # Fused AdamW on CUDA runs the step as one kernel, and checks fp16 overflow on
        # the GPU instead of GradScaler reading it back to the CPU every step.
        self.opt = torch.optim.AdamW(
            param_groups(self.model, self.fresh, cfg.optim.fresh_param_lr_mult),
            lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay, fused=self.device == "cuda")
        if state is not None:
            self.opt.load_state_dict(state["opt"])
        self._carry_optimizer()

        # The game's clips (data.dataset / data.stream: Hydra targets, set per game in
        # configs/game). Clips have one more frame than actions. Offsetting the data seed
        # by the resume step avoids replaying clips already trained on.
        clip_len = cfg.model.frames - 1
        dataset = instantiate(cfg.data.dataset)(
            seed=cfg.data.seed + self.start, clip_len=clip_len, random_keys=cfg.data.random_keys)
        self.batches = iter(DataLoader(
            dataset, batch_size=cfg.batch_size, num_workers=cfg.data.workers,
            pin_memory=self.device == "cuda", persistent_workers=cfg.data.workers > 0))

        # Fixed clips from another seed: the validation set, and the sample GIF's clips
        # (the start of the same stream, so a sample sits beside the real clip that
        # followed the same keys). How they are used is the task's (eval.task).
        e = cfg.eval

        def fixed(n: int) -> list:
            stream = instantiate(cfg.data.stream)(seed=e.val_seed, clip_len=clip_len)
            return list(itertools.islice(stream, n))

        self.task = instantiate(e.task)(
            cfg, self.device, fixed(e.val_clips) if e.val_every else [], fixed(e.sample_clips))

        # Compile a wrapper and keep `model` for checkpoints, so saved weights don't get
        # the wrapper's "_orig_mod." prefix and load either way.
        self.step_model = torch.compile(self.model) if cfg.compile else self.model
        self.window = _Window(self.device)
        self.bad_logs = 0  # log lines in a row whose loss was not finite
        self.open_board()

    # --- starting point -------------------------------------------------------------

    def _resume(self) -> dict | None:
        """Pick up this run's own checkpoint, if it has one."""
        if self.ckpt is None or not self.ckpt.exists():
            return None
        cfg = self.cfg
        state, loaded = _pick_resume(self.ckpt, cfg, self.device)
        check_same_model(state["config"]["model"], cfg.model, loaded)
        self.model.load_state_dict(state["model"])
        self.scaler.load_state_dict(state["scaler"])
        self.start = state["step"]
        # Which parameters started from scratch is a property of the run, not of this
        # invocation, so it rides in the checkpoint and survives every resume.
        self.fresh = state.get("fresh_params", [])
        self.start_lr = state.get("start_lr", 0.0)
        self.history = [h for h in state.get("history", []) if h["step"] <= self.start]
        self.lineage = history.ancestors(state)
        # Checkpoints from before the EMA warmup have no "ema_updates", and their EMA
        # still holds a large share of the untrained model: restart it.
        if cfg.checkpoint.reset_ema or "ema_updates" not in state:
            self.ema.load_state_dict(state["model"])
            why = "asked to" if cfg.checkpoint.reset_ema else "checkpoint predates EMA warmup"
            print(f"resumed from {loaded} at step {self.start}; EMA restarted ({why})", flush=True)
        else:
            self.ema.load_state_dict(state["ema"])
            self.ema_updates = state["ema_updates"]
            print(f"resumed from {loaded} at step {self.start}", flush=True)
        return state

    def _warm_start(self) -> None:
        """Start from another run's checkpoint (`checkpoint.init_from`), if asked. With
        `checkpoint.carry` "all" (the default) it is a continuation: weights, EMA and
        -- once the optimizer exists -- AdamW's state for every tensor whose name and
        shape match, and the learning rate picks up from the parent's last rate (a
        cooled parent continues from before its cooldown). "weights" copies the
        weights only, for a change of task. Tensors the parent doesn't have start
        fresh, at `optim.fresh_param_lr_mult` times the rate."""
        c = self.cfg.checkpoint
        if not c.init_from:
            return
        if c.carry not in ("all", "weights"):
            raise ValueError(f"checkpoint.carry must be 'all' or 'weights', got {c.carry!r}")
        path = Path(c.init_from)
        state = torch.load(path, map_location="cpu", weights_only=False)
        plan = saved_plan(state["config"])
        before = path.parent / BEFORE_COOLDOWN
        if (c.carry == "all" and c.from_before_cooldown and plan.optim.lr_decay == "wsd"
                and state["step"] > cooldown_start(plan) and before.exists()):
            print(f"{path} had cooled down (step {state['step']}); continuing from "
                  f"{before.name} instead", flush=True)
            path, state = before, torch.load(before, map_location="cpu", weights_only=False)
        self.fresh = seed_from_checkpoint(self.model, self.ema, path, state)
        self.lineage = history.lineage_of(path)
        kept = f"; fresh: {', '.join(self.fresh)}" if self.fresh else ""
        if c.carry == "weights":
            print(f"starting from the weights in {path} (new optimizer, new EMA){kept}",
                  flush=True)
            return
        self.ema_updates = carry_ema(self.ema, self.model, state)
        self.carried_opt = optimizer_state_by_name(state)
        if state.get("scaler") and self.amp:
            self.scaler.load_state_dict(state["scaler"])
        self.start_lr = lr_at(max(state["step"] - 1, 0), plan, state.get("start_lr", 0.0))
        print(f"continuing from {path} (its step {state['step']}): weights, EMA "
              f"({self.ema_updates} updates); learning rate {self.start_lr:.2e} -> "
              f"{self.cfg.optim.lr:.2e} over {self.cfg.optim.warmup_steps} steps{kept}",
              flush=True)

    def _carry_optimizer(self) -> None:
        """Put a parent's AdamW moments on every parameter that has a match."""
        if not self.carried_opt:
            return
        on_device = self.device == "cuda"  # fused AdamW keeps its step counts there
        carried = 0
        for name, p in self.model.named_parameters():
            st = self.carried_opt.get(name)
            if st is None or tuple(st["exp_avg"].shape) != tuple(p.shape):
                continue
            self.opt.state[p] = {
                "step": torch.tensor(float(st["step"]), dtype=torch.float32,
                                     device=p.device if on_device else "cpu"),
                "exp_avg": st["exp_avg"].to(p.device, p.dtype),
                "exp_avg_sq": st["exp_avg_sq"].to(p.device, p.dtype),
            }
            carried += 1
        total = len(list(self.model.parameters()))
        print(f"optimizer state carried for {carried} of {total} tensors", flush=True)
        self.carried_opt = {}

    # --- the loop -------------------------------------------------------------------

    def run(self) -> DiT:
        """Train to `cfg.end` and return the EMA model."""
        cfg = self.cfg
        print(f"device={self.device}  amp={self.amp}  params={self.model.num_params():,}  "
              f"tokens/clip={cfg.model.num_tokens}  batch={cfg.batch_size}  "
              f"compile={cfg.compile}", flush=True)
        print(f"task {self.task.name}: samples {self.task.describe()}", flush=True)
        self.model.train()
        for step in range(self.start, cfg.end):
            loss, grad_norm = self.train_step(step)
            self.window.add(loss, cfg.batch_size, grad_norm)
            done = step + 1
            val = self.validate() if self._due(cfg.eval.val_every, done) else {}
            if self._due(cfg.eval.log_every, done) or val:
                self.log(done, step, val)
            if self._due(cfg.eval.sample_every, done):
                self.sample(done)
            self.save(done)
        self._to_board(lambda b: b.close())
        return self.ema

    def train_step(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """One optimizer step; returns the loss and the gradient norm before clipping,
        both still on the device."""
        cfg, dev = self.cfg, self.device
        batch = next(self.batches)
        # Async copies only from pinned memory on CUDA. On MPS a non_blocking copy of an
        # unpinned batch hung the next .cpu() (a checkpoint save) for good.
        to_device = lambda x: x.to(dev, non_blocking=dev == "cuda")  # noqa: E731
        frames = to_device(batch["frames"])
        actions = to_device(batch["actions"]) if cfg.model.actions else None
        for group in self.opt.param_groups:
            group["lr"] = lr_at(step, cfg, self.start_lr) * group.get("lr_mult", 1.0)
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            loss = flow_matching_loss(self.step_model, frames, actions, cfg.loss.schedule,
                                      cfg.loss.action_dropout, cfg.loss.context_prob)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.optim.grad_clip)
        self.scaler.step(self.opt)
        self.scaler.update()
        _update_ema(self.ema, self.model, ema_decay_at(self.ema_updates, cfg.optim.ema_decay))
        self.ema_updates += 1
        return loss, grad_norm

    def _due(self, every: int, done: int) -> bool:
        return every > 0 and (done % every == 0 or done == self.cfg.end)

    # --- watching it ----------------------------------------------------------------

    def validate(self) -> dict[str, float]:
        """The task's validation losses for the trained weights and the EMA ("_ema")."""
        with self.window.pause(), torch.autocast("cuda", dtype=torch.float16,
                                                 enabled=self.amp):
            self.model.eval()
            out = self.task.validate(self.model)
            self.model.train()
            out |= {f"{k}_ema": v for k, v in self.task.validate(self.ema.eval()).items()}
        return out

    def log(self, done: int, step: int, val: dict) -> None:
        metrics = self.window.read()
        # Matmul FLOPs, so the log says how much arithmetic was actually achieved:
        # nvidia-smi's "GPU busy" only says a kernel was resident.
        metrics["tflops"] = metrics["clips_per_sec"] * self.cfg.model.flops_per_clip() / 1e12
        # The base rate: in a warm start the fresh parameters' group runs at a multiple.
        metrics["lr"] = lr_at(step, self.cfg, self.start_lr)
        metrics |= gpu_stats(self.device) | val
        entry = {"step": done, "time": time.time(), **metrics}
        self.history.append(entry)
        self._to_board(lambda b: history.add(b, entry, self.board_offset))
        self.monitor.on_log(done, metrics)
        self.check(done, metrics["loss"])

    def check(self, done: int, loss: float) -> None:
        """Stop a diverged run: weights no longer finite, or `optim.nan_patience` log
        lines in a row with a loss that isn't. A lone NaN window is fp16 overflow the
        GradScaler skipped, and passes. The weights are read only after a bad loss."""
        self.bad_logs = 0 if math.isfinite(loss) else self.bad_logs + 1
        if not self.bad_logs:
            return
        if not self.weights_finite():
            self.stop(done, "the weights are no longer finite")
        patience = self.cfg.optim.nan_patience
        if patience and self.bad_logs >= patience:
            self.stop(done, f"the loss was not finite in {self.bad_logs} log lines in a row")

    def weights_finite(self) -> bool:
        """Whether every weight is a finite number: one norm per tensor, one GPU read."""
        norms = torch._foreach_norm([p.detach() for p in self.model.parameters()])
        return bool(torch.isfinite(torch.stack(norms)).all())

    def stop(self, done: int, why: str) -> None:
        """End a run that has diverged, before it trains (and bills) on to the end or
        overwrites a good checkpoint with dead weights."""
        last = (torch.load(self.ckpt, map_location="cpu", weights_only=False, mmap=True)["step"]
                if self.ckpt is not None and self.ckpt.exists() else None)
        kept = f"; the last good checkpoint is step {last}" if last is not None else ""
        print(f"step {done:6d}  stopping: {why}{kept}", flush=True)
        self._to_board(lambda b: b.close())
        raise Diverged(f"diverged at step {done}: {why}")

    def sample(self, done: int) -> None:
        with self.window.pause():
            self.monitor.on_samples(done, torch.from_numpy(self.task.samples(self.ema.eval())))

    # --- checkpoints ----------------------------------------------------------------

    def save(self, done: int) -> None:
        """Save every `checkpoint.every` steps and at the end, and once more when a
        "wsd" cooldown begins (what a longer run continues from; see _pick_resume)."""
        if self.ckpt is None:
            return
        cfg = self.cfg
        if (self._due(cfg.checkpoint.every, done) or done == cooldown_start(cfg)) \
                and not self.weights_finite():
            self.stop(done, "the weights are no longer finite")  # never saved over a good one
        args = (done, self.model, self.ema, self.opt, self.scaler, cfg, self.ema_updates,
                self.fresh, self.history, self.lineage, self.start_lr)
        if self._due(cfg.checkpoint.every, done):
            save_checkpoint(self.ckpt, *args)
            archive_checkpoint(self.ckpt, done, cfg.checkpoint.keep)
            self.plot()
            self._to_board(lambda b: b.flush())
        cooling = cooldown_start(cfg)
        if cfg.optim.lr_decay == "wsd" and cooling < cfg.steps and done == cooling:
            save_checkpoint(self.ckpt.parent / BEFORE_COOLDOWN, *args)

    def open_board(self) -> None:
        """TensorBoard in <run folder>/tb: the lineage's runs and this run's own history
        so far, rebuilt from the checkpoint, then this run's log lines as they come."""
        self.board, self.board_offset = None, 0
        if self.ckpt is None:
            return
        root = self.ckpt.parent / history.TB
        mine = {"run": self.ckpt.parent.name, "end": None, "history": self.history}
        segments = [*self.lineage, mine]
        self.board_offset = history.starts(segments)[-1]
        try:
            history.write_boards(root, self.lineage)
            name = history.board_name(len(self.lineage), mine["run"])
            self.board = history.board(root / name, self.history, self.board_offset)
            self.board.add_text("config", "    " + json.dumps(asdict(self.cfg), indent=2)
                                .replace("\n", "\n    "), self.board_offset + self.start)
            print(f"tensorboard --logdir {root}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"warning: no TensorBoard ({type(e).__name__}: {e})", flush=True)

    def _to_board(self, write) -> None:
        """Write to TensorBoard if it is open; a failure turns it off, never the run."""
        if self.board is None:
            return
        try:
            write(self.board)
        except Exception as e:  # noqa: BLE001
            print(f"warning: TensorBoard off ({type(e).__name__}: {e})", flush=True)
            self.board = None

    def plot(self) -> None:
        """losses.png and history.json in the run folder: this run's curves after its
        lineage's. A plot that fails (no matplotlib, say) never stops the run."""
        mine = {"run": self.ckpt.parent.name, "source": str(self.ckpt), "end": None,
                "grad_clip": self.cfg.optim.grad_clip, "history": self.history}
        try:
            history.write(self.ckpt.parent, [*self.lineage, mine])
        except Exception as e:  # noqa: BLE001
            if not getattr(self, "_plot_warned", False):
                print(f"warning: no {history.PNG} ({type(e).__name__}: {e})", flush=True)
                self._plot_warned = True


def train(cfg: TrainConfig | None = None, monitor=None) -> DiT:
    """Train and return the EMA model."""
    return Trainer(cfg, monitor).run()


def main() -> None:
    """`python -m tiny_world_model.train [overrides]`: compose configs/train.yaml with
    Hydra and train. `-m` runs a sweep (model=dit256x12,dit512x12), one run after
    another; give each its own checkpoint.dir."""
    import hydra
    from omegaconf import OmegaConf

    from tiny_world_model.config import CONFIGS, register

    register()

    @hydra.main(config_path=str(CONFIGS), config_name="train", version_base="1.3")
    def run(cfg) -> None:
        print(OmegaConf.to_yaml(cfg), flush=True)
        train(OmegaConf.to_object(cfg))

    run()


if __name__ == "__main__":
    main()
