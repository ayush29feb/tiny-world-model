"""What a training run is for, and how it is watched while it trains.

Two tasks share one model, one loss and one loop, and differ in what "good" means:

- **video** -- generate a whole clip from noise (a bidirectional model, or any model
  with no clean-prefix training). Validated on whole clips at 8 noise levels; the
  sample GIF is clips made from pure noise, with the keys the real clips had.
- **world** -- a playable model: a causal one, trained on clean prefixes, run the way
  it ships (`Stream`: real frames first, then one tubelet at a time after a clean,
  committed past). Validated on the rollout setting -- the first `prompt` frames
  clean, the loss on the rest -- plus the whole-clip loss for continuity with older
  runs. The sample GIF rolls the model out from 8 real frames with the real clip's
  keys and shows it beside what the game really did.

Both GIFs draw the keys under every frame. Why the split: the old monitor sampled
every model from noise, a task a playable model never runs, so its GIFs looked like a
shuffling world while play was steady (COURSE.md E7.5b).
"""

from __future__ import annotations

import numpy as np
import torch

from tiny_world_model.dit import BUTTON_LAYOUTS, DiT
from tiny_world_model.flow import Stream, sample, validation_loss

STRIP = 7  # rows of key bar under each frame: 1 + a 5-row glyph + 1
LAYOUT_FOR_ACTIONS = {12: "gunner", 20: "controller", 5: "explore", 3: "dino"}


def layout_of(model_config) -> str | None:
    """The button layout to draw a model's keys with."""
    if not model_config.actions:
        return None
    return model_config.buttons or LAYOUT_FOR_ACTIONS.get(model_config.actions)


def key_strips(per_frame: np.ndarray, layout: str, width: int, colour: bool) -> np.ndarray:
    """(N, T) action ids (-1: no action, as for frame 0) -> (N, T, STRIP, width) key
    bars: one cell per button, lit while it is held. Palette indices in colour (lit
    yellow, dim grey on near-black), bool otherwise (lit cells inverted)."""
    from games.bitmap import draw_text
    from games.palette import Color

    names, held = BUTTON_LAYOUTS[layout]
    n, t = per_frame.shape
    cell = width // len(names)
    labels = []  # (lit mask, label mask) for each button's cell
    for i, name in enumerate(names):
        label = np.zeros((STRIP, width), bool)
        draw_text(label, name[0], i * cell + (cell - 3) // 2, 1)
        box = np.zeros((STRIP, width), bool)
        box[:, i * cell + 1 : (i + 1) * cell - 1] = True
        labels.append((box, label))
    out = np.zeros((n, t, STRIP, width), np.uint8 if colour else bool)
    for b in range(n):
        for f in range(t):
            a = int(per_frame[b, f])
            down = set(held[a]) if 0 <= a < len(held) else set()
            if colour:
                strip = np.full((STRIP, width), Color.INK, np.uint8)
                for name, (box, label) in zip(names, labels, strict=True):
                    if name in down:
                        strip[box] = Color.YELLOW
                        strip[label & box] = Color.INK
                    else:
                        strip[label] = Color.ROCK
            else:
                strip = np.zeros((STRIP, width), bool)
                for name, (box, label) in zip(names, labels, strict=True):
                    strip |= (box ^ label) if name in down else label
            out[b, f] = strip
    return out


def with_keys(clips: np.ndarray, actions: np.ndarray | None, layout: str | None) -> np.ndarray:
    """(N, T, H, W) frames and (N, T - 1) actions -> (N, T, H + STRIP, W) with each
    frame's key bar under it: frame f shows actions[f - 1], the key that made it."""
    if actions is None or layout is None:
        return clips
    n, t, _, w = clips.shape
    per_frame = np.concatenate([np.full((n, 1), -1), actions[:, : t - 1]], axis=1)
    return np.concatenate([clips, key_strips(per_frame, layout, w, clips.dtype != bool)], axis=2)


class VideoTask:
    """Generate whole clips from noise; see the module docstring."""

    name = "video"

    def __init__(self, cfg, device: str, val_clips: list, shown: list) -> None:
        self.cfg, self.device = cfg, device
        self.layout = layout_of(cfg.model)
        self.val_frames = self.val_actions = None
        if val_clips:
            frames = [torch.from_numpy(c.frames) for c in val_clips]
            self.val_frames = torch.stack(frames).to(device)
            if cfg.model.actions:
                self.val_actions = torch.stack(
                    [torch.from_numpy(c.actions) for c in val_clips]).to(device)
            gen = torch.Generator(device=device).manual_seed(cfg.eval.val_seed)
            self.val_noise = torch.randn(len(val_clips), cfg.model.num_tokens,
                                         cfg.model.token_dim, generator=gen, device=device)
        # The sample GIF's clips: the start of the validation stream, so the keys asked
        # for are ones a real clip followed.
        frames = cfg.model.frames
        self.shown_frames = np.stack([c.frames[:frames] for c in shown]) if shown else None
        self.shown_actions = (np.stack([c.actions[: frames - 1] for c in shown])
                              if shown and cfg.model.actions else None)

    def validate(self, model: DiT) -> dict[str, float]:
        return {"val_loss": validation_loss(model, self.val_frames, self.val_noise,
                                            self.val_actions)}

    @torch.no_grad()
    def samples(self, ema: DiT) -> np.ndarray:
        cfg = self.cfg
        gen = torch.Generator(device=self.device).manual_seed(cfg.eval.sample_seed)
        shift = cfg.loss.schedule.shift if cfg.eval.sample_shift is None else cfg.eval.sample_shift
        actions = (None if self.shown_actions is None
                   else torch.from_numpy(self.shown_actions).to(self.device))
        clips = sample(ema, cfg.eval.sample_clips, steps=cfg.eval.sample_steps, generator=gen,
                       shift=shift, actions=actions, guidance=cfg.eval.guidance)
        return with_keys(clips.cpu().numpy(), self.shown_actions, self.layout)

    def describe(self) -> str:
        return "generated from noise"


class WorldTask(VideoTask):
    """Roll forward from real frames, the way the model is played; see the docstring."""

    name = "world"

    def __init__(self, cfg, device: str, val_clips: list, shown: list) -> None:
        super().__init__(cfg, device, val_clips, shown)
        pt = cfg.model.patching.patch_t
        # The prompt: rollout_prompt real frames, at most half the clip, whole tubelets.
        self.prompt = min(cfg.eval.rollout_prompt, cfg.model.frames // 2) // pt * pt
        if self.prompt == 0:
            raise ValueError(f"a {cfg.model.frames}-frame clip has no room for a prompt")
        self.context = self.prompt // pt

    def validate(self, model: DiT) -> dict[str, float]:
        out = super().validate(model)
        out["val_rollout"] = validation_loss(model, self.val_frames, self.val_noise,
                                             self.val_actions, context=self.context)
        return out

    @torch.no_grad()
    def samples(self, ema: DiT) -> np.ndarray:
        """Real clip and rollout, interleaved: real 0, model 0, real 1, model 1, ..."""
        cfg, p = self.cfg, self.prompt
        real, keys = self.shown_frames, self.shown_actions
        gen = torch.Generator(device=self.device).manual_seed(cfg.eval.sample_seed)
        stream = Stream(ema, torch.from_numpy(real[:, :p]),
                        None if keys is None else torch.from_numpy(keys[:, : p - 1]),
                        steps=cfg.eval.rollout_steps, generator=gen)
        pt, made = cfg.model.patching.patch_t, [real[:, :p]]
        for f in range(p, real.shape[1], pt):
            # Frames f .. f + pt - 1 are made by actions f - 1 .. f + pt - 2.
            k = None if keys is None else torch.from_numpy(keys[:, f - 1 : f - 1 + pt])
            made.append(stream.step(k).cpu().numpy().astype(real.dtype))
        model = np.concatenate(made, axis=1)
        both = np.stack([real, model], axis=1).reshape(-1, *real.shape[1:])
        both_keys = None if keys is None else np.repeat(keys, 2, axis=0)
        return with_keys(both, both_keys, self.layout)

    def describe(self) -> str:
        return (f"rolled out from {self.prompt} real frames "
                f"(real | model, {self.cfg.eval.rollout_steps} steps)")


def make_task(cfg, device: str, val_clips: list, shown: list) -> VideoTask:
    """`cfg.eval.task`: "video", "world", or "auto" -- world for a causal model trained on
    clean prefixes (context_prob > 0), video otherwise."""
    task = cfg.eval.task
    if task == "auto":
        task = "world" if cfg.model.causal and cfg.loss.context_prob > 0 else "video"
    if task == "world" and not cfg.model.causal:
        raise ValueError("the world task rolls a model forward; it needs causal=True")
    if task not in ("video", "world"):
        raise ValueError(f"task must be 'video', 'world' or 'auto', got {task!r}")
    return (WorldTask if task == "world" else VideoTask)(cfg, device, val_clips, shown)
