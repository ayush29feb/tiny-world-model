"""Flow matching: the noise-level schedule, the training loss, a fixed validation
loss, and the sampler.

Conventions (rectified flow):
    x0 ~ N(0, I)            noise, at t = 0
    x1 = clip as +-1         data, at t = 1
    x_t = (1 - t) x0 + t x1  a straight line between them
    v   = x1 - x0            the velocity the model learns to predict

Training draws t from a logit-normal distribution (most steps at middle noise
levels), then shifts it toward the noise end. Sampling follows the predicted
velocity from t = 0 to 1 on a time grid with the same shift, then thresholds at 0
to get bool pixels back.

Rolling forward (`rollout`) generates one tubelet-frame at a time with the frames
before it held clean, at t = 1. Training shows the model that arrangement through
`context_prob`: some clips get a clean prefix, left out of the loss. Independent
noise per tubelet-frame (diffusion forcing proper) would not do it here: the shifted
schedule puts only 0.05% of draws above t = 0.9, so a clean past would almost never
come up.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tiny_world_model.dit import REFERENCE_GAP, DiT
from tiny_world_model.tokenizer import decode, encode, snap, unpatchify


def shift_t(t: torch.Tensor, shift: float) -> torch.Tensor:
    """Move flow times toward the noise end (t = 0) by `shift` (1 = no change).

    This is SD3's resolution shift, written for t = 0 being noise. With noise level
    s = 1 - t it maps s -> shift * s / (1 + (shift - 1) * s). With shift 3, t = 0.5
    becomes 0.25. The ends stay put: 0 -> 0 and 1 -> 1.
    """
    noise = 1 - t
    return 1 - shift * noise / (1 + (shift - 1) * noise)


@dataclass
class Schedule:
    """Which noise levels training spends its steps on.

    `dist` is "logit_normal" (t = sigmoid(N(mean, std))) or "uniform". The result is
    then moved toward noise by `shift`. The defaults, logit-normal(0, 1) shifted by
    3, put the median at t = 0.25 and about 60% of steps below t = 0.3. Clips are
    large and very redundant, so their layout survives a lot of noise and is decided
    at high noise levels; the shift gives those levels more training.
    """

    dist: str = "logit_normal"
    mean: float = 0.0
    std: float = 1.0
    shift: float = 3.0

    def sample(self, n: int, device, generator: torch.Generator | None = None) -> torch.Tensor:
        if self.dist == "logit_normal":
            z = torch.randn(n, device=device, generator=generator)
            t = torch.sigmoid(self.mean + self.std * z)
        elif self.dist == "uniform":
            t = torch.rand(n, device=device, generator=generator)
        else:
            raise ValueError(f"unknown dist {self.dist!r}; use 'logit_normal' or 'uniform'")
        return shift_t(t, self.shift)


SCHEDULE = Schedule()  # the default: logit-normal shifted by 3


def _check_clip_shape(model: DiT, frames: torch.Tensor) -> None:
    c = model.config
    if tuple(frames.shape[1:]) != (c.frames, c.height, c.width):
        raise ValueError(
            f"clips are {tuple(frames.shape[1:])}, model expects {(c.frames, c.height, c.width)}"
        )


def clean_prefix(t: torch.Tensor, context: torch.Tensor, tubelet_frames: int) -> torch.Tensor:
    """Per-tubelet-frame times (B, tubelet_frames): 1 for the first context[i] of clip
    i, which are clean, and t[i] for the rest, which share the clip's noise level."""
    block = torch.arange(tubelet_frames, device=t.device)
    return torch.where(block[None] < context[:, None], torch.ones_like(t)[:, None], t[:, None])


def _velocity_loss(
    model: DiT,
    x1,
    x0,
    t,
    actions: torch.Tensor | None = None,
    context: torch.Tensor | None = None,
):
    """MSE of the predicted velocity. With `context` (B,) ints, clip i's first
    context[i] tubelet-frames are clean and excluded: at t = 1 the noise is gone
    from the input, so x1 - x0 there is unpredictable and would only add a floor of
    1.0 to the loss and gradients toward nothing."""
    if context is None:
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        return F.mse_loss(model(xt, t, actions), x1 - x0)
    gt, gh, gw = model.config.grid
    tb = clean_prefix(t, context, gt)
    tt = tb.repeat_interleave(gh * gw, dim=1)[..., None]  # each token gets its block's t
    xt = (1 - tt) * x0 + tt * x1
    err = (model(xt, tb, actions) - (x1 - x0)).square().mean(dim=-1)  # (B, N)
    noisy = torch.arange(gt, device=x1.device)[None] >= context[:, None]
    keep = noisy.repeat_interleave(gh * gw, dim=1).to(err.dtype)
    return (err * keep).sum() / keep.sum()


def drop_actions(
    actions: torch.Tensor, p: float, null: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Replace whole action sequences with the null action, each with probability p.

    Whole sequences, not scattered actions: the unconditional branch that
    classifier-free guidance steers away from has to be a model that saw no actions
    at all, not one that saw most of them.
    """
    if p <= 0:
        return actions
    drop = torch.rand(actions.shape[0], device=actions.device, generator=generator) < p
    return torch.where(drop[:, None], torch.full_like(actions, null), actions)


def flow_matching_loss(
    model: DiT,
    frames: torch.Tensor,
    actions: torch.Tensor | None = None,
    schedule: Schedule = SCHEDULE,
    action_dropout: float = 0.0,
    context_prob: float = 0.0,
) -> torch.Tensor:
    """Mean squared error between predicted and true velocity, at random noise levels.

    frames: (B, T, H, W) bool clips matching the model's DiTConfig. Dataset clips
    have one more frame than actions, so DinoClips(clip_len=31) gives 32 frames.
    actions: (B, T - 1) ints for an action-conditioned model, else None.
    `action_dropout` is the share of sequences replaced by the null action, which is
    what later lets `sample` use classifier-free guidance.

    `context_prob` is the share of clips trained as a rollout step: a clean prefix
    of 1 to gt - 1 tubelet-frames (uniformly), at t = 1 and out of the loss, and the
    rest at the clip's one noise level. The others train as before. It is what lets
    `rollout` condition on frames it has already generated.

    The value depends on `schedule`: noisier levels have a higher loss, so training
    losses under different schedules can't be compared. Use `validation_loss` for that.
    """
    _check_clip_shape(model, frames)
    x1 = encode(frames, model.config.patching, model.config.channels,
                model.config.colors)
    x0 = torch.randn_like(x1)
    t = schedule.sample(x1.shape[0], x1.device)
    if actions is not None and action_dropout:
        actions = drop_actions(actions, action_dropout, model.config.actions)
    # A reference (DiTConfig.reference) is a clean prefix every clip has: tubelet-frame
    # 0, at t = 1 and out of the loss. A rollout step's prefix comes on top of it.
    base = int(model.config.reference)
    b, gt = x1.shape[0], model.config.grid[0]
    context = torch.full((b,), base, device=x1.device) if base else None
    if context_prob > 0:
        if gt - base < 2:
            raise ValueError("context_prob needs at least two tubelet-frames per clip")
        k = base + torch.randint(1, gt - base, (b,), device=x1.device)
        use = torch.rand(b, device=x1.device) < context_prob
        context = torch.where(use, k, torch.full_like(k, base))
    return _velocity_loss(model, x1, x0, t, actions, context)


VALIDATION_TS = tuple((i + 0.5) / 8 for i in range(8))  # 0.0625 ... 0.9375, evenly spaced


@torch.no_grad()
def validation_loss(
    model: DiT,
    frames: torch.Tensor,
    noise: torch.Tensor,
    actions: torch.Tensor | None = None,
    ts: tuple[float, ...] = VALIDATION_TS,
    context: int = 0,
) -> float:
    """The velocity loss averaged over a fixed, evenly spaced set of noise levels.

    With the same `frames` and `noise` every time, this is deterministic and does not
    depend on the training schedule, so it compares checkpoints and runs fairly.
    `noise` must have the shape of the tokens: (B, num_tokens, config.token_dim).

    `context` > 0 scores the rollout setting instead: the first `context`
    tubelet-frames of every clip are clean and the loss is over the rest. Only
    compare scores taken at the same `context`. A model's reference
    (DiTConfig.reference) is clean on top of `context`, and never scored.
    """
    _check_clip_shape(model, frames)
    x1 = encode(frames, model.config.patching, model.config.channels,
                model.config.colors)
    b = x1.shape[0]
    context += int(model.config.reference)
    prefix = torch.full((b,), context, device=x1.device) if context else None
    total = 0.0
    for t in ts:
        tt = torch.full((b,), t, device=x1.device)
        total += _velocity_loss(model, x1, noise, tt, actions, prefix).item()
    return total / len(ts)


@torch.no_grad()
def action_sensitivity(
    model: DiT,
    frames: torch.Tensor,
    noise: torch.Tensor,
    actions: torch.Tensor,
    ts: tuple[float, ...] = VALIDATION_TS,
    context: int = 0,
) -> dict[str, float]:
    """How much the loss depends on being handed the *right* actions.

    The same clips and the same noise, scored three ways: with the actions that
    really produced these frames, with another clip's actions (wrong, but the kind
    of thing a player might press), and with none at all. A model that ignores its
    conditioning scores the same three times, however low its loss is.

    This is the honest check that conditioning works. A conditioned model beating an
    unconditional one is confounded -- different weights, different training run --
    whereas these three numbers come from one model on one set of clips.

    "wrong" is only as wrong as the clips allow: in a quiet stretch the bot presses
    NOOP every frame, so another clip's actions can *be* this clip's actions and the
    two scores coincide through no fault of the model. Check the clips carry varied
    actions before reading anything into a small gap.
    """
    wrong = actions.roll(1, dims=0)
    return {
        "right": validation_loss(model, frames, noise, actions, ts, context),
        "wrong": validation_loss(model, frames, noise, wrong, ts, context),
        "none": validation_loss(model, frames, noise, None, ts, context),
    }


def sampling_times(steps: int, shift: float, device=None) -> torch.Tensor:
    """steps + 1 times from 0 (noise) to 1 (data), spaced evenly then shifted."""
    return shift_t(torch.linspace(0, 1, steps + 1, device=device), shift)


@torch.no_grad()
def sample(
    model: DiT,
    num_clips: int,
    steps: int = 50,
    generator: torch.Generator | None = None,
    threshold: bool = True,
    shift: float = 3.0,
    actions: torch.Tensor | None = None,
    guidance: float = 1.0,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generate clips from noise with Euler steps.

    `shift` should match training: it spends more of the steps at high noise, where
    the layout is decided. Returns (num_clips, T, H, W): bool pixels, or the raw
    +-1-ish values if `threshold` is False (useful for seeing how confident it is).

    `actions` is (num_clips, T - 1) for an action-conditioned model. `guidance` above
    1 is classifier-free guidance: each step is pushed away from what the model would
    predict with no actions at all, which makes the actions count for more. It costs
    a second forward pass per step.

    A model with a reference (DiTConfig.reference) needs `reference`: (num_clips,
    patch_t, H, W), the picture of each clip's world as its first frames. It is held
    clean and comes back as the first frames; the rest is made from noise.
    """
    c = model.config
    device = next(model.parameters()).device
    x = torch.randn(
        num_clips, c.num_tokens, c.token_dim, generator=generator, device=device
    )
    if actions is not None and actions.shape[0] != num_clips:
        raise ValueError(f"got {actions.shape[0]} action sequences for {num_clips} clips")
    hw = 0
    if c.reference:
        if reference is None:
            raise ValueError("this model needs a reference: the first frames of its clips")
        ref = encode(reference.to(device), c.patching, c.channels, c.colors)
        hw = ref.shape[1]
        x[:, :hw] = ref
    times = sampling_times(steps, shift, device)
    for t, t_next in zip(times[:-1], times[1:], strict=True):
        tt = t.expand(num_clips)  # the model holds a reference at t = 1 itself
        v = model(x, tt, actions)
        if guidance != 1.0 and actions is not None:
            uncond = model(x, tt, None)
            v = uncond + guidance * (v - uncond)
        x[:, hw:] = x[:, hw:] + (t_next - t) * v[:, hw:]
    if threshold:
        return decode(x, c.frames, c.height, c.width, c.patching, c.channels, c.colors)
    if c.channels != 1:
        raise ValueError("threshold=False is only for black-and-white models")
    return unpatchify(x, c.frames, c.height, c.width, c.patching)


@torch.no_grad()
def rollout(
    model: DiT,
    prompt: torch.Tensor,
    context: int,
    steps: int = 50,
    generator: torch.Generator | None = None,
    shift: float = 3.0,
    actions: torch.Tensor | None = None,
    guidance: float = 1.0,
) -> torch.Tensor:
    """Generate a clip one tubelet-frame at a time, each from the ones before it.

    `prompt` is (B, T, H, W) bool; only its first `context` tubelet-frames are used,
    and they come back unchanged. Each later tubelet-frame k starts from noise with
    every frame before it held clean (t = 1) -- the arrangement `context_prob`
    training shows the model -- and is then thresholded to exact +-1, so the next
    step is conditioned on a valid frame and not a blurry estimate of one. Frames
    after k move along with it, as in training, where they share k's noise level;
    only k is kept. `actions` (B, T - 1) cover the whole clip: frame f's tubelet sees
    the actions that produced it.

    Costs (gt - context) x steps forward passes, against `steps` for `sample`, since
    there is no KV cache. Meant for a causal model, where tubelet-frame k cannot see
    the noise ahead of it; a bidirectional model runs, but each step is then also
    shaped by frames that are still noise.
    """
    c = model.config
    gt, gh, gw = c.grid
    hw = gh * gw
    _check_clip_shape(model, prompt)
    if not 0 <= context < gt:
        raise ValueError(f"context must be 0..{gt - 1} tubelet-frames, got {context}")
    if c.reference and context < 1:
        raise ValueError("a model with a reference needs it in the context: context >= 1")
    device = next(model.parameters()).device
    b = prompt.shape[0]
    if actions is not None and actions.shape[0] != b:
        raise ValueError(f"got {actions.shape[0]} action sequences for {b} prompts")
    x = encode(prompt.to(device), c.patching, c.channels, c.colors)
    times = sampling_times(steps, shift, device)
    block = torch.arange(gt, device=device)
    for k in range(context, gt):
        start = k * hw
        x[:, start:] = torch.randn(
            b, c.num_tokens - start, c.token_dim, generator=generator, device=device
        )
        for t, t_next in zip(times[:-1], times[1:], strict=True):
            tb = torch.where(block < k, 1.0, t).expand(b, gt)
            v = model(x, tb, actions)
            if guidance != 1.0 and actions is not None:
                uncond = model(x, tb, None)
                v = uncond + guidance * (v - uncond)
            x[:, start:] += (t_next - t) * v[:, start:]
        x[:, start : start + hw] = snap(x[:, start : start + hw], c.colors)
    return decode(x, c.frames, c.height, c.width, c.patching, c.channels, c.colors)


def with_reference(model: DiT, frames: torch.Tensor,
                   actions: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """A prompt as a model with a reference (DiTConfig.reference) takes it: the
    prompt's first frame, twice, in front as the reference, and the null action for
    both. A model without one gets the prompt back unchanged. frames (B, F, H, W),
    actions (B, F - 1) or None."""
    c = model.config
    if not c.reference:
        return frames, actions
    pt = c.patching.patch_t
    first = frames[:, :1].expand(-1, pt, *frames.shape[2:])
    frames = torch.cat([first, frames], dim=1)
    if actions is not None and c.actions:
        null = torch.full((actions.shape[0], pt), c.actions, dtype=actions.dtype,
                          device=actions.device)
        actions = torch.cat([null, actions], dim=1)
    return frames, actions


class Stream:
    """Roll a causal model forward a tubelet-frame at a time, for as long as you like.

    The sampler behind real-time play: it keeps the keys and values of the frames
    already generated (a KV cache), so each sampling step runs only the new
    tubelet-frame's tokens, and it slides a window along so the model never sees
    more of the past than it was trained on.

        stream = Stream(model, prompt_frames, prompt_actions, steps=4)
        frames = stream.step(keys)  # (B, patch_t) actions -> (B, patch_t, H, W) bool

    `prompt_frames` (B, F, H, W) bool are real frames to start from, F a multiple of
    patch_t; `prompt_actions` (B, F - 1) the keys between them, or None. `keys[:, i]`
    is the key that produces new frame i: keys[:, 0] is pressed between the last frame
    so far and the first new one. Each new tubelet-frame is sampled with `steps`
    Euler steps at its own noise level, the past held clean, then thresholded to
    exact +-1 and cached -- the same thing `rollout` does, without recomputing the
    past every step. On the dino model 4 steps behave and look like 20.

    `window` is how many tubelet-frames the model sees at once, the new one included:
    at most the clip it was trained on, which is the default. Older ones leave the
    cache. Positions keep counting past the clip length; with RoPE only their
    differences matter, so a window that has slid along is the same as a fresh clip.
    Whether the model stays coherent that far is a separate question -- training
    never went past one clip. No classifier-free guidance: its unconditional branch
    would need a second cache, built without actions. Run the model in float32.

    A model with a reference (DiTConfig.reference) takes it as the prompt's first
    patch_t frames, as its clips have it; the prompt may be the reference alone. It
    never leaves the cache: the window holds it and the last `window - 1`
    tubelet-frames of the game, and as those slide on, its keys are moved along in
    time (`DiT.move_in_time`) so it always sits REFERENCE_GAP before the oldest,
    where it sat in training.
    """

    def __init__(
        self,
        model: DiT,
        prompt_frames: torch.Tensor,
        prompt_actions: torch.Tensor | None = None,
        steps: int = 4,
        window: int | None = None,
        shift: float = 3.0,
        generator: torch.Generator | None = None,
        start: int = 0,
    ) -> None:
        c = model.config
        gt, gh, gw = c.grid
        pt = c.patching.patch_t
        self.model, self.generator = model, generator
        self.window = window or gt
        if not 1 <= self.window <= gt:
            raise ValueError(f"window must be 1..{gt} tubelet-frames, got {self.window}")
        b, f = prompt_frames.shape[:2]
        if f == 0 or f % pt:
            raise ValueError(f"prompt must be a positive multiple of {pt} frames, got {f}")
        self.batch, self.hw, self.pt = b, gh * gw, pt
        self.device = next(model.parameters()).device
        self.times = sampling_times(steps, shift, self.device)
        self.cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.position = start
        self.reference = c.reference
        self.ref_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.ref_position = start - REFERENCE_GAP
        # A model with a reference may start from the reference alone (f == patch_t):
        # the first tubelet-frame is then made with nothing before it but the picture,
        # as in the training clips that have no clean prefix.

        tokens = encode(prompt_frames.to(self.device), c.patching, c.channels, c.colors)
        per_frame = None
        if c.actions:
            null = torch.full((b, 1), c.actions, device=self.device, dtype=torch.long)
            if prompt_actions is None:
                per_frame = null.expand(b, f)
            else:
                per_frame = torch.cat([null, prompt_actions.to(self.device).long()], dim=1)
        for j in range(f // pt):
            fa = None if per_frame is None else per_frame[:, j * pt : (j + 1) * pt]
            block = tokens[:, j * self.hw : (j + 1) * self.hw]
            if self.reference and j == 0:
                ones = torch.ones(b, device=self.device)
                _, self.ref_kv = self.model.forward_block(block, ones, fa, None,
                                                          self.ref_position)
                continue
            self._commit(block, fa)

    def _past(self) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """What the next tubelet-frame attends to: the reference, if any, and the cache.
        Order doesn't matter to attention without a mask; positions are in the keys."""
        if self.ref_kv is None:
            return self.cache
        if self.cache is None:
            return self.ref_kv
        return [(torch.cat([rk, k], dim=2), torch.cat([rv, v], dim=2))
                for (rk, rv), (k, v) in zip(self.ref_kv, self.cache, strict=True)]

    def _commit(self, tokens: torch.Tensor, frame_actions: torch.Tensor | None) -> None:
        """Cache a finished tubelet-frame's keys and values, from a pass at t = 1."""
        ones = torch.ones(self.batch, device=self.device)
        _, kv = self.model.forward_block(tokens, ones, frame_actions, self._past(), self.position)
        if self.cache is not None:
            kv = [
                (torch.cat([k0, k1], dim=2), torch.cat([v0, v1], dim=2))
                for (k0, v0), (k1, v1) in zip(self.cache, kv, strict=True)
            ]
        keep = (self.window - 1 - int(self.reference)) * self.hw
        self.cache = [(k[:, :, -keep:], v[:, :, -keep:]) for k, v in kv] if keep else None
        self.position += 1
        if self.ref_kv is not None:
            # REFERENCE_GAP before the oldest tubelet-frame still cached, as in training.
            oldest = self.position - (self.cache[0][0].shape[2] // self.hw if self.cache else 0)
            want = oldest - REFERENCE_GAP
            if want != self.ref_position:
                self.ref_kv = self.model.move_in_time(self.ref_kv, want - self.ref_position)
                self.ref_position = want

    def step(self, keys: torch.Tensor | None = None) -> torch.Tensor:
        """Generate the next tubelet-frame. keys: (B, patch_t) ints, or None."""
        work = self.work(keys)
        while True:
            try:
                next(work)
            except StopIteration as done:
                return done.value

    @torch.no_grad()
    def work(self, keys: torch.Tensor | None = None):
        """`step` in pieces, for a caller with other things to do in between -- showing
        frames on time -- that would rather not use a thread (on a Mac, a main thread
        waking every frame slows a worker thread's block by a quarter).

        Yields None after each sampling pass, then the finished frames *before* the
        pass that caches them, so they can go on screen ~9 ms sooner; returns the same
        frames. Run it to the end before the next `step` or `work`: the last piece is
        what puts this tubelet-frame in the cache.
        """
        c = self.model.config
        frame_actions = None
        if c.actions:
            if keys is None:
                frame_actions = torch.full(
                    (self.batch, self.pt), c.actions, device=self.device, dtype=torch.long
                )
            else:
                if tuple(keys.shape) != (self.batch, self.pt):
                    raise ValueError(
                        f"keys must be ({self.batch}, {self.pt}), got {tuple(keys.shape)}"
                    )
                frame_actions = keys.to(self.device).long()
        x = torch.randn(
            self.batch, self.hw, c.token_dim, generator=self.generator, device=self.device
        )
        past = self._past()  # joined once per tubelet-frame, not once per step
        for t, t_next in zip(self.times[:-1], self.times[1:], strict=True):
            v, _ = self.model.forward_block(
                x, t.expand(self.batch), frame_actions, past, self.position
            )
            x = x + (t_next - t) * v
            yield
        x = snap(x, c.colors)
        frames = decode(x, self.pt, c.height, c.width, c.patching, c.channels, c.colors)
        yield frames
        self._commit(x, frame_actions)
        return frames
