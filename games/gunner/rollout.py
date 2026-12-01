"""Clips of the run-and-gun: every clip a new level, from a random point in a game.

    for clip in clip_stream(seed=0):
        clip.frames   # (33, 64, 96) uint8 palette indices
        clip.actions  # (32,) int64, 0..11: frame[t] --actions[t]--> frame[t + 1]

How a clip is made:

1. **A new level** from a fresh seed.
2. **A random way in:** half the games start with a random tally and lives (0-60
   kills, 1-3 lives; `random_hud`), then the Gunner bot plays 0 to `max_skip` frames
   without drawing (~12 us a frame), so clips start anywhere from the first screen
   to well into a run. The bot alone never gets past ~22 kills, and the tally's
   second row starts at 24; the counts are only displayed, so starting them anywhere
   shows a model every state of the HUD a good player reaches. If the game ends on
   the way, a new one starts (kept 10% of the time).
3. **32 frames recorded,** either:
   - **the Gunner playing** (its keys follow the screen), or
   - **random keys** (share `random_keys`): the direction held, the buttons tapped,
     ignoring the screen, played on the clip's own game, so the frames are what
     those keys did. These teach a model what the keys do, not what the bot does.

**Keys change once per tubelet** (`key_frames`, 2 = the model's patch_t). The model
adds up the two actions of a tubelet's two frames, so "fire, nothing" and "nothing,
fire" reach it as the same input though the shot appears a frame apart. Recorded
keys therefore hold for whole tubelets: actions[0] alone (frame 0 has no action),
then pairs (actions[2k - 1], actions[2k]) the same. A press then always lands on a
tubelet's first frame, and its effect has one time it can happen. The buttons the
game holds from the unrecorded lead-in are cleared when recording starts, so a
first press is never silently a held one.

**A reference** (`reference=True`, for a model with DiTConfig.reference): the clip's
first two frames are another moment of the same game -- a copy of the level played
from its start by the bot for a random 0 to `max_skip` frames (`reference_frame`) --
and their actions the null action (12). It shows the world the clip is in, not the
clip; the model is told it is the reference only by where it sits (its RoPE
position). The clip keeps its length: two fewer frames are played.

**A sprite sheet** (`reference="sheet"`): the same, but the two frames are the
world's sprite sheet (games/gunner/sheet.py) -- every sprite of the world in a fixed
layout -- instead of a moment of play. The stream draws exactly the random numbers a
reference frame would (`skip_reference`), so the clips themselves, and a validation
set made from them, are the same clips either way: only the reference differs.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from games.gunner.bots import Gunner
from games.gunner.game import ACTION_NAMES, GunnerGame
from games.gunner.sheet import sprite_sheet

NULL = len(ACTION_NAMES)  # the null action: a model's "no key", for the reference


def random_keys(rng: np.random.Generator, n: int, mean_hold: float,
                fire_gap: float = 8.0, jump_gap: float = 24.0) -> np.ndarray:
    """`n` keys from a player who never looks at the screen. The direction (none,
    left, right) is held for a geometric number of frames (mean `mean_hold`); jump and
    fire are tapped: each pressed for 1-2 frames after a geometric gap (mean
    `fire_gap`, `jump_gap`), independently. A jump lasts ~22 frames, so jump taps come
    about that often: every 8 frames had the hero in the air 59% of the time and
    a third of its presses landing mid-air. Buttons act on the press (`buttons_on_press`), so a
    held one would mostly record presses that do nothing; taps make most of them count."""
    move = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        hold = int(rng.geometric(1 / mean_hold))
        move[i : i + hold] = rng.integers(3)
        i += hold

    def taps(mean_gap: float) -> np.ndarray:
        on = np.zeros(n, dtype=np.int64)
        i = int(rng.geometric(1 / mean_gap)) - 1
        while i < n:
            length = int(rng.integers(1, 3))
            on[i : i + length] = 1
            i += length + int(rng.geometric(1 / mean_gap))
        return on

    return move * 4 + taps(jump_gap) * 2 + taps(fire_gap)


def random_hud(game: GunnerGame, rng: np.random.Generator, share: float = 0.5) -> None:
    """With chance `share`, start `game` with 0-60 kills on the tally and 1-3 lives."""
    if rng.random() < share:
        game.kills = int(rng.integers(0, 61))
        game.lives = int(rng.integers(1, game.config.lives + 1))
        game._frame = None


def skip(game: GunnerGame, player: Gunner, frames: int) -> None:
    """Let the bot play `frames` frames without drawing them."""
    for _ in range(frames):
        if game.done:
            return
        game.step(player.act(game), render=False)


def reference_frame(game: GunnerGame, rng: np.random.Generator, max_skip: int) -> np.ndarray:
    """A frame of `game`'s level at another moment: a copy started over from the
    level's beginning, a random HUD, and the bot playing 0 to `max_skip` frames
    undrawn. A game that ends on the way gives its opening screen instead. `game`
    itself is untouched."""
    g = game.clone()
    g.reset()  # the same level, from its start
    random_hud(g, rng)
    player = Gunner(np.random.default_rng(int(rng.integers(2**31))))
    skip(g, player, int(rng.integers(max_skip + 1)))
    if g.done:
        g.reset()
    return g.render()


def skip_reference(game: GunnerGame, rng: np.random.Generator, max_skip: int) -> None:
    """Draw from `rng` exactly what `reference_frame(game, rng, max_skip)` draws,
    without playing: what a stream with a sprite sheet does so its clips stay the
    ones a stream with a reference frame makes."""
    if rng.random() < 0.5:  # random_hud
        rng.integers(0, 61)
        rng.integers(1, game.config.lives + 1)
    rng.integers(2**31)  # the bot's seed
    rng.integers(max_skip + 1)  # how far it plays


@dataclass(frozen=True)
class Clip:
    frames: np.ndarray  # (clip_len + 1, 64, 96) uint8 palette indices
    actions: np.ndarray  # (clip_len,) int64, 0..11 (games.gunner.action)
    start_tick: int  # frames into its game the clip starts
    lives: int  # lives left when it starts
    kills: int  # on the tally when it starts
    random: bool  # True if the keys came from random_keys, not the Gunner
    map_seed: int


def decides(t: int, key_frames: int) -> bool:
    """Whether the key may change at action t: 0, then the first action of each
    tubelet (t = 1, 3, 5, ... for key_frames 2)."""
    return t == 0 or (t - 1) % key_frames == 0 or key_frames == 1


def record(game: GunnerGame, player: Gunner, rng: np.random.Generator, clip_len: int,
           random_share: float, mean_hold: float, key_frames: int = 2) -> Clip:
    """The next `clip_len` frames of `game`, with random keys or `player`'s, each key
    held for whole tubelets of `key_frames` frames (see the module docstring)."""
    start = (game.tick, game.lives, game.kills)
    random = bool(rng.random() < random_share)
    n = sum(decides(t, key_frames) for t in range(clip_len))
    keys = (random_keys(rng, n, mean_hold / key_frames, 8.0 / key_frames, 24.0 / key_frames)
            if random else None)
    game.jump_held = game.shoot_held = False
    frames, actions, d, key = [game.render()], [], 0, 0
    for t in range(clip_len):
        if decides(t, key_frames):
            key = int(keys[d]) if random else int(player.act(game))
            d += 1
        frames.append(game.step(key))
        actions.append(key)
    return Clip(np.stack(frames), np.array(actions, np.int64), *start, random=random,
                map_seed=game.seed)


def clip_stream(
    seed: int,
    clip_len: int = 32,
    max_skip: int = 900,
    random_keys: float = 0.5,
    mean_hold: float = 6.0,
    look: str = "random",
    key_frames: int = 2,
    reference: bool | str = False,
) -> Iterator[Clip]:
    """Clips forever, deterministic from `seed`. See the module docstring. `look`
    "classic" keeps every level in the hand-made look and physics (one cast, one
    gravity), "random" draws each level's own (classic 1 in 10). `reference` makes
    the first two frames another moment of the same game (True or "frame":
    `reference_frame`) or the world's sprite sheet ("sheet": `sheet.sprite_sheet`)."""
    if reference not in (False, True, "frame", "sheet"):
        raise ValueError(f"reference must be False, True, 'frame' or 'sheet', got {reference!r}")
    rng = np.random.default_rng(seed)
    while True:
        game = GunnerGame(seed=int(rng.integers(2**31)), theme=look)
        player = Gunner(np.random.default_rng(int(rng.integers(2**31))))
        random_hud(game, rng)
        skip(game, player, int(rng.integers(max_skip + 1)))
        # It ended on the way in: a GAME OVER clip now and then is fine, a stream of
        # frozen frames is not.
        if game.done and rng.random() > 0.1:
            continue
        if not reference:
            yield record(game, player, rng, clip_len, random_keys, mean_hold, key_frames)
            continue
        if reference == "sheet":
            skip_reference(game, rng, max_skip)
            ref = sprite_sheet(game)
        else:
            ref = reference_frame(game, rng, max_skip)
        clip = record(game, player, rng, clip_len - 2, random_keys, mean_hold, key_frames)
        yield replace(clip, frames=np.concatenate([np.stack([ref, ref]), clip.frames]),
                      actions=np.concatenate([[NULL, NULL], clip.actions]).astype(np.int64))
