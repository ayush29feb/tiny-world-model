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
   - **random keys** (share `random_keys`): one of the 12 key combinations held for
     a geometric number of frames, ignoring the screen, on the clip's own game.
     These are what teach a model what the keys do rather than what the bot does.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from games.gunner.bots import Gunner
from games.gunner.game import NUM_ACTIONS, GunnerGame


def random_keys(rng: np.random.Generator, n: int, mean_hold: float) -> np.ndarray:
    """`n` keys from a player who never looks at the screen: one of the 12 key
    combinations, held for a geometric number of frames."""
    keys = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        hold = int(rng.geometric(1 / mean_hold))
        keys[i : i + hold] = rng.integers(NUM_ACTIONS)
        i += hold
    return keys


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


@dataclass(frozen=True)
class Clip:
    frames: np.ndarray  # (clip_len + 1, 64, 96) uint8 palette indices
    actions: np.ndarray  # (clip_len,) int64, 0..11 (games.gunner.action)
    start_tick: int  # frames into its game the clip starts
    lives: int  # lives left when it starts
    kills: int  # on the tally when it starts
    random: bool  # True if the keys came from random_keys, not the Gunner
    map_seed: int


def record(game: GunnerGame, player: Gunner, rng: np.random.Generator, clip_len: int,
           random_share: float, mean_hold: float) -> Clip:
    """The next `clip_len` frames of `game`, with random keys or `player`'s."""
    start = (game.tick, game.lives, game.kills)
    random = bool(rng.random() < random_share)
    keys = random_keys(rng, clip_len, mean_hold) if random else None
    frames, actions = [game.render()], []
    for t in range(clip_len):
        key = int(keys[t]) if random else int(player.act(game))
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
) -> Iterator[Clip]:
    """Clips forever, deterministic from `seed`. See the module docstring."""
    rng = np.random.default_rng(seed)
    while True:
        game = GunnerGame(seed=int(rng.integers(2**31)))
        player = Gunner(np.random.default_rng(int(rng.integers(2**31))))
        random_hud(game, rng)
        skip(game, player, int(rng.integers(max_skip + 1)))
        # It ended on the way in: a GAME OVER clip now and then is fine, a stream of
        # frozen frames is not.
        if game.done and rng.random() > 0.1:
            continue
        yield record(game, player, rng, clip_len, random_keys, mean_hold)
