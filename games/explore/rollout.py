"""Clips of the explorer, grabbed from bots that are always playing.

The same shape as games/dino/rollout.py: a room of bots, each exploring its own
endless map; asking for a clip picks a bot at random and records its next
`clip_len` frames, so clips start at every point of a game and neighbouring clips
come from different maps. Pure numpy; games.explore.dataset wraps it for PyTorch.

A clip is `clip_len` actions and the `clip_len + 1` frames around them:
frame[t] --action[t]--> frame[t + 1].

Two kinds of clip, as dino needed:

- **The bot's own play** (the Explorer): walks to treasure and unexplored ground,
  sometimes back to where it has been. Its keys follow the screen.
- **Random keys** (share `random_keys`): played on a clone of a bot's game with keys
  that ignore the screen -- a random direction (or nothing) held for a geometric
  number of frames. Without these, a model can learn to predict the bot from the
  frame instead of reading the keys; in dino that taught it the bot never crashes.
  The clip starts wherever the bot has got to, and the bot's own game carries on
  unrecorded, so random play never costs it its progress.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from games.explore.bots import Explorer
from games.explore.game import Action, ExploreGame


def random_keys(rng: np.random.Generator, n: int, mean_hold: float) -> np.ndarray:
    """`n` keys from a player who never looks at the screen: a key chosen uniformly
    (a direction or nothing), held for a geometric number of frames."""
    keys = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        hold = int(rng.geometric(1 / mean_hold))
        keys[i : i + hold] = rng.integers(len(Action))
        i += hold
    return keys


@dataclass(frozen=True)
class Clip:
    frames: np.ndarray  # (clip_len + 1, 64, 96) uint8 palette indices
    actions: np.ndarray  # (clip_len,) int64, values from games.explore.Action
    start_tick: int  # frames into its map the clip starts
    explored: int  # tiles explored when the clip starts: how full the minimap is
    random: bool  # True if the keys came from random_keys, not the bot


class Bot:
    """One Explorer, on one map after another (a new one every `max_episode_frames`)."""

    def __init__(self, rng: np.random.Generator, max_episode_frames: int, random_keys: float,
                 mean_hold: float):
        self.rng = rng
        self.max_episode_frames = max_episode_frames
        self.random_keys = random_keys
        self.mean_hold = mean_hold
        self.game = ExploreGame(seed=int(rng.integers(2**31)))
        self.player = Explorer(np.random.default_rng(int(rng.integers(2**31))))
        self.frame = self.game.render()

    def _new_map(self) -> None:
        self.frame = self.game.reset(seed=int(self.rng.integers(2**31)))
        self.player = Explorer(np.random.default_rng(int(self.rng.integers(2**31))))

    def fast_forward(self, frames: int) -> None:
        for _ in range(frames):
            if self.game.tick >= self.max_episode_frames:
                self._new_map()
            self.frame = self.game.step(self.player.act(self.game))

    def record(self, clip_len: int) -> Clip:
        if self.game.tick >= self.max_episode_frames:
            self._new_map()
        start = (self.game.tick, self.game.explored_count)
        frames = [self.frame]
        if self.random_keys and self.rng.random() < self.random_keys:
            branch = self.game.clone()
            keys = random_keys(self.rng, clip_len, self.mean_hold)
            frames += [branch.step(int(k)) for k in keys]
            self.fast_forward(clip_len)  # the bot's own game goes on, unrecorded
            return Clip(np.stack(frames), keys, *start, random=True)
        keys = []
        for _ in range(clip_len):
            key = self.player.act(self.game)
            self.frame = self.game.step(key)
            frames.append(self.frame)
            keys.append(int(key))
        return Clip(np.stack(frames), np.array(keys, np.int64), *start, random=False)


def clip_stream(
    seed: int,
    clip_len: int = 32,
    num_bots: int = 64,
    max_episode_frames: int = 3000,
    random_keys: float = 0.5,
    mean_hold: float = 8.0,
) -> Iterator[Clip]:
    """Clips forever, each from a randomly chosen bot. Deterministic from `seed`.

    At startup every bot plays a random number of frames up to `max_episode_frames`,
    so the room starts spread across every stage of exploring a map -- empty
    minimaps and full ones -- from the first clip. `mean_hold` is in frames; a step
    takes 4, so the default holds a random key for about two tiles.
    """
    rng = np.random.default_rng(seed)
    bots = [Bot(rng, max_episode_frames, random_keys, mean_hold) for _ in range(num_bots)]
    for bot in bots:
        bot.fast_forward(int(rng.integers(max_episode_frames)))
    while True:
        yield bots[int(rng.integers(num_bots))].record(clip_len)
