"""Clips of the explorer: every clip a new map, with a random amount already explored.

    for clip in clip_stream(seed=0):
        clip.frames   # (33, 64, 96) uint8 palette indices
        clip.actions  # (32,) int64: frame[t] --actions[t]--> frame[t + 1]

How a clip is made:

1. **A new map** from a fresh seed.
2. **A random amount already explored:** a walker holds a random direction for a few
   tiles at a time, turning at obstacles, for 0 to `max_walk` steps -- taken with
   `ExploreGame.warp`, a whole tile at once with nothing drawn, so it costs ~11 us a
   step, not a frame's worth of drawing for every frame walked. It collects any
   treasure it walks over, as a player would. The frame shows the 31 x 57 tiles of
   the minimap around you; a few hundred steps range from an almost empty minimap to
   a mostly full one, and more would only reveal ground off screen.
3. **32 frames recorded,** either:
   - **the Explorer playing** (walks to treasure and unexplored ground; its keys
     follow the screen), or
   - **random keys** (share `random_keys`): a random direction or nothing, held for a
     geometric number of frames, ignoring the screen. Without these a model can learn
     to predict the bot from the frame instead of reading the keys -- in dino that
     taught it the bot never crashes.

**Keys change once per tubelet** (`key_frames`, 2 = the model's patch_t), as in the
run-and-gun (FINDINGS 37): actions[0] alone, then pairs (actions[2k - 1], actions[2k])
the same, so a key that starts a step always lands on a tubelet's first frame.

`clips_per_map` > 1 records several clips from each map, walking on a random amount
more between them: cheaper per clip, at the cost of clips that aren't independent.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from games.controller import decides
from games.explore.bots import DIRECTIONS, Explorer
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


def walk(game: ExploreGame, rng: np.random.Generator, steps: int, mean_tiles: float = 6.0) -> None:
    """Explore by walking `steps` tiles without drawing: hold a random direction for a
    geometric number of tiles (mean `mean_tiles`), and pick another when blocked."""
    key, left = DIRECTIONS[0], 0
    for _ in range(steps):
        if left <= 0:
            key, left = DIRECTIONS[int(rng.integers(4))], int(rng.geometric(1 / mean_tiles))
        if not game.warp(key):
            left = 0
        left -= 1


@dataclass(frozen=True)
class Clip:
    frames: np.ndarray  # (clip_len + 1, 64, 96) uint8 palette indices
    actions: np.ndarray  # (clip_len,) int64, values from games.explore.Action
    start_tick: int  # frames into its map the clip starts (walked tiles count 4 each)
    explored: int  # tiles explored when the clip starts
    random: bool  # True if the keys came from random_keys, not the Explorer
    map_seed: int  # the map it was recorded on


def record(game: ExploreGame, player: Explorer, rng: np.random.Generator, clip_len: int,
           random_share: float, mean_hold: float, key_frames: int = 2) -> Clip:
    """The next `clip_len` frames of `game`, with random keys or `player`'s, each key
    held for whole tubelets of `key_frames` frames."""
    start = (game.tick, game.explored_count)
    random = bool(rng.random() < random_share)
    n = sum(decides(t, key_frames) for t in range(clip_len))
    keys = random_keys(rng, n, mean_hold / key_frames) if random else None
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
    max_walk: int = 600,
    random_keys: float = 0.5,
    mean_hold: float = 8.0,
    clips_per_map: int = 1,
    key_frames: int = 2,
) -> Iterator[Clip]:
    """Clips forever, deterministic from `seed`. See the module docstring."""
    rng = np.random.default_rng(seed)
    while True:
        game = ExploreGame(seed=int(rng.integers(2**31)))
        player = Explorer(np.random.default_rng(int(rng.integers(2**31))))
        for _ in range(clips_per_map):
            walk(game, rng, int(rng.integers(max_walk + 1)))
            player.path = []  # whatever it planned is stale after the walk
            yield record(game, player, rng, clip_len, random_keys, mean_hold, key_frames)
