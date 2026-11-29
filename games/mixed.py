"""Clips from several games at once, for one model of all of them.

    for clip in mixed_stream(seed=0):        # explorer and run-and-gun clips
        clip.frames, clip.actions, clip.game

The goal is a general-purpose game world model, so its input is what any game gets:
the controller (games/controller.py), 20 key combinations of a d-pad and buttons A
and B. Every clip's keys are controller keys, whichever game it is; the same press
is the same token in both games, and the model has to learn from the frames what it
does in the game on screen -- B shoots in the run-and-gun and does nothing in the
explorer. The games share a frame (64 x 96, 16 colours), so nothing else differs.

Each clip is made like that game's own clips (a new map or level, entered at a
random point), then 32 frames recorded either by the game's bot, its keys read as
the controller, or by random controller keys -- all 20, buttons included, in both
games, so that "B does nothing here" is learned rather than never seen.

Pure numpy; the PyTorch dataset is `games.mixed_dataset.MixedClips`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from games import controller

GAMES = ("explore", "gunner")
NUM_ACTIONS = controller.NUM_KEYS


@dataclass(frozen=True)
class Clip:
    frames: np.ndarray  # (clip_len + 1, 64, 96) uint8 palette indices
    actions: np.ndarray  # (clip_len,) int64 controller keys, 0..19
    game: str
    random: bool  # random controller keys rather than the game's bot


def record(game, act: Callable[[], int], to_game: Callable[[int], int],
           rng: np.random.Generator, clip_len: int, random_share: float, mean_hold: float,
           name: str) -> Clip:
    """The next `clip_len` frames of `game`, the keys as controller keys: random ones,
    or the bot's (`act` gives a controller key)."""
    random = bool(rng.random() < random_share)
    keys = controller.random_keys(rng, clip_len, mean_hold) if random else None
    frames, actions = [game.render()], []
    for t in range(clip_len):
        k = int(keys[t]) if random else act()
        frames.append(game.step(to_game(k)))
        actions.append(k)
    return Clip(np.stack(frames), np.array(actions, np.int64), name, random)


def explore_clips(seed: int, clip_len: int = 32, random_keys: float = 0.5,
                  max_walk: int = 600, mean_hold: float = 8.0) -> Iterator[Clip]:
    from games.explore.bots import Explorer
    from games.explore.game import ExploreGame
    from games.explore.rollout import walk

    rng = np.random.default_rng(seed)
    while True:
        game = ExploreGame(seed=int(rng.integers(2**31)))
        bot = Explorer(np.random.default_rng(int(rng.integers(2**31))))
        walk(game, rng, int(rng.integers(max_walk + 1)))
        yield record(game, lambda g=game, b=bot: controller.from_explore(b.act(g)),
                     controller.to_explore, rng, clip_len, random_keys, mean_hold, "explore")


def gunner_clips(seed: int, clip_len: int = 32, random_keys: float = 0.5,
                 max_skip: int = 900, mean_hold: float = 6.0) -> Iterator[Clip]:
    from games.gunner.bots import Gunner
    from games.gunner.game import GunnerGame
    from games.gunner.rollout import random_hud, skip

    rng = np.random.default_rng(seed)
    while True:
        game = GunnerGame(seed=int(rng.integers(2**31)))
        bot = Gunner(np.random.default_rng(int(rng.integers(2**31))))
        random_hud(game, rng)  # every tally and lives count, not just the bot's ~22 kills
        skip(game, bot, int(rng.integers(max_skip + 1)))
        if game.done and rng.random() > 0.1:  # a GAME OVER clip now and then, not often
            continue
        yield record(game, lambda g=game, b=bot: controller.from_gunner(b.act(g)),
                     controller.to_gunner, rng, clip_len, random_keys, mean_hold, "gunner")


STREAMS = {"explore": explore_clips, "gunner": gunner_clips}


def _streams(seed: int, clip_len: int, random_keys: float) -> dict[str, Iterator[Clip]]:
    seeds = np.random.SeedSequence(seed).generate_state(len(GAMES))
    return {name: STREAMS[name](int(s), clip_len, random_keys) for name, s in zip(GAMES, seeds,
                                                                               strict=True)}


def mixed_stream(seed: int, clip_len: int = 32, random_keys: float = 0.5,
                 weights: dict[str, float] | None = None) -> Iterator[Clip]:
    """Clips forever, deterministic from `seed`, each from one game picked at random
    with `weights` (default: equal)."""
    rng = np.random.default_rng(seed)
    streams = _streams(seed, clip_len, random_keys)
    p = np.array([(weights or {}).get(name, 1.0) for name in GAMES], float)
    p /= p.sum()
    while True:
        yield next(streams[GAMES[int(rng.choice(len(GAMES), p=p))]])


def interleaved(seed: int, clip_len: int = 32, random_keys: float = 0.5) -> Iterator[Clip]:
    """The games' clips in turn: a fixed validation set, each game equally represented."""
    streams = _streams(seed, clip_len, random_keys)
    while True:
        for name in GAMES:
            yield next(streams[name])
