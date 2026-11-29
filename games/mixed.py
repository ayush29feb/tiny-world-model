"""Clips from several games at once, for one model of all of them.

    for clip in mixed_stream(seed=0, games=("explore", "gunner", "glide")):
        clip.frames, clip.actions, clip.game

Which games: any of games.registry's colour games (`MIX`: explorer, run-and-gun, Sky
Raid, Glide, Crossing, ...), by name. The goal is a general-purpose game world model,
so its input is what any game gets:
the controller (games/controller.py), 20 key combinations of a d-pad and buttons A
and B. Every clip's keys are controller keys, whichever game it is; the same press
is the same token in both games, and the model has to learn from the frames what it
does in the game on screen -- B shoots in the run-and-gun and does nothing in the
explorer. The games share a frame (64 x 96, 16 colours), so nothing else differs.

Each clip is a new world from a fresh seed (its own look and physics), entered at a
random point (the registry's `warmup`: a random HUD, then the bot playing a while, or
for some games a jump straight to a random place), then 32 frames recorded either by
the game's bot, its choices as controller keys, or by random controller keys -- all
20, buttons included, in every game, so that "B does nothing here" is learned rather
than never seen. A clip that starts on GAME OVER is kept one time in ten.

Pure numpy; the PyTorch dataset is `games.mixed_dataset.MixedClips`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from games import controller
from games.registry import GAMES as REGISTRY
from games.registry import MIX

DEFAULT = ("explore", "gunner")  # what "explore+gunner" means
NUM_ACTIONS = controller.NUM_KEYS


def parse(game: str) -> tuple[str, ...]:
    """A mix's games from its name: "explore+gunner", "skyraid+glide", or "all"."""
    names = MIX if game == "all" else tuple(game.split("+"))
    unknown = [n for n in names if n not in MIX]
    if unknown:
        raise ValueError(f"not colour games that mix: {unknown}; choose from {list(MIX)}")
    return names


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


def game_clips(name: str, seed: int, clip_len: int = 32, random_keys: float = 0.5,
               mean_hold: float = 6.0) -> Iterator[Clip]:
    """One game's clips forever, each a new world entered at a random point."""
    e = REGISTRY[name]
    rng = np.random.default_rng(seed)
    while True:
        game = e.make(int(rng.integers(2**31)), "random")
        bot = e.bot(np.random.default_rng(int(rng.integers(2**31))))
        e.warmup(game, bot, rng)
        if getattr(game, "done", False) and rng.random() > 0.1:
            continue
        yield record(game, lambda g=game, b=bot: e.bot_key(b, g), e.to_game, rng, clip_len,
                     random_keys, mean_hold, name)


def _streams(seed: int, clip_len: int, random_keys: float,
             games: tuple[str, ...]) -> dict[str, Iterator[Clip]]:
    seeds = np.random.SeedSequence(seed).generate_state(len(games))
    return {name: game_clips(name, int(s), clip_len, random_keys)
            for name, s in zip(games, seeds, strict=True)}


def mixed_stream(seed: int, clip_len: int = 32, random_keys: float = 0.5,
                 weights: dict[str, float] | None = None,
                 games: tuple[str, ...] = DEFAULT) -> Iterator[Clip]:
    """Clips forever, deterministic from `seed`, each from one of `games` picked at
    random with `weights` (default: equal)."""
    rng = np.random.default_rng(seed)
    streams = _streams(seed, clip_len, random_keys, games)
    p = np.array([(weights or {}).get(name, 1.0) for name in games], float)
    p /= p.sum()
    while True:
        yield next(streams[games[int(rng.choice(len(games), p=p))]])


def interleaved(seed: int, clip_len: int = 32, random_keys: float = 0.5,
                games: tuple[str, ...] = DEFAULT) -> Iterator[Clip]:
    """The games' clips in turn: a fixed validation set, each game equally represented."""
    streams = _streams(seed, clip_len, random_keys, games)
    while True:
        for name in games:
            yield next(streams[name])
