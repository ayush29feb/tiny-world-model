"""Each game's clips, as training sees them: one entry per game in GAMES.

An entry says what shape a model of the game must have, which looks its worlds come
in, and how to make its two streams: the training dataset (a DataLoader's
IterableDataset, one stream per worker) and a list of fixed clips (validation and the
sample GIFs). Clips have one more frame than actions, so a model of `frames` frames
asks for `clip_len = frames - 1`. Game modules are imported only when used.

A "+"-joined list of colour games ("explore+gunner") or "all" is a mix through the
shared 20-key controller (games/controller.py, games/mixed.py).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

from tiny_world_model.config import DataConfig


@dataclass(frozen=True)
class GameData:
    shape: dict  # the model settings the clips need: height, width, channels, actions
    dataset: Callable  # (data, seed, clip_len) -> an IterableDataset
    stream: Callable  # (data, seed, clip_len) -> an iterator of clips
    looks: tuple[str, ...] = ("random",)

    def clips(self, data: DataConfig, seed: int, clip_len: int, n: int) -> list:
        """The first `n` clips of the stream for `seed`: fixed, so comparable."""
        return list(itertools.islice(self.stream(data, seed, clip_len), n))

    def check(self, data: DataConfig, model) -> None:
        """Refuse a look the game doesn't have, or a model that doesn't fit its clips."""
        if data.look not in self.looks:
            raise ValueError(f"look {data.look!r}: {data.game!r} has {self.looks}")
        wrong = [f"{k}={getattr(model, k)} (the game needs {v})" for k, v in self.shape.items()
                 if getattr(model, k) != v and not (k == "actions" and model.actions == 0)]
        if wrong:
            raise ValueError(f"model doesn't fit {data.game!r} clips: " + ", ".join(wrong))


def _dino_dataset(d, seed, n):
    from games.dino.dataset import DinoClips
    return DinoClips(seed=seed, clip_len=n, random_keys=d.random_keys)


def _dino_stream(d, seed, n):  # bot-only, so every validation loss stays comparable
    from games.dino import clip_stream
    return clip_stream(seed, clip_len=n)


def _explore_dataset(d, seed, n):
    from games.explore.dataset import ExploreClips
    return ExploreClips(seed=seed, clip_len=n, random_keys=d.random_keys)


def _explore_stream(d, seed, n):
    from games.explore.rollout import clip_stream
    return clip_stream(seed, clip_len=n)


def _gunner_dataset(d, seed, n):
    from games.gunner.dataset import GunnerClips
    return GunnerClips(seed=seed, clip_len=n, random_keys=d.random_keys, look=d.look)


def _gunner_stream(d, seed, n):
    from games.gunner.rollout import clip_stream
    return clip_stream(seed, clip_len=n, look=d.look)


def _mixed_dataset(d, seed, n):
    from games.mixed import parse
    from games.mixed_dataset import MixedClips
    return MixedClips(seed=seed, clip_len=n, random_keys=d.random_keys, games=parse(d.game))


def _mixed_stream(d, seed, n):  # each game in turn
    from games.mixed import interleaved, parse
    return interleaved(seed, clip_len=n, games=parse(d.game))


COLOUR = {"height": 64, "width": 96, "channels": 4}
GAMES = {
    "dino": GameData({"height": 48, "width": 128, "channels": 1, "actions": 3},
                     _dino_dataset, _dino_stream),
    "explore": GameData({**COLOUR, "actions": 5}, _explore_dataset, _explore_stream),
    "gunner": GameData({**COLOUR, "actions": 12}, _gunner_dataset, _gunner_stream,
                       looks=("random", "classic", "jungle", "desert", "snow", "fortress")),
}
MIXED = GameData({**COLOUR, "actions": 20}, _mixed_dataset, _mixed_stream)


def game_data(game: str) -> GameData:
    """The entry for `game`; a mix's names are checked here, before any GPU starts."""
    if game == "all" or "+" in game:
        from games.mixed import parse

        parse(game)
        return MIXED
    if game not in GAMES:
        raise ValueError(f"game must be one of {sorted(GAMES)}, a '+' mix, or 'all'; got {game!r}")
    return GAMES[game]
