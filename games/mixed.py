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

The keys follow the run-and-gun's rules (FINDINGS 37), in every game: buttons act on
the press, so random keys hold the d-pad but tap A and B (`controller.random_keys`)
and bots tap too (`controller.Trigger`); keys change once per 2-frame tubelet
(`key_frames`), so a press always lands on a tubelet's first frame; and recording
lets go of whatever the lead-in held.

**Rare events, more often (`keep`, FINDINGS 64).** Some of what a model must learn is
in few clips (the dungeon: a gem in 1.3%, a life lost 2.4%, GAME OVER 0.2%). `keep`
maps events (`games.events` names: "kill", "gem taken", "life lost", "GAME OVER",
"come back", "strafe held", ...; "other" for a clip with none of them) to the chance
a clip showing it is kept; a clip is kept by the most-kept event it shows. Whether a
clip's keys are the bot's or random is drawn first and kept through the retries, so
the share of random keys stays `random_keys` whatever `keep` favours. Rejected clips
are thrown away, world and all: the cost is clips made per clip kept.

Pure numpy; the PyTorch dataset is `games.mixed_dataset.MixedClips`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from games import controller, events
from games.registry import GAMES as REGISTRY
from games.registry import MIX

DEFAULT = ("explore", "gunner")  # what "explore+gunner" means
NUM_ACTIONS = controller.NUM_KEYS
A_GAP, B_GAP = 16.0, 8.0  # mean frames between random taps of A and of B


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
    log: tuple[frozenset[str], ...] = ()  # each step's events (games.events), if watched


def record(game, act: Callable[[], int], to_game: Callable[[int], int],
           rng: np.random.Generator, clip_len: int, random_share: float, mean_hold: float,
           name: str, key_frames: int = 2, random: bool | None = None,
           watch: bool = False, hold_a: float = 0.0) -> Clip:
    """The next `clip_len` frames of `game`, the keys as controller keys: random ones
    (`random`, else drawn with `random_share`), or the bot's (`act` gives a controller
    key), each held for whole tubelets of `key_frames` frames (`controller.decides`).
    The buttons the game holds from the unrecorded lead-in are let go first, so a first
    press is never silently a held one. `watch` logs each step's events in `Clip.log`
    (the frames are the same either way)."""
    if random is None:
        random = bool(rng.random() < random_share)
    n = sum(controller.decides(t, key_frames) for t in range(clip_len))
    keys = (controller.random_keys(rng, n, mean_hold / key_frames, A_GAP / key_frames,
                                   B_GAP / key_frames, hold_a) if random else None)
    if hasattr(game, "release_buttons"):  # every game with buttons; not the explorer
        game.release_buttons()
    frames, actions, d, k, log = [game.render()], [], 0, 0, []
    for t in range(clip_len):
        if controller.decides(t, key_frames):
            k = int(keys[d]) if random else act()
            d += 1
        before = events.snapshot(game) if watch else None
        frames.append(game.step(to_game(k)))
        if watch:
            log.append(events.step_events(before, events.snapshot(game), k,
                                          actions[-1] if actions else controller.key()))
        actions.append(k)
    return Clip(np.stack(frames), np.array(actions, np.int64), name, random,
                tuple(map(frozenset, events.clip_events(log))))


def kept(clip: Clip, keep: dict[str, float]) -> float:
    """The chance `clip` is kept: that of the most-kept event it shows, at least
    `keep["other"]` (default 1)."""
    seen = events.named(clip.log)
    return max([p for e, p in keep.items() if e in seen] + [keep.get("other", 1.0)])


def game_clips(name: str, seed: int, clip_len: int = 32, random_keys: float = 0.5,
               mean_hold: float = 6.0, look: str = "random",
               keep: dict[str, float] | None = None, hold_a: float = 0.0,
               watch: bool = False) -> Iterator[Clip]:
    """One game's clips forever, each a new world entered at a random point. `look`:
    "random" (each world its own) or one of the game's `looks`, e.g. "classic" -- one
    look for every world, only the layout from the seed. `keep`: keep more of the
    clips with rare events (see the module's docstring); `hold_a`: random keys hold A
    through that share of d-pad holds (`controller.random_keys`); `watch`: log events.
    With neither, the stream is the one it always was."""
    e = REGISTRY[name]
    if look not in e.looks:
        raise ValueError(f"{name} has looks {e.looks}, not {look!r}")
    keep = dict(keep) if keep else None
    rng = np.random.default_rng(seed)
    while True:
        random = bool(rng.random() < random_keys) if keep else None
        while True:
            game = e.make(int(rng.integers(2**31)), look)
            bot = e.bot(np.random.default_rng(int(rng.integers(2**31))))
            e.warmup(game, bot, rng)
            if getattr(game, "done", False) and rng.random() > 0.1:
                continue
            clip = record(game, lambda g=game, b=bot: e.bot_key(b, g), e.to_game, rng,
                          clip_len, random_keys, mean_hold, name, random=random,
                          watch=watch or bool(keep), hold_a=hold_a)
            if not keep or rng.random() < kept(clip, keep):
                break
        yield clip


def _streams(seed: int, clip_len: int, random_keys: float, games: tuple[str, ...],
             look: str = "random", **kw) -> dict[str, Iterator[Clip]]:
    seeds = np.random.SeedSequence(seed).generate_state(len(games))
    return {name: game_clips(name, int(s), clip_len, random_keys, look=look, **kw)
            for name, s in zip(games, seeds, strict=True)}


def mixed_stream(seed: int, clip_len: int = 32, random_keys: float = 0.5,
                 weights: dict[str, float] | None = None,
                 games: tuple[str, ...] = DEFAULT, look: str = "random",
                 keep: dict[str, float] | None = None, hold_a: float = 0.0,
                 ) -> Iterator[Clip]:
    """Clips forever, deterministic from `seed`, each from one of `games` picked at
    random with `weights` (default: equal), every game in `look`; `keep` and `hold_a`
    as in `game_clips`, for every game."""
    rng = np.random.default_rng(seed)
    streams = _streams(seed, clip_len, random_keys, games, look, keep=keep, hold_a=hold_a)
    p = np.array([(weights or {}).get(name, 1.0) for name in games], float)
    p /= p.sum()
    while True:
        yield next(streams[games[int(rng.choice(len(games), p=p))]])


def interleaved(seed: int, clip_len: int = 32, random_keys: float = 0.5,
                games: tuple[str, ...] = DEFAULT, look: str = "random") -> Iterator[Clip]:
    """The games' clips in turn: a fixed validation set, each game equally represented."""
    streams = _streams(seed, clip_len, random_keys, games, look)
    while True:
        for name in games:
            yield next(streams[name])
