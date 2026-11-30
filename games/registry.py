"""Every game, in one table: how to make it, play it, watch a bot play it, and tune it.

`GAMES[name]` is an `Entry`. The launcher (games/launcher.py) shows them all; the
mixed training stream (games/mixed.py) draws clips from those with `in_mix`.

Every entry speaks controller keys (games/controller.py): `to_game` turns one into
the game's own action, and its bot's choices come back as controller keys. `params`
are the world's numbers a person can turn (gravity, speeds, gap sizes, how busy it
is); `set_param` changes one and restarts the same world with it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from games import controller as C


@dataclass
class Entry:
    name: str
    title: str
    controls: str  # what the controller does, in words
    make: Callable[[int | None, str], object]  # (seed, look) -> game
    looks: tuple[str, ...]  # the default first: "classic" (hand-made), then "random"
    to_game: Callable[[int], int]  # controller key -> the game's action
    bot: Callable[[np.random.Generator], object] | None  # -> an object with act(game)
    bot_key: Callable[[object, object], int] | None  # (bot, game) -> controller key
    params: Callable[[object], dict[str, float]]
    set_param: Callable[[object, str, float], None]
    warmup: Callable[[object, object, np.random.Generator], None]  # (game, bot, rng)
    in_mix: bool = True  # 64 x 96 colour, so it trains with the rest
    colour: bool = True


def _same(k: int) -> int:
    return k


def _numbers(obj) -> dict[str, float]:
    """A theme dataclass's plain numbers: the knobs."""
    out = {}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and f.name not in (
                "sky", "sky2", "split", "cloud"):
            out[f.name] = v
    return out


def _set_number(game, name: str, value: float) -> None:
    old = getattr(game.theme, name)
    setattr(game.theme, name, type(old)(value))
    game.reset()


# --- explorer ------------------------------------------------------------------------

def _explore_make(seed, look):
    from games.explore.game import ExploreGame
    return ExploreGame(seed=seed, theme=look)


def _explore_params(g) -> dict[str, float]:
    from games.explore.game import ExploreConfig
    return {k: getattr(g.config, k) for k in (
        "step_frames", "water", "sand", "forest", "rock_chance", "flower_chance",
        "gold_chance", "diamond_chance", "elevation_scale", "forest_scale")
        if isinstance(getattr(ExploreConfig(), k), (int, float))}


def _explore_set(g, name, value) -> None:
    old = getattr(g.config, name)
    g.theme.params = {**g.theme.params, name: type(old)(value)}
    g.reset()


def _explore_warmup(g, bot, rng) -> None:
    from games.explore.rollout import walk
    walk(g, rng, int(rng.integers(0, 601)))


def _explore_bot(rng):
    from games.explore.bots import Explorer
    return Explorer(rng)


# --- run-and-gun ---------------------------------------------------------------------

def _gunner_make(seed, look):
    from games.gunner.game import GunnerGame
    return GunnerGame(seed=seed, theme=look)


def _gunner_params(g) -> dict[str, float]:
    p = {k: getattr(g.config, k) for k in (
        "gravity", "jump_speed", "run_speed", "bullet_speed", "shot_cooldown",
        "turret_period", "enemy_bullet_speed", "soldier_speed")}
    for k, v in g.theme.looks[0].params.items():
        p[f"zone1 {k}"] = v
    return p


def _gunner_set(g, name, value) -> None:
    if name.startswith("zone1 "):
        key = name.split(" ", 1)[1]
        look = g.theme.looks[0]
        look.params = {**look.params, key: type(look.params[key])(value)}
    else:
        g.theme.physics = {**g.theme.physics, name: type(getattr(g.config, name))(value)}
    g.reset()


def _gunner_warmup(g, bot, rng) -> None:
    from games.gunner.rollout import random_hud, skip
    random_hud(g, rng)
    skip(g, bot, int(rng.integers(0, 901)))


def _gunner_bot(rng):
    from games.gunner.bots import Gunner
    return Gunner(rng)


# --- arcade games (controller-native) ---------------------------------------------

def _arcade(module: str, cls: str, bot: str, title: str, controls: str, skip: int = 600,
            warp: Callable | None = None) -> Entry:
    def make(seed, look):
        import importlib
        return getattr(importlib.import_module(module), cls)(seed=seed, look=look)

    def make_bot(rng):
        import importlib
        return getattr(importlib.import_module(module), bot)(rng)

    def warmup(g, b, rng):
        from games.arcade import random_hud
        random_hud(g, rng)
        if warp is not None:
            warp(g, rng)
            return
        for _ in range(int(rng.integers(0, skip + 1))):
            if g.done:
                return
            g.step(b.act(g), render=False)

    name = module.rsplit(".", 1)[-1]
    return Entry(name, title, controls, make, ("classic", "random"), _same, make_bot,
                 lambda b, g: b.act(g), lambda g: _numbers(g.theme), _set_number, warmup)


def _cavern_warp(g, rng) -> None:
    """Start somewhere along the cave (a pure function of x) and fly 0-60 frames,
    rather than flying there: 600 frames of warm-up made it 11 clips/s."""
    from games.cavern import CavernBot
    g.x = float(rng.integers(20, 6000))
    g.tick = int(rng.integers(0, 10_000))
    g._respawn()
    g.vx = float(rng.uniform(0, 1.2))
    bot = CavernBot(rng)
    for _ in range(int(rng.integers(0, 61))):
        if g.done:
            return
        g.step(bot.act(g), render=False)


def _crossing_warp(g, rng) -> None:
    """Start on a random safe lane at a random moment, rather than playing there
    (its look-ahead bot is too slow to skip hundreds of frames per clip)."""
    from games.crossing import SAFE
    lane = int(rng.integers(0, 300))
    while g.lane(lane)[0] != SAFE:
        lane += 1
    g.tick = int(rng.integers(0, 10_000))
    g.row = g.best = lane
    g.base = max(0, lane - 3)
    g.col = int(rng.integers(0, 12))
    g.fx = float(g.col * 8)
    while g.blocked(g.col, lane):
        g.col = (g.col + 1) % 12
        g.fx = float(g.col * 8)
    g.safe_spot = (g.col, lane)
    g.tally = max(g.tally, 0)
    g._frame = None


def _dino_make(seed, look):
    from games.dino.game import DinoGame
    return DinoGame(seed=seed)


def _dino_to_game(k: int) -> int:
    d, a, _ = C.parts(k)
    return 2 if d == C.DOWN else 1 if (a or d == C.UP) else 0


def _dino_params(g) -> dict[str, float]:
    return {f.name: getattr(g.config, f.name) for f in dataclasses.fields(g.config)
            if isinstance(getattr(g.config, f.name), (int, float))
            and not isinstance(getattr(g.config, f.name), bool)}


def _dino_set(g, name, value) -> None:
    old = getattr(g.config, name)
    g.config = dataclasses.replace(g.config, **{name: type(old)(value)})
    g.reset()


GAMES: dict[str, Entry] = {
    "explore": Entry(
        "explore", "Explorer", "d-pad walks; find gold and diamonds",
        _explore_make, ("classic", "random"), C.to_explore, _explore_bot,
        lambda b, g: C.from_explore(b.act(g)), _explore_params, _explore_set, _explore_warmup),
    "gunner": Entry(
        "gunner", "Run-and-gun", "left/right run, up or A jump, B shoot",
        _gunner_make, ("classic", "random", "jungle", "styles"), C.to_gunner, _gunner_bot,
        lambda b, g: C.from_gunner(b.act(g)), _gunner_params, _gunner_set, _gunner_warmup),
    "skyraid": _arcade("games.skyraid", "SkyRaid", "SkyBot", "Sky Raid",
                       "d-pad flies, B fires, A fires a spread"),
    "glide": _arcade("games.glide", "Glide", "GlideBot", "Glide",
                     "A or up flaps, down dives"),
    "crossing": _arcade("games.crossing", "Crossing", "CrossingBot", "Crossing",
                        "d-pad hops; dodge traffic, ride logs", warp=_crossing_warp),
    "ascent": _arcade("games.ascent", "Ascent", "AscentBot", "Ascent",
                      "left/right run, A or up jumps; climb"),
    "cavern": _arcade("games.cavern", "Cavern", "CavernBot", "Cavern",
                      "left/right turn, A or up thrusts, B fires", warp=_cavern_warp),
    "dungeon": _arcade("games.dungeon", "Dungeon", "DungeonBot", "Dungeon",
                       "d-pad walks, B shoots, A holds your facing"),
    "dino": Entry(
        "dino", "Dino (black and white)", "A or up jumps, down ducks",
        _dino_make, ("classic",), _dino_to_game, None, None, _dino_params, _dino_set,
        lambda g, b, rng: None, in_mix=False, colour=False),
}

MIX = tuple(name for name, e in GAMES.items() if e.in_mix)
