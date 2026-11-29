"""The explorer's themes: every map its own look, terrain mix and pace, the same rules.

`explore_theme(seed)` draws, with games/theme.py's kit:

- **a tile for each kind of ground** -- liquid (blocks you), shore, floor, floor
  with flowers, and two obstacles (blocking blobs: trees, crystals, boulders, ...) --
  in contrasting colours, so what blocks you looks like it does;
- **the minimap's colours**: each kind's main colour, the fog, and the marker for you;
- **the explorer** (recoloured, with a hat or not) and **the two treasures**, in
  colours clear of the ground, which the minimap and the tally use too;
- **the terrain mix and pace**: how much water, beach, forest, rock and flowers, how
  big the features are, how much treasure, and walking speed (1, 2 or 4 px a frame).

One map in ten is `classic_theme()`, the hand-made look the game started with.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from games import theme as K
from games.explore import tiles
from games.palette import TRANSPARENT, Color


@dataclass
class ExploreTheme:
    name: str
    atlas: np.ndarray  # (6, 8, 8): a tile per games.explore.Ground
    map_color: np.ndarray  # (6,) uint8: the minimap's colour per Ground
    loot: dict[int, np.ndarray]  # Loot -> 8 x 8 sprite
    loot_color: np.ndarray  # (3,) uint8: per Loot (NONE unused)
    explorer: dict[str, np.ndarray]  # facing -> 8 x 8
    fog: int
    marker: int
    params: dict[str, float] = field(default_factory=dict)  # ExploreConfig overrides


def _recolour(spr: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    out = spr.copy()
    for a, b in mapping.items():
        out[spr == a] = b
    return out


def _main(t: np.ndarray) -> int:
    return int(np.bincount(t[t < 16].ravel(), minlength=16).argmax())


def _blob(rng: np.random.Generator, a: int, b: int, ground: np.ndarray, density: float,
          trunk: int | None) -> np.ndarray:
    """An obstacle seen from above, drawn over a floor tile: a mirrored blob."""
    half = rng.random((8, 4)) < density
    half[2:6, 1:] = True
    shape = np.concatenate([half, half[:, ::-1]], axis=1)
    shape[0, :] &= rng.random(8) < 0.5
    shape[7, :] &= rng.random(8) < 0.5
    spr = np.where(shape, a, TRANSPARENT).astype(np.uint8)
    spr[(rng.random((8, 8)) < 0.12) & shape] = b
    spr = K.outline(spr, Color.INK) if rng.random() < 0.6 else spr
    if trunk is not None:
        spr[6:8, 3:5] = trunk
    out = ground.copy()
    out[spr != TRANSPARENT] = spr[spr != TRANSPARENT]
    return out


def _shade(rng: np.random.Generator, c: int, avoid: list[int], lo: float, hi: float) -> int:
    """A shade near `c` for texture detail that isn't one of `avoid`; else `c` itself."""
    for _ in range(20):
        d = K.near(rng, c, lo, hi)
        if d not in avoid:
            return d
    return c


def explore_theme(seed: int) -> ExploreTheme:
    rng = np.random.default_rng([seed, 11])
    if rng.random() < 0.15:
        return classic_theme()
    r = K.roles(rng)
    # The floor and the shore: calm, so the map reads at a glance.
    floor = K.calm(rng, r["floor"], r["floor2"])
    in_floor = sorted(set(floor.ravel().tolist()))  # everything else stands clear of these
    shore_c = K.pick(rng, in_floor, 50, among=[5, 6, 12])
    shore = K.calm(rng, shore_c, _shade(rng, shore_c, in_floor, 20, 70))
    # Lava only where the place has it (its own liquid), never at random.
    liquid_c = K.pick(rng, in_floor + [shore_c], 70, among=[r["liquid"], 2, 3])
    liquid = K.liquid(rng, liquid_c, _shade(rng, liquid_c, in_floor + [shore_c], 20, 100))
    flower_c = K.pick(rng, in_floor, 70, among=[13, 14, 15, 4])
    flowers = floor.copy()
    for _ in range(int(rng.integers(1, 3))):
        y, x = (int(v) for v in rng.integers(2, 6, 2))
        flowers[y, x] = flower_c
        flowers[y - 1, x] = flowers[y + 1, x] = flowers[y, x - 1] = flowers[y, x + 1] = flower_c
        flowers[y, x] = K.pick(rng, [flower_c], 60, among=[14, 15, 13])
    obstacle_c = K.pick(rng, in_floor + [liquid_c, shore_c], 60,
                        among=[r["obstacle"], 9, 8, 11, 12, 10])
    tree = _blob(rng, obstacle_c, _shade(rng, obstacle_c, in_floor, 20, 60), floor, 0.8,
                 r["ground2"] if rng.random() < 0.5 else None)
    rock_c = K.pick(rng, in_floor + [obstacle_c, liquid_c], 60,
                    among=[r["obstacle2"], 11, 12, 10, 6])
    rock = _blob(rng, rock_c, _shade(rng, rock_c, in_floor, 20, 60), floor, 0.6, None)
    atlas = np.stack([liquid, shore, floor, flowers, tree, rock]).astype(np.uint8)
    # The minimap shows each kind in the colour chosen for it, all clear of the floor.
    map_color = np.array([liquid_c, shore_c, _main(floor), _main(floor), obstacle_c, rock_c],
                         np.uint8)

    ground_colours = sorted(set(map_color.tolist()))
    gold_c = K.pick(rng, ground_colours, 80, among=[14, 13, 15])
    gem_c = K.pick(rng, ground_colours + [gold_c], 80, among=[4, 3, 15, 13])
    gold = _recolour(tiles.GOLD, {Color.YELLOW: gold_c, Color.WHITE: K.pick(rng, [gold_c], 60),
                                  Color.SAND_DARK: K.near(rng, gold_c, 20, 100)})
    gem = _recolour(tiles.DIAMOND, {Color.WATER: gem_c, Color.FOAM: K.near(rng, gem_c, 20, 100),
                                    Color.WHITE: K.pick(rng, [gem_c], 60)})
    shown = ground_colours + [gold_c, gem_c]  # the fog must never look explored
    fog = K.pick(rng, shown, 60, avoid=shown,
                 among=[Color.INK, Color.NAVY, Color.DEEP, Color.TRUNK, Color.ROCK, Color.WHITE])
    marker = K.pick(rng, ground_colours + [fog], 90, among=[15, 14, 13, 0])

    hero = K.pick(rng, ground_colours, 80, among=K.HEROES)
    explorer = {f: _recolour(s, {Color.RED: hero, Color.TRUNK: r["hero2"], Color.SAND: r["skin"],
                                 Color.NAVY: K.pick(rng, [hero], 60, among=[1, 2, 0, 10, 3])})
                for f, s in tiles.EXPLORER.items()}

    water = float(rng.uniform(0.15, 0.38))
    params = {
        "step_frames": int(rng.choice([2, 4, 4, 8])),  # 4, 2 or 1 px a frame
        "elevation_scale": float(rng.uniform(8, 22)), "forest_scale": float(rng.uniform(5, 14)),
        "water": water, "sand": water + float(rng.uniform(0.02, 0.09)),
        "forest": float(rng.uniform(0.5, 0.72)), "rock_chance": float(rng.uniform(0.005, 0.06)),
        "flower_chance": float(rng.uniform(0.0, 0.1)),
        "gold_chance": float(rng.uniform(0.01, 0.04)),
        "diamond_chance": float(rng.uniform(0.001, 0.006)),
    }
    return ExploreTheme(f"map {seed} ({r['style']})", atlas, map_color, {1: gold, 2: gem},
                        np.array([fog, gold_c, gem_c], np.uint8), explorer, fog, marker, params)


def classic_theme() -> ExploreTheme:
    """The explorer's first look: grass, beaches, blue water, green forest."""
    from games.explore.game import ATLAS, LOOT_COLOR, MAP_COLOR

    return ExploreTheme("classic", ATLAS, MAP_COLOR, {1: tiles.GOLD, 2: tiles.DIAMOND},
                        LOOT_COLOR, dict(tiles.EXPLORER), int(Color.INK), int(Color.WHITE), {})
