"""The run-and-gun's themes: every world its own look and physics, the same rules.

`gunner_theme(seed)` draws a world from games/theme.py's kit:

- **1-4 zone looks** (the level alternates between them in zones of 48 columns): a
  sky (one colour or two bands, stars, a sun or moon), 1-3 parallax layers of a
  skyline style at 1/4, 1/2 or 3/4 speed, ground and ledge textures, decorations,
  pits of liquid, void or spikes, and how hilly, pitted, ledged and guarded it is.
- **A cast:** the hero (a little person, its build and hat varying), enemies
  (people or mirrored creatures), bunkers, shots, blasts, the lives icon and which
  corner the HUD is in.
- **Physics:** gravity and jump height (always clearing two tiles and every pit),
  shot speed and cooldown, how often bunkers fire, how fast their shots fly.

One world in ten is `classic_theme()`: the hand-made jungle, desert, snow and
fortress, as the game first looked. Everything is fixed by the seed.

`style_theme(seed)` keeps the game and changes only how it is drawn: one art style
for the whole level (no zones, so no transitions), a cast drawn in it, and the
jungle's physics and level mix -- the same mechanics and the same kind of level in
every world, so what differs is only what the first frame shows. One in ten is the
jungle itself. `style_theme(seed, held_out=True)` draws only from two art directions
no training run sees (games/theme.py HELDOUT_STYLES, "styles-heldout"): a test of
whether a model learned the game or the looks it was trained on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from games import theme as K
from games.gunner import sprites as S
from games.palette import TRANSPARENT, Color

LEVEL_KEYS = ("hills", "pit_chance", "ledge_chance", "soldier_chance", "turret_chance",
              "decor_chance")


@dataclass
class Look:
    """How one zone of a world looks, and its mix of hazards."""

    name: str
    sky: int
    sky2: int  # colour of the sky below `split`
    split: int  # row where the lower band starts (64: none)
    stars: int  # star colour, or -1
    sun: tuple[int, int, int, int] | None  # (colour, x, y, radius), fixed on screen
    layers: list[tuple[str, int, float, int, int, int]]  # (style, colour, speed, base, amp, salt)
    top: np.ndarray
    body: np.ndarray
    ledge: np.ndarray  # 4 x 8
    decor: list[np.ndarray]
    pit: np.ndarray  # 2 x 8, the surface of what's in a pit
    pit_fill: int
    params: dict[str, float]


@dataclass
class Cast:
    hero: dict[str, np.ndarray]  # facing right: stand, run0, run1, jump
    enemy: list[np.ndarray]  # facing left, two strides
    bunker: dict[str, np.ndarray]  # barrel left: whole, hit, rubble
    shot: np.ndarray  # 1 x 3
    enemy_shot: np.ndarray  # 2 x 2
    blast: list[np.ndarray]  # 8 x 8, big then small
    life: np.ndarray  # 3 x 4
    lives_right: bool  # lives top right (and the kill tally top left)
    tally: int  # colour of the kill tally


@dataclass
class GunnerTheme:
    name: str
    looks: list[Look]
    cast: Cast
    physics: dict[str, float] = field(default_factory=dict)
    colours: dict[str, int] = field(default_factory=dict)  # the cast's: hero, enemy, shot, ...

    def table(self) -> dict[str, np.ndarray]:
        """Each look's hazard mix, as arrays indexed by look (for games.gunner.level)."""
        return {k: np.array([look.params[k] for look in self.looks]) for k in LEVEL_KEYS}


def _recolour(spr: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    out = spr.copy()
    for a, b in mapping.items():
        out[spr == a] = b
    return out


def _look(rng: np.random.Generator, seed: int, index: int,
          cast: dict[str, int] | None, style: str | None = None) -> tuple[Look, dict]:
    r = K.roles(rng, cast, style=style)
    stars, sun = K.sky_and_sun(rng, r)
    split = 64 if r["sky2"] == r["sky"] else int(rng.integers(30, 46))
    n = int(rng.integers(1, 3))  # one or two far layers: depth without clutter
    colours = [r["far"], r["mid"]]
    layers = []
    for i in range(n):
        style = r["skylines"][int(rng.integers(len(r["skylines"])))]
        speed = (0.25, 0.5)[i] if n == 2 else 0.5
        base = int(rng.integers(10, 24)) - 5 * i  # back layers taller, never past mid-sky
        amp = int(rng.integers(4, 14)) - 2 * i
        layers.append((style, colours[i], speed, max(base, 4), max(amp, 3), 100 * index + 10 * i))
    layers.sort(key=lambda layer: layer[2])  # back to front
    top, body = K.ground_tiles(rng, r)
    ledge = K.calm(rng, r["ground2"], r["ground"])[:4].copy()
    ledge[0] = r["lip"]
    ledge[3] = TRANSPARENT
    ledge[3, [1, 6]] = r["ground2"]
    kinds = [r["props"][int(i)] for i in rng.choice(len(r["props"]),
                                                     size=min(2, len(r["props"])), replace=False)]
    decor = [K.prop(rng, k, r["obstacle"], r["obstacle2"], r["ground2"]) for k in kinds]
    # Pits hold the place's liquid (water, or lava in a volcano), or are a dark drop,
    # or spikes.
    pit_kind = int(rng.choice(3, p=[0.6, 0.25, 0.15]))
    if pit_kind == 0:
        pit = np.full((2, 8), r["liquid"], np.uint8)
        pit[0, (np.arange(8) + int(rng.integers(8))) % 4 == 0] = r["liquid2"]
        fill = r["liquid"]
    elif pit_kind == 1:
        pit = np.full((2, 8), int(Color.INK), np.uint8)
        pit[0, ::3] = r["ground2"]
        fill = int(Color.INK)
    else:
        pit = np.full((2, 8), TRANSPARENT, np.uint8)
        pit[0, ::2] = r["hazard"]
        pit[1, :] = r["hazard"]
        fill = r["hazard2"]
    params = {
        "hills": int(rng.integers(1, 4)), "pit_chance": float(rng.uniform(0.04, 0.2)),
        "ledge_chance": float(rng.uniform(0.05, 0.35)),
        "soldier_chance": float(rng.uniform(0.03, 0.1)),
        "turret_chance": float(rng.uniform(0.02, 0.1)),
        "decor_chance": float(rng.uniform(0.08, 0.4)),
    }
    return Look(f"look{index}", r["sky"], r["sky2"], split, stars, sun, layers, top, body, ledge,
                decor, pit, fill, params), r


def gunner_theme(seed: int) -> GunnerTheme:
    """The world for `seed`: one in ten the classic look, otherwise drawn fresh."""
    rng = np.random.default_rng([seed, 7])
    if rng.random() < 0.1:
        return classic_theme()
    return _drawn(rng, seed, int(rng.integers(1, 5)))


def style_theme(seed: int, held_out: bool = False) -> GunnerTheme:
    """The jungle's game in an art style drawn from `seed`; see the module docstring.
    `held_out`: in one of the art directions no training run sees (K.HELDOUT_STYLES)."""
    rng = np.random.default_rng([seed, 11])
    jungle = classic_theme(only=("jungle",))
    style = None
    if held_out:
        style = sorted(K.HELDOUT_STYLES)[int(rng.integers(len(K.HELDOUT_STYLES)))]
    elif rng.random() < 0.1:
        return jungle
    t = _drawn(rng, seed, 1, style)
    t.looks[0].params = dict(jungle.looks[0].params)
    return GunnerTheme(f"style {seed}", t.looks, t.cast, {}, t.colours)


def _drawn(rng: np.random.Generator, seed: int, n: int, style: str | None = None) -> GunnerTheme:
    """A world of `n` zone looks, its cast and physics, drawn from `rng` (in one art
    direction if `style` names it)."""
    first, r = _look(rng, seed, 0, None, style)  # the cast's colours come from the first zone ...
    cast_colours = {k: r[k] for k in K.CAST_ROLES}
    looks = [first] + [_look(rng, seed, i, cast_colours, style)[0] for i in range(1, n)]  # ... and
    # every other zone's backdrop is chosen to stand clear of them
    hero = K.humanoid(rng, r["hero"], r["hero2"], r["skin"], r["shot"],
                      outline_color=r["outline"] if rng.random() < 0.5 else None)
    if rng.random() < 0.5:  # soldiers, or a hand-drawn walker (slime, robot, beetle)
        e = K.humanoid(rng, r["enemy"], r["enemy2"], r["skin"], r["enemy2"])
        enemy = [np.ascontiguousarray(e["run0"][:, ::-1]), np.ascontiguousarray(e["run1"][:, ::-1])]
    else:
        from games import pixelart

        enemy = pixelart.make("walker", rng, r["enemy"], r["enemy2"], outline=None)
    bunker = K.bunker(rng, K.pick(rng, [r["ground"], r["sky"]], 60, among=[11, 12, 10, 1, 2, 0]),
                      r["hazard"], r["pickup"])
    shot_shape = ["yyW", "yWy", "WWW", "yyy"][int(rng.integers(4))]
    shot = np.array([[r["shot"] if ch == "y" else r["ui"] for ch in shot_shape]], np.uint8)
    es = r["enemy_shot"]
    enemy_shot = [np.array([[es, es], [es, es]], np.uint8),
                  np.array([[es, r["ui"]], [r["ui"], es]], np.uint8),
                  np.array([[TRANSPARENT, es], [es, TRANSPARENT]], np.uint8)][int(rng.integers(3))]
    blast = [_recolour(b, {Color.YELLOW: r["shot"], Color.WHITE: r["ui"], Color.RED: r["hazard"]})
             for b in S.BLAST]
    life = K.icon(K.ICONS[int(rng.integers(len(K.ICONS)))], r["ui"], r["ui2"])
    cast = Cast(hero, enemy, bunker, shot, enemy_shot, blast, life,
                lives_right=bool(rng.random() < 0.3), tally=r["pickup"])
    g = float(rng.uniform(0.25, 0.45))
    peak = float(rng.uniform(19, 26))  # always over a two-tile wall
    physics = {
        "gravity": g, "jump_speed": float(np.sqrt(2 * g * peak)),
        "bullet_speed": int(rng.integers(3, 6)), "shot_cooldown": int(rng.integers(4, 9)),
        "turret_period": int(rng.integers(36, 61)),
        "enemy_bullet_speed": int(rng.integers(1, 4)),
    }
    return GunnerTheme(f"world {seed}", list(looks), cast, physics, cast_colours)


_CLASSIC_SKYLINE = {"hills": "hills", "dunes": "dunes", "peaks": "peaks", "walls": "battlements"}


def classic_theme(only: tuple[str, ...] | None = None) -> GunnerTheme:
    """The game's first look: hand-made jungle, desert, snow and fortress -- or `only`
    some of them (("jungle",): one biome everywhere)."""
    from games.gunner.game import CLASSIC_BIOMES

    looks = []
    for i, b in enumerate(b for b in CLASSIC_BIOMES if only is None or b.name in only):
        layers = [(_CLASSIC_SKYLINE[b.ridge], b.far, 0.5, 10, 14, 0)]
        params = {k: getattr(b, k) for k in LEVEL_KEYS}
        looks.append(Look(b.name, b.sky, b.sky, 64, Color.WHITE if b.stars else -1, None,
                          layers, b.top, b.body, b.ledge, [b.decor], b.pit, b.pit_fill, params))
        del i
    cast = Cast({"stand": S.PLAYER_STAND, "jump": S.PLAYER_JUMP, "run0": S.PLAYER_RUN[0],
                 "run1": S.PLAYER_RUN[1]}, list(S.SOLDIER_RUN),
                {"whole": S.TURRET, "hit": S.TURRET_HIT, "rubble": S.RUBBLE},
                S.BULLET, S.ENEMY_BULLET, list(S.BLAST), S.LIFE, False, int(Color.YELLOW))
    return GunnerTheme("classic" if only is None else "+".join(only), looks, cast, {})
