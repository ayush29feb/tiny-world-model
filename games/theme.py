"""Parametric art direction: a look for a game world, drawn from a seed.

Every colour game draws with the same 16 palette indices (games/palette.py), and a
model sees indices, not RGB -- so variety has to come from which colour plays which
part, and from shapes and textures. This kit makes those choices from an
`np.random.Generator`, so a world's look is fixed by its seed and new seeds give new
worlds with the same rules underneath:

- `roles`: a colour for each part (sky, ground, hero, enemy, hazard, ...), with
  contrast rules so what you must see stands out from what is behind it.
- `tile`: an 8 x 8 texture in one of a dozen pattern families.
- `skyline`: the outline of a far layer -- hills, peaks, dunes, city blocks, forest,
  spires, waves -- as heights per column, a pure function of the column.
- `humanoid`, `creature`, `bunker`, `prop`, `icon`: little sprites, mirrored and
  outlined like hand-made pixel art, in the roles' colours.

Pure numpy. Sprites use games.palette's TRANSPARENT for holes.
"""

from __future__ import annotations

import numpy as np

from games.palette import PALETTE, TRANSPARENT, Color

_RGB = PALETTE.astype(float)
_LUMA = _RGB @ np.array([0.299, 0.587, 0.114])
_DIST = np.sqrt(((_RGB[:, None] - _RGB[None]) ** 2).sum(-1))

ALL = list(range(16))


def distinct(a: int, b: int, by: float = 90.0) -> bool:
    """Two palette colours far enough apart to tell an object from what's behind it."""
    return bool(_DIST[a, b] >= by)


def pick(rng: np.random.Generator, away_from: list[int] = (), by: float = 90.0,
         among: list[int] = ALL, avoid: list[int] = ()) -> int:
    """A colour at least `by` from every colour in `away_from`, never one in `avoid`."""
    options = [c for c in among if c not in avoid and all(distinct(c, o, by) for o in away_from)]
    if options:
        return int(options[int(rng.integers(len(options)))])
    # Nothing clears the bar: relax rather than fail, to the option that stands
    # furthest from everything it should, and never one of those colours itself.
    pool = [c for c in among if c not in avoid and c not in away_from] or \
        [c for c in ALL if c not in avoid and c not in away_from] or list(among)
    return int(max(pool, key=lambda c: min([_DIST[c, o] for o in away_from] or [0])))


# Each colour's natural shades: what its detail, edge or shadow can be. Any colour at
# the right distance gave red specks on brown rock and red edges on grey blocks.
SHADES = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2], 4: [12, 15, 3], 5: [6, 14, 12], 6: [5, 10],
          7: [8], 8: [7, 9], 9: [8], 10: [0, 6], 11: [12], 12: [11, 15], 13: [10],
          14: [5, 6], 15: [12, 4]}


def near(rng: np.random.Generator, c: int, lo: float = 25.0, hi: float = 110.0) -> int:
    """A shade of `c` for detail: one of its natural shades (SHADES) between `lo` and
    `hi` away, else its closest natural shade if that is within 110, else any colour
    in the band."""
    options = [o for o in SHADES[c] if lo <= _DIST[c, o] <= hi]
    if options:
        return int(options[int(rng.integers(len(options)))])
    closest = min(SHADES[c], key=lambda o: _DIST[c, o])
    if _DIST[c, closest] <= 110:
        return int(closest)
    options = [o for o in ALL if lo <= _DIST[c, o] <= hi]
    return int(options[int(rng.integers(len(options)))]) if options else c


CAST_ROLES = ("hero", "hero2", "skin", "enemy", "enemy2", "shot", "enemy_shot", "ui", "ui2")

# Art directions: coherent places, so a world reads at a glance. Each lists the
# colours that make sense for each part (sky, far layers, earth and its surface, the
# floor seen from above, liquid, obstacles, hazards); a world picks within them.
# Fully random colours gave red skies, white ground and green water -- legible to no
# one. Palette indices: 0 ink, 1 navy, 2 deep, 3 water, 4 foam, 5 sand, 6 sand dark,
# 7 grass, 8 grass dark, 9 forest, 10 trunk, 11 rock, 12 rock light, 13 red,
# 14 yellow, 15 white.
STYLES = {
    "meadow": dict(sky=[3, 4], sky2=[4], far=[12, 4, 8], mid=[8, 9], ground=[10, 6],
                   ground2=[6, 10], lip=[7], floor=[7], floor2=[8], liquid=[2, 3], liquid2=[4],
                   obstacle=[9, 8], obstacle2=[11, 10], hazard=[13], hazard2=[14],
                   skylines=("hills", "forest"), dark=False, sun=0.5),
    "forest": dict(sky=[4, 3], sky2=[4], far=[8, 12], mid=[9], ground=[10], ground2=[6],
                   lip=[8, 7], floor=[8, 7], floor2=[9, 7], liquid=[2], liquid2=[3],
                   obstacle=[9], obstacle2=[10, 11], hazard=[13], hazard2=[14],
                   skylines=("forest", "hills"), dark=False, sun=0.2),
    "desert": dict(sky=[3, 4], sky2=[4], far=[6, 12], mid=[6, 10], ground=[6],
                   ground2=[10, 5], lip=[5], floor=[5], floor2=[6], liquid=[3, 2], liquid2=[4],
                   obstacle=[8, 9], obstacle2=[11, 10], hazard=[13], hazard2=[14],
                   skylines=("dunes", "mesas"), dark=False, sun=0.8),
    "beach": dict(sky=[3, 4], sky2=[4], far=[2, 3], mid=[7, 8], ground=[5, 6], ground2=[6, 5],
                  lip=[5, 7], floor=[5], floor2=[6], liquid=[3, 2], liquid2=[4],
                  obstacle=[7, 8], obstacle2=[11], hazard=[13], hazard2=[14],
                  skylines=("waves", "hills"), dark=False, sun=0.7),
    "snow": dict(sky=[4, 3, 1], sky2=[4], far=[12, 15], mid=[11, 12], ground=[11],
                 ground2=[12], lip=[15], floor=[15, 12], floor2=[12, 4], liquid=[3, 2],
                 liquid2=[4], obstacle=[9, 8], obstacle2=[11], hazard=[13], hazard2=[14],
                 skylines=("peaks", "hills"), dark=False, sun=0.3),
    "dusk": dict(sky=[1, 2], sky2=[13, 6], far=[2, 1], mid=[0, 9], ground=[10], ground2=[6],
                 lip=[8, 9], floor=[8], floor2=[9], liquid=[2], liquid2=[3], obstacle=[9],
                 obstacle2=[11], hazard=[13], hazard2=[14],
                 skylines=("hills", "forest", "city"), dark=True, sun=0.6),
    "night": dict(sky=[0, 1], sky2=[1, 0], far=[1, 2], mid=[0, 2], ground=[11, 10],
                  ground2=[12, 6], lip=[8, 7, 12], floor=[8, 9], floor2=[9, 7], liquid=[2],
                  liquid2=[3], obstacle=[9], obstacle2=[12], hazard=[13], hazard2=[14],
                  skylines=("city", "hills", "peaks", "battlements"), dark=True, sun=0.4),
    "cave": dict(sky=[0], sky2=[0, 10], far=[10, 1], mid=[11, 10], ground=[11], ground2=[12],
                 lip=[12, 6], floor=[11, 10], floor2=[12, 0], liquid=[2, 13], liquid2=[3, 14],
                 obstacle=[12, 10], obstacle2=[6], hazard=[13], hazard2=[14],
                 skylines=("spires", "battlements"), dark=True, sun=0.0),
    "volcano": dict(sky=[0, 10], sky2=[13, 10], far=[10, 0], mid=[0], ground=[10, 0],
                    ground2=[11], lip=[11, 6], floor=[10, 11], floor2=[0, 6], liquid=[13],
                    liquid2=[14], obstacle=[0, 11], obstacle2=[12], hazard=[13], hazard2=[14],
                    skylines=("peaks", "spires"), dark=True, sun=0.0),
}
# How often each comes up: daytime places most, since they read most easily.
STYLE_WEIGHTS = {"meadow": 3.0, "forest": 2.0, "desert": 2.0, "beach": 2.0, "snow": 2.0,
                 "dusk": 1.0, "night": 1.5, "cave": 1.0, "volcano": 0.7}
# Decorations that belong in each place (games/theme.py `prop` kinds).
PROPS_FOR = {"meadow": ("tree", "bush", "flower"), "forest": ("tree", "bush", "mushroom"),
             "desert": ("stalk", "rock"), "beach": ("tree", "rock", "bush"),
             "snow": ("tree", "rock", "crystal"), "dusk": ("tree", "bush", "post"),
             "night": ("tree", "post", "rock"), "cave": ("crystal", "mushroom", "rock"),
             "volcano": ("rock", "crystal", "stalk")}
# Held out: art directions no training run draws from (roles() picks only from STYLES
# unless asked for one by name), for testing whether a model learned a game's structure
# or the look of the worlds it was trained on. A grey-green marsh under an overcast sky,
# and a stone city by day.
HELDOUT_STYLES = {
    "marsh": dict(sky=[12, 4], sky2=[12], far=[9, 8], mid=[8, 9], ground=[8, 10],
                  ground2=[9, 10], lip=[7, 8], floor=[8], floor2=[9], liquid=[2], liquid2=[3],
                  obstacle=[10, 9], obstacle2=[11], hazard=[13], hazard2=[14],
                  skylines=("forest", "spires"), dark=False, sun=0.1),
    "city": dict(sky=[4], sky2=[4, 12], far=[12, 11], mid=[11, 1], ground=[11],
                 ground2=[12, 0], lip=[12], floor=[11], floor2=[12], liquid=[2], liquid2=[3],
                 obstacle=[1, 11], obstacle2=[12], hazard=[13], hazard2=[14],
                 skylines=("city", "battlements"), dark=False, sun=0.5),
}
STYLE_WEIGHTS.update({"marsh": 1.0, "city": 1.0})  # used only when asked for by name
PROPS_FOR.update({"marsh": ("mushroom", "post", "bush"), "city": ("post", "rock", "crystal")})
ALL_STYLES = {**STYLES, **HELDOUT_STYLES}

HEROES = [13, 14, 15, 4, 3, 5, 7, 12]  # bright, readable character colours
ENEMIES = [13, 10, 8, 2, 11, 0, 9, 1, 6, 14]
SHOTS = [14, 15, 13, 4]


def _choose(rng: np.random.Generator, options: list[int]) -> int:
    return int(options[int(rng.integers(len(options)))])


def roles(rng: np.random.Generator, cast: dict[str, int] | None = None,
          style: str | None = None) -> dict:
    """A colour for every part of a scene, from one art direction (STYLES): sky,
    far layers, earth and its surface (`ground`, `ground2`, `lip`), the floor seen from
    above (`floor`, `floor2`), `liquid`, `obstacle`s, `hazard`s -- then characters,
    shots and HUD in bright colours that stand out from all of it.

    `cast`: colours already given to the characters (another zone of the same world).
    They are kept, and the scene is drawn from a direction whose backdrop stands clear
    of them. Also returns the direction's name, its skyline styles, and whether it's
    dark (stars) and how likely a sun or moon is.
    """
    keep_clear = [cast[k] for k in ("hero", "enemy", "shot", "enemy_shot")] if cast else []
    names = list(STYLES) if style is None else [style]
    weights = np.array([STYLE_WEIGHTS[n] for n in names])
    for _ in range(80):
        name = names[int(rng.choice(len(names), p=weights / weights.sum()))]
        st = ALL_STYLES[name]
        r: dict = {k: _choose(rng, st[k]) for k in (
            "sky", "sky2", "far", "mid", "ground", "ground2", "lip", "floor", "floor2", "liquid",
            "liquid2", "obstacle", "obstacle2", "hazard", "hazard2")}
        if rng.random() < 0.5:
            r["sky2"] = r["sky"]
        backdrop = [r[k] for k in ("sky", "sky2", "far", "mid", "floor", "lip")]
        if all(distinct(c, o, 60) for c in keep_clear for o in backdrop):
            break
    # Detail is a shade of its base, never a contrast: specks of a far colour made
    # floors noisy (bright dots on a dark cave floor).
    for base, detail in (("floor", "floor2"), ("ground", "ground2"), ("liquid", "liquid2")):
        if not 15 < _DIST[r[base], r[detail]] <= 110:
            r[detail] = near(rng, r[base], 20, 100)
    r["ground3"] = r["ground2"]
    r["style"], r["skylines"], r["props"] = name, st["skylines"], PROPS_FOR[name]
    r["dark"], r["sun_chance"] = st["dark"], st["sun"]
    scene = [r[k] for k in ("sky", "sky2", "far", "mid", "ground", "lip", "floor", "liquid")]
    if cast:
        r.update({k: cast[k] for k in CAST_ROLES})
    else:
        r["hero"] = pick(rng, scene, 90, among=HEROES)
        r["hero2"] = pick(rng, [r["hero"], r["sky"]], 70, among=HEROES + [1, 10, 2])
        r["skin"] = pick(rng, [r["hero"]], 40, among=[5, 6, 12, 10])
        r["enemy"] = pick(rng, scene + [r["hero"]], 80, among=ENEMIES, avoid=[r["hero2"]])
        r["enemy2"] = pick(rng, [r["enemy"]], 60, among=ENEMIES + [12, 15])
        r["shot"] = pick(rng, scene + [r["enemy"]], 100, among=SHOTS, avoid=[r["enemy"]])
        r["enemy_shot"] = pick(rng, scene + [r["shot"]], 80, among=SHOTS + [12],
                               avoid=[r["shot"]])
        r["ui"] = pick(rng, [r["sky"]], 120, among=[15, 14, 4, 0])
        r["ui2"] = pick(rng, [r["ui"]], 60, among=[13, 14, 2, 0])
    r["pickup"] = pick(rng, scene + [r["hero"], r["enemy"]], 70, among=[14, 4, 15, 13])
    r["star"] = pick(rng, [r["sky"]], 100, among=[15, 4, 14])
    r["outline"] = int(Color.INK) if _LUMA[r["sky"]] > 60 else r["far"]
    return r


def sky_and_sun(rng: np.random.Generator, r: dict) -> tuple[int, tuple | None]:
    """Stars (their colour, or -1) in a dark sky, and a sun or moon (colour, x, y,
    radius) where the art direction has one."""
    stars = r["star"] if r["dark"] and rng.random() < 0.7 else -1
    sun = None
    if rng.random() < r["sun_chance"]:
        colour = (15 if r["dark"] else 14) if _LUMA[r["sky"]] < 150 else 15
        sun = (colour, int(rng.integers(10, 86)), int(rng.integers(6, 18)),
               int(rng.integers(2, 5)))
    return stars, sun


# --- textures ------------------------------------------------------------------

TEXTURES = ("speckle", "dither", "bricks", "stripes", "diagonal", "dots", "waves", "blocks",
            "scales", "grain", "checker", "plain")
# What large areas (floors, earth, water, walls) may use: busy patterns made whole
# screens hard to read -- neighbouring pixels differed 27-38% of the time against
# 11-13% in the hand-made looks.
CALM = ("plain", "speckle", "grain")
STONE = ("bricks", "plain", "speckle")
LIQUID = ("waves", "plain")


def tile(rng: np.random.Generator, kind: str, a: int, b: int, c: int | None = None,
         density: float = 1.0) -> np.ndarray:
    """An 8 x 8 tile of `kind` in base colour `a` with detail `b` (and `c`). `density`
    scales how much detail a speckled or grained tile gets."""
    c = b if c is None else c
    y, x = np.mgrid[0:8, 0:8]
    t = np.full((8, 8), a, np.uint8)
    phase = int(rng.integers(8))
    if kind == "speckle":
        t[rng.random((8, 8)) < 0.12 * density] = b
    elif kind == "plain":
        t[rng.random((8, 8)) < 0.04 * density] = b
    elif kind == "dither":
        t[(x + y) % 2 == 0] = b
        t[(rng.random((8, 8)) < 0.15)] = c
    elif kind == "bricks":
        row = y // 4
        mortar = (y % 4 == 3) | ((x + 4 * (row % 2) + phase) % 8 == 0)
        t[mortar] = b
    elif kind == "stripes":
        t[(y + phase) % 4 < 1] = b
    elif kind == "diagonal":
        t[(x + y + phase) % 4 == 0] = b
    elif kind == "dots":
        t[((x + phase) % 4 == 1) & (y % 4 == 1)] = b
        t[((x + phase) % 4 == 3) & (y % 4 == 3)] = c
    elif kind == "waves":
        crest = (y % 4 == 1) & (((x + phase + 2 * (y // 4)) % 8) < 3)
        t[crest] = b
    elif kind == "blocks":
        t[(x % 4 == 0) | (y % 4 == 0)] = b
        t[(x % 4 == 2) & (y % 4 == 2)] = c
    elif kind == "scales":
        t[((y % 4 == 0) & (x % 4 != 2)) | ((y % 4 == 2) & (x % 4 == 2))] = b
    elif kind == "grain":
        t[(rng.random((8, 8)) < 0.2 * density) & (y % 2 == 0)] = b
    elif kind == "checker":
        t[((x // 2) + (y // 2)) % 2 == 0] = b
    return t


def calm(rng: np.random.Generator, a: int, b: int, stone: bool = False) -> np.ndarray:
    """A tile for a large area: base colour with a little quiet detail."""
    kinds = STONE if stone else CALM
    return tile(rng, kinds[int(rng.integers(len(kinds)))], a, b)


def liquid(rng: np.random.Generator, a: int, b: int) -> np.ndarray:
    return tile(rng, LIQUID[int(rng.integers(len(LIQUID)))], a, b)


def ground_tiles(rng: np.random.Generator, colors: dict) -> tuple[np.ndarray, np.ndarray]:
    """(top, body) tiles for solid ground seen side-on: earth in a calm texture (stone
    in caves and volcanoes), its surface a lip of 1-2 rows (grass, sand, snow, ...)."""
    stone = colors.get("style") in ("cave", "volcano", "night")
    body = calm(rng, colors["ground"], colors["ground2"], stone=stone)
    top = body.copy()
    depth = int(rng.integers(1, 3))
    top[:depth] = colors["lip"]
    if rng.random() < 0.5:  # a ragged edge
        drop = rng.random(8) < 0.35
        top[depth, drop] = colors["lip"]
    return top, body


# --- far layers ----------------------------------------------------------------

SKYLINES = ("hills", "peaks", "dunes", "city", "forest", "spires", "waves", "mesas",
            "battlements")


def _value(seed: int, u: np.ndarray, scale: float, salt: int) -> np.ndarray:
    from games.explore.game import _value_noise

    z = np.zeros_like(u, dtype=np.float64)
    return _value_noise(seed, u.astype(np.float64), z, scale, salt)


def _unit(seed: int, u: np.ndarray, salt: int) -> np.ndarray:
    from games.explore.game import _unit as unit

    return unit(seed, np.asarray(u, np.int64), np.zeros_like(u, dtype=np.int64), salt)


def skyline(style: str, seed: int, u: np.ndarray, base: int, amp: int, salt: int) -> np.ndarray:
    """Heights (pixels up from the bottom) of a far layer at parallax columns `u`."""
    u = np.asarray(u, np.int64)
    if style == "hills":
        h = base + amp * _value(seed, u, 22.0, salt)
    elif style == "peaks":
        h = base + amp * (0.7 * _value(seed, u, 16.0, salt) + 0.5 * _value(seed, u, 4.0, salt + 1))
    elif style == "dunes":
        h = base + 0.6 * amp * _value(seed, u, 34.0, salt)
    elif style == "city":
        block = np.floor_divide(u, 6)
        h = base + amp * _unit(seed, block, salt) * (_unit(seed, block, salt + 1) < 0.85)
    elif style == "forest":
        bump = np.abs(((u % 7) - 3) / 3.0)
        h = base + 0.4 * amp * _value(seed, u, 20.0, salt) + 4 * (1 - bump ** 2)
    elif style == "spires":
        h = base + amp * (_unit(seed, u, salt) < 0.08) * _unit(seed, u, salt + 1) \
            + 0.3 * amp * _value(seed, u, 12.0, salt + 2)
    elif style == "battlements":
        h = base + 6 * (np.floor_divide(u, 5) % 2 == 0) + 10 * (np.floor_divide(u, 40) % 3 == 0)
    elif style == "waves":
        h = base + 3 * np.sin(u / 5.0) + 0.3 * amp * _value(seed, u, 26.0, salt)
    else:  # mesas: flat tops, steep sides
        h = base + amp * np.round(3 * _value(seed, u, 26.0, salt)) / 3
    return np.floor(h).astype(np.int64)


# --- sprites -------------------------------------------------------------------

T = TRANSPARENT


def outline(spr: np.ndarray, color: int) -> np.ndarray:
    """Draw `color` around the opaque pixels, inside the sprite's box."""
    solid = spr != T
    edge = np.zeros_like(solid)
    edge[1:] |= solid[:-1]
    edge[:-1] |= solid[1:]
    edge[:, 1:] |= solid[:, :-1]
    edge[:, :-1] |= solid[:, 1:]
    out = spr.copy()
    out[edge & ~solid] = color
    return out


def humanoid(rng: np.random.Generator, body: int, trim: int, skin: int, gear: int,
             outline_color: int | None = None) -> dict[str, np.ndarray]:
    """A little person 8 wide x 10 tall facing right, holding something to the right:
    'stand', 'run0', 'run1', 'jump'. Head, hat and build vary with `rng`."""
    head = np.full((4, 8), T, np.uint8)
    hat = int(rng.integers(5))  # none, cap, helmet, band, horns
    wide = int(rng.integers(2))
    head[1:4, 2 : 5 + wide] = skin
    head[3, 4 + wide] = Color.INK if rng.random() < 0.7 else trim  # an eye
    if hat == 1:
        head[0, 1:6] = trim
        head[1, 2:5] = trim
    elif hat == 2:
        head[0, 2 : 5 + wide] = trim
        head[1, 1 : 6 + wide] = trim
    elif hat == 3:
        head[0, 2 : 5 + wide] = body
        head[1, 1 : 5 + wide] = trim
    elif hat == 4:
        head[0, 1] = head[0, 5 + wide] = trim
        head[1, 2 : 5 + wide] = trim
    else:
        head[0, 2 : 4 + wide] = trim
    torso = np.full((3, 8), T, np.uint8)
    torso[0, 1:5] = body
    torso[1, 1:5] = body
    torso[2, 2:4] = trim
    reach = int(rng.integers(2, 4))
    torso[0, 5 : 5 + reach] = gear  # what it holds, pointing forward
    legs = {
        "stand": ["_xx_x___", "_x__x___", "kk__kk__"],
        "run0": ["__x_x___", "_x___x__", "k_____k_"],
        "run1": ["__xx____", "__xx____", "__kk____"],
        "jump": ["_xxxx___", "_x__x___", "_k__k___"],
    }
    frames = {}
    for name, rows in legs.items():
        part = np.array([[T if ch == "_" else (trim if ch == "x" else Color.INK) for ch in row]
                         for row in rows], np.uint8)
        spr = np.concatenate([head, torso, part])
        if name == "jump":
            spr = np.concatenate([spr[1:], np.full((1, 8), T, np.uint8)])
        if outline_color is not None:
            spr = outline(spr, outline_color)
        frames[name] = spr
    return frames


def creature(rng: np.random.Generator, w: int, h: int, main: int, second: int,
             eye: int = Color.WHITE, frames: int = 2, density: float = 0.55,
             outline_color: int | None = Color.INK) -> list[np.ndarray]:
    """A mirrored pixel creature, `w` x `h`, in two colours with eyes; `frames`
    animation frames that move its lowest row (feet, tentacles, wings)."""
    half = (w + 1) // 2
    inner = w - 2 if outline_color is not None else w
    ih = h - 2 if outline_color is not None else h
    hh = (inner + 1) // 2
    shape = rng.random((ih, hh)) < density
    shape[ih // 3 : 2 * ih // 3, hh - 1] = True  # a solid middle so it reads as one body
    colour = np.where(rng.random((ih, hh)) < 0.3, second, main).astype(np.uint8)
    out = []
    for f in range(frames):
        s = shape.copy()
        if f % 2 == 1:
            s[-1] = np.roll(s[-1], 1)
        left = np.where(s, colour, T).astype(np.uint8)
        body = np.concatenate([left, left[:, ::-1][:, inner % 2 :]], axis=1)[:, :inner]
        ey = max(1, ih // 3)
        ex = max(0, hh - 2)
        body[ey, ex] = eye
        body[ey, inner - 1 - ex] = eye
        spr = np.full((h, w), T, np.uint8)
        off = 1 if outline_color is not None else 0
        spr[off : off + ih, off : off + inner] = body
        if outline_color is not None:
            spr = outline(spr, outline_color)
        out.append(spr)
    del half
    return out


def bunker(rng: np.random.Generator, main: int, light: int, hit: int) -> dict[str, np.ndarray]:
    """An 8 x 8 emplacement with a barrel on the left: 'whole', 'hit', 'rubble'."""
    shape = int(rng.integers(3))  # dome, box, tower
    s = np.full((8, 8), T, np.uint8)
    if shape == 0:
        s[2:8, 1:7] = main
        s[1, 2:6] = main
        s[0, 3:5] = main
    elif shape == 1:
        s[1:8, 0:8] = main
        s[1, ::2] = T
    else:
        s[0:8, 2:6] = main
        s[5:8, 0:8] = main
    s[7, :] = Color.INK
    s[2:4, 0:3] = Color.INK  # the barrel
    whole = s.copy()
    whole[3, 4] = light
    damaged = s.copy()
    damaged[3, 4] = hit
    rubble = np.full((8, 8), T, np.uint8)
    rubble[5:8] = np.where(rng.random((3, 8)) < 0.6, main, Color.INK)
    rubble[7] = Color.INK
    return {"whole": whole, "hit": damaged, "rubble": rubble}


PROPS = ("tree", "bush", "rock", "crystal", "post", "mushroom", "flower", "stalk")


def prop(rng: np.random.Generator, kind: str, a: int, b: int, c: int) -> np.ndarray:
    """A decoration standing on the ground, 8 wide and up to 12 tall."""
    h = {"tree": 12, "bush": 5, "rock": 5, "crystal": 8, "post": 8, "mushroom": 6,
         "flower": 5, "stalk": 10}[kind]
    s = np.full((h, 8), T, np.uint8)
    if kind == "tree":
        s[6:, 3:5] = c
        canopy = rng.random((7, 4)) < 0.75
        canopy[2:5, 1:] = True
        left = np.where(canopy, a, T)
        left[rng.random((7, 4)) < 0.2] = b
        s[0:7, 0:4] = np.where(left != T, left, s[0:7, 0:4])
        s[0:7, 4:8] = np.where(left[:, ::-1] != T, left[:, ::-1], s[0:7, 4:8])
    elif kind == "bush":
        s[1:, :] = a
        s[0, 2:6] = a
        s[rng.random((h, 8)) < 0.2] = b
        s[0, [0, 1, 6, 7]] = T
    elif kind == "rock":
        s[1:, 1:7] = a
        s[0, 2:5] = a
        s[1:3, 2:4] = b
    elif kind == "crystal":
        for y in range(h):
            half = min(y, h - 1 - y, 3)
            s[y, 3 - half : 5 + half] = a
        s[1:h - 1, 3] = b
    elif kind == "post":
        s[2:, 3:5] = c
        s[0:2, 2:6] = a
        s[0, 3:5] = b
    elif kind == "mushroom":
        s[0:3, 1:7] = a
        s[0, [1, 6]] = T
        s[1, [2, 5]] = b
        s[3:, 3:5] = c
    elif kind == "flower":
        s[2:, 3] = c
        s[0:2, 2:5] = a
        s[0, 3] = b
    else:  # stalk
        s[:, 3] = a
        s[rng.integers(0, h, 3), 2] = b
        s[rng.integers(0, h, 3), 4] = b
    return s


ICONS = ("heart", "medal", "diamond", "pip", "star")


def icon(kind: str, a: int, b: int) -> np.ndarray:
    """A 3 x 4 HUD icon (a life)."""
    art = {"heart": ["x_x", "xxx", "xxx", "_x_"], "medal": ["xxx", "xyx", "xxx", "_x_"],
           "diamond": ["_x_", "xyx", "xxx", "_x_"], "pip": ["xxx", "xxx", "xxx", "___"],
           "star": ["_x_", "xyx", "_x_", "x_x"]}[kind]
    return np.array([[T if ch == "_" else (a if ch == "x" else b) for ch in row] for row in art],
                    np.uint8)
