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
    if not options:  # relax rather than fail: the nearest thing to what was asked
        options = sorted((c for c in among if c not in avoid),
                         key=lambda c: -min([_DIST[c, o] for o in away_from] or [0]))[:3]
    return int(options[int(rng.integers(len(options)))])


def near(rng: np.random.Generator, c: int, lo: float = 25.0, hi: float = 110.0) -> int:
    """A colour related to `c`: different, but not far off (a shade for detail)."""
    options = [o for o in ALL if lo <= _DIST[c, o] <= hi]
    return int(options[int(rng.integers(len(options)))]) if options else c


CAST_ROLES = ("hero", "hero2", "skin", "enemy", "enemy2", "shot", "enemy_shot", "ui", "ui2")


def roles(rng: np.random.Generator, cast: dict[str, int] | None = None) -> dict[str, int]:
    """A colour for every part of a side-on or top-down scene. Backdrop colours sit
    close together; the hero, enemies, shots and hazards stand out from them.

    `cast`: colours already given to the characters (another zone of the same world,
    say). They are kept, and this scene's backdrop is chosen to stand clear of them.
    """
    r: dict[str, int] = {}
    keep_clear = [cast[k] for k in ("hero", "enemy", "shot", "enemy_shot")] if cast else []

    def backdrop(c: int) -> bool:
        return all(distinct(c, o, 60) for o in keep_clear)

    for _ in range(50):
        r["sky"] = int(rng.integers(16))
        r["sky2"] = near(rng, r["sky"], 20, 90)  # a band low in the sky, or the same
        if rng.random() < 0.4:
            r["sky2"] = r["sky"]
        r["far"] = near(rng, r["sky"], 30, 120)
        r["mid"] = near(rng, r["far"], 30, 120)
        if all(backdrop(r[k]) for k in ("sky", "sky2", "far", "mid")):
            break
    back = [r["sky"], r["far"]]
    r["ground"] = pick(rng, back + keep_clear, 70)
    r["ground2"] = near(rng, r["ground"], 25, 110)
    r["ground3"] = near(rng, r["ground"], 25, 140)
    r["lip"] = pick(rng, [r["sky"]], 60)  # the surface line of the ground
    scene = [r["sky"], r["sky2"], r["far"], r["mid"], r["ground"]]
    r["hero"] = pick(rng, scene, 90)
    r["hero2"] = pick(rng, [r["hero"], r["sky"]], 70)
    r["skin"] = pick(rng, [r["hero"], r["sky"]], 50)
    r["enemy"] = pick(rng, scene + [r["hero"]], 80, avoid=[r["hero2"]])
    r["enemy2"] = pick(rng, [r["enemy"], r["sky"]], 70)
    r["hazard"] = pick(rng, [r["ground"], r["sky"]], 70)
    r["hazard2"] = near(rng, r["hazard"], 25, 120)
    r["shot"] = pick(rng, [r["sky"], r["far"], r["mid"]], 110)
    r["enemy_shot"] = pick(rng, [r["sky"], r["far"], r["shot"]], 90)
    r["pickup"] = pick(rng, scene, 90)
    r["ui"] = pick(rng, [r["sky"]], 120)
    r["ui2"] = pick(rng, [r["ui"]], 60)
    r["star"] = pick(rng, [r["sky"]], 100)
    if cast:
        r.update({k: cast[k] for k in CAST_ROLES})
    r["outline"] = int(Color.INK) if _LUMA[r["sky"]] > 70 or rng.random() < 0.7 else r["far"]
    return r


# --- textures ------------------------------------------------------------------

TEXTURES = ("speckle", "dither", "bricks", "stripes", "diagonal", "dots", "waves", "blocks",
            "scales", "grain", "checker", "plain")


def tile(rng: np.random.Generator, kind: str, a: int, b: int, c: int | None = None) -> np.ndarray:
    """An 8 x 8 tile of `kind` in base colour `a` with detail `b` (and `c`)."""
    c = b if c is None else c
    y, x = np.mgrid[0:8, 0:8]
    t = np.full((8, 8), a, np.uint8)
    phase = int(rng.integers(8))
    if kind == "speckle":
        t[rng.random((8, 8)) < 0.18] = b
    elif kind == "dither":
        t[(x + y) % 2 == 0] = b
        t[(rng.random((8, 8)) < 0.15)] = c
    elif kind == "bricks":
        row = y // 3
        mortar = (y % 3 == 2) | ((x + 4 * (row % 2) + phase) % 8 == 0)
        t[mortar] = b
    elif kind == "stripes":
        t[(y + phase) % 4 < 1] = b
    elif kind == "diagonal":
        t[(x + y + phase) % 4 == 0] = b
    elif kind == "dots":
        t[((x + phase) % 4 == 1) & (y % 4 == 1)] = b
        t[((x + phase) % 4 == 3) & (y % 4 == 3)] = c
    elif kind == "waves":
        t[(y + np.round(np.sin((x + phase) / 8 * 2 * np.pi)).astype(int)) % 4 == 0] = b
    elif kind == "blocks":
        t[(x % 4 == 0) | (y % 4 == 0)] = b
        t[(x % 4 == 2) & (y % 4 == 2)] = c
    elif kind == "scales":
        t[((y % 4 == 0) & (x % 4 != 2)) | ((y % 4 == 2) & (x % 4 == 2))] = b
    elif kind == "grain":
        t[(rng.random((8, 8)) < 0.35) & (y % 2 == 0)] = b
    elif kind == "checker":
        t[((x // 2) + (y // 2)) % 2 == 0] = b
    return t


def ground_tiles(rng: np.random.Generator, colors: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """(top, body) tiles for solid ground: the top with a surface lip 1-2 rows deep."""
    kind = TEXTURES[int(rng.integers(len(TEXTURES)))]
    body = tile(rng, kind, colors["ground"], colors["ground2"], colors["ground3"])
    top = tile(rng, kind, colors["ground"], colors["ground2"], colors["ground3"])
    depth = int(rng.integers(1, 3))
    top[:depth] = colors["lip"]
    style = int(rng.integers(3))
    if style == 1:  # a ragged edge
        drop = rng.random(8) < 0.4
        top[depth, drop] = colors["lip"]
    elif style == 2:  # tufts above the lip are drawn as decor; here a second shade
        top[depth] = colors["ground2"]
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
