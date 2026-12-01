"""A sprite sheet of a run-and-gun world: everything it draws, in one 64 x 96 frame.

The reference frame (rollout.reference_frame) is one moment of the level, so it
shows whatever happened to be on screen: often no soldier, no bunker, no shot, the
hero in one pose. `sprite_sheet(game)` shows every sprite of the world instead, laid
out the same way in every world, so a model can learn to read "the hero is drawn
like this, a soldier like that" off a fixed place on the sheet:

    rows  0-15   the HUD as the game draws it (full lives, 6 kills, in the world's
                 corner), over 12 cells of 8 x 16, sprites standing on row 15:
                 hero facing right (stand, run0, run1, jump), hero facing left
                 (the same), soldier facing left (two strides), facing right (two)
    rows 16-23   12 cells of 8 x 8: bunker whole (barrel left, right), hit (left,
                 right), rubble, blast (big, small), shot (right, left), enemy
                 shot, two empty
    rows 24-63   the scenery, one section per zone look (96, 48, 32 or 24 px wide):
                 sky and its lower band, stars, sun or moon, far layers, ground two
                 tiles high, a pit, a ledge two tiles up, the props on the ground

Every cell lines up with the model's 8 x 8 patches. The sky behind the cast is the
first look's, so sprites sit on the backdrop they are drawn against in play. Nothing
here is random: the sheet is a function of the world (its theme and seed) alone.
"""

from __future__ import annotations

import numpy as np

from games.palette import stamp

H, W, T = 64, 96, 8
CAST_ROWS = 16  # hero and soldiers, 8 x 16 cells
SMALL_ROWS = 8  # bunkers, blasts, shots, 8 x 8 cells
SCENE_TOP = CAST_ROWS + SMALL_ROWS  # 24
GROUND = 48  # top of the scenery's ground: two tiles high
LEDGE = GROUND - 2 * T  # two tiles up, as in the levels
SHEET_KILLS = 6  # enough tally pixels to show its colour and corner

# The scenery's tiles, by section width in tiles: G ground, D a prop on ground (the
# looks' props in turn), P pit, L ground with a ledge above. Narrow sections put the
# ledge over the pit instead.
LAYOUTS = {12: "GDGGPPGGDLLG", 6: "DPPDLL", 4: "DPPD", 3: "DPP"}


def sprite_sheet(game) -> np.ndarray:
    """The (64, 96) uint8 sprite sheet of `game`'s world (see the module docstring).
    Reads only the world (theme, sprites, seed); `game` is untouched."""
    theme, art, cast = game.theme, game._art, game.theme.cast
    looks = theme.looks
    sheet = np.empty((H, W), np.uint8)

    # The backdrop of the cast rows: the first look's sky, with its lower band.
    first = looks[0]
    sheet[:SCENE_TOP] = first.sky
    if first.split < SCENE_TOP:
        sheet[first.split : SCENE_TOP] = first.sky2

    # Cast: 12 cells of 8 x 16, each sprite standing on the cell's bottom row.
    cast_cells = ([art.hero[(n, 1)] for n in ("stand", "run0", "run1", "jump")]
                  + [art.hero[(n, -1)] for n in ("stand", "run0", "run1", "jump")]
                  + [art.enemy[(k, -1)] for k in (0, 1)]
                  + [art.enemy[(k, 1)] for k in (0, 1)])
    for i, spr in enumerate(cast_cells):
        stamp(sheet, spr, i * T + (T - spr.shape[1]) // 2, CAST_ROWS - spr.shape[0])

    # Small things: 8 x 8 cells, each centred in its cell.
    small = [art.bunker[(False, -1)], art.bunker[(False, 1)], art.bunker[(True, -1)],
             art.bunker[(True, 1)], art.rubble, art.blast[0], art.blast[1], art.shot[1],
             art.shot[-1], art.enemy_shot]
    for i, spr in enumerate(small):
        h, w = spr.shape
        stamp(sheet, spr, i * T + (T - w) // 2, CAST_ROWS + (SMALL_ROWS - h) // 2)

    # The HUD, drawn exactly as GunnerGame.render draws it.
    lives = game.config.lives
    for i in range(lives):
        stamp(sheet, cast.life, W - 5 - 4 * i if cast.lives_right else 2 + 4 * i, 2)
    for k in range(SHEET_KILLS):
        sheet[2, 2 + 2 * k if cast.lives_right else W - 3 - 2 * k] = cast.tally

    # Scenery: one section per look.
    width = W // len(looks)
    for i, look in enumerate(looks):
        _scenery(sheet, look, game.seed, i * width, width)
    return sheet


def _scenery(sheet: np.ndarray, look, seed: int, x0: int, width: int) -> None:
    """One look's sky, far layers, ground, pit, ledge and props in columns
    x0 .. x0 + width, rows SCENE_TOP .. H."""
    from games.theme import skyline

    rows = np.arange(SCENE_TOP, H)[:, None]
    xs = np.arange(x0, x0 + width)
    part = sheet[SCENE_TOP:, x0 : x0 + width]
    part[:] = look.sky
    if look.split < H:
        part[rows[:, 0] >= look.split] = look.sky2
    if look.stars >= 0:
        for dy, dx in ((3, 3), (6, width // 2 + 1), (2, width - 5)):
            part[dy, dx] = look.stars
    if look.sun is not None:
        colour, _, _, r = look.sun
        cx, cy = x0 + width * 3 // 4, SCENE_TOP + r + 2
        part[((xs[None, :] - cx) ** 2 + (rows - cy) ** 2) <= r * r] = colour
    for style, colour, _, base, amp, salt in look.layers:
        heights = skyline(style, seed, xs, base, amp, salt)
        part[rows >= H - heights[None, :]] = colour

    layout = LAYOUTS[width // T]
    decor = 0
    for j, kind in enumerate(layout):
        sx = x0 + j * T
        if kind == "P":
            sheet[H - 4 :, sx : sx + T] = look.pit_fill
            stamp(sheet, look.pit, sx, H - 6)
            if "L" not in layout:
                stamp(sheet, look.ledge, sx, LEDGE)
            continue
        stamp(sheet, look.top, sx, GROUND)
        for y in range(GROUND + T, H, T):
            stamp(sheet, look.body, sx, y)
        if kind == "D":
            prop = look.decor[decor % len(look.decor)]
            decor += 1
            stamp(sheet, prop, sx, GROUND - prop.shape[0])
        elif kind == "L":
            stamp(sheet, look.ledge, sx, LEDGE)
