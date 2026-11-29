"""A 16-colour palette for colour games, and sprites written as letters.

A colour frame is a 2D uint8 array of palette indices, [row, column], each 0..15:
the colour version of the binary bitmaps in games/bitmap.py. Sixteen colours is 4
bits a pixel, which a model can take as four binary planes.

Colour sprites are ASCII art with one letter per colour (see LETTERS); '_' is
transparent, so a sprite can stand on any ground.
"""

from __future__ import annotations

import textwrap
from enum import IntEnum

import numpy as np


class Color(IntEnum):
    INK = 0  # near-black: outlines, shadows, fog on the minimap
    NAVY = 1  # panel background, trousers
    DEEP = 2  # deep water
    WATER = 3
    FOAM = 4  # wave crests
    SAND = 5  # beach, skin
    SAND_DARK = 6
    GRASS = 7
    GRASS_DARK = 8
    FOREST = 9  # tree canopies
    TRUNK = 10  # tree trunks, hair
    ROCK = 11
    ROCK_LIGHT = 12
    RED = 13
    YELLOW = 14
    WHITE = 15


PALETTE = np.array([
    (16, 18, 28), (31, 42, 74), (36, 84, 160), (63, 134, 212),
    (165, 214, 240), (227, 201, 139), (184, 154, 92), (86, 160, 62),
    (60, 122, 44), (34, 85, 42), (107, 68, 38), (138, 141, 147),
    (196, 199, 204), (208, 74, 60), (242, 209, 74), (244, 244, 240),
], dtype=np.uint8)

LETTERS = {
    "k": Color.INK, "n": Color.NAVY, "d": Color.DEEP, "w": Color.WATER, "f": Color.FOAM,
    "s": Color.SAND, "S": Color.SAND_DARK, "g": Color.GRASS, "G": Color.GRASS_DARK,
    "F": Color.FOREST, "t": Color.TRUNK, "r": Color.ROCK, "R": Color.ROCK_LIGHT,
    "x": Color.RED, "y": Color.YELLOW, "W": Color.WHITE,
}
TRANSPARENT = 255  # in a parsed sprite; never in a frame


def color_sprite(art: str) -> np.ndarray:
    """Parse letter art into a uint8 array of palette indices; '_' is TRANSPARENT."""
    rows = textwrap.dedent(art).strip("\n").splitlines()
    if len({len(r) for r in rows}) != 1:
        raise ValueError("every row of a colour sprite must be the same width")
    return np.array([[TRANSPARENT if ch == "_" else LETTERS[ch] for ch in row] for row in rows],
                    dtype=np.uint8)


def stamp(canvas: np.ndarray, spr: np.ndarray, x: int, y: int) -> None:
    """Draw a colour sprite with its top-left at (x, y); transparent pixels keep the
    canvas. Clipped at the canvas edges."""
    h, w = spr.shape
    rows, cols = canvas.shape
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, cols), min(y + h, rows)
    if x0 >= x1 or y0 >= y1:
        return
    part = spr[y0 - y : y1 - y, x0 - x : x1 - x]
    region = canvas[y0:y1, x0:x1]
    region[part != TRANSPARENT] = part[part != TRANSPARENT]


def to_rgb(frame: np.ndarray) -> np.ndarray:
    """(..., H, W) palette indices -> (..., H, W, 3) uint8 RGB."""
    return PALETTE[frame]
