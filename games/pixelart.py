"""Hand-drawn sprite templates, recoloured per world.

Random mirrored blobs (games/theme.py's `creature`) made worlds hard to read: a
ship, a bird or a slime should look like one. These are small hand-drawn shapes
with a few colour slots, so every world can recolour them without losing what they
are. Letters: 'a' main colour, 'b' second colour, 'e' eye or light, 'k' outline,
'.' transparent.

    sprite = pixelart.make("ship", rng, main=Color.RED, second=Color.WHITE)
"""

from __future__ import annotations

import numpy as np

from games.palette import TRANSPARENT, Color

# Each kind: a list of designs; each design a list of animation frames.
TEMPLATES: dict[str, list[list[list[str]]]] = {
    # Seen from above, nose up (Sky Raid's player).
    "ship": [
        [["...aa...", "...aa...", "..aeea..", ".aaaaaa.", "aabaabaa", "a.aaaa.a",
          "...bb...", "..b..b.."]],
        [["...aa...", "..aaaa..", "..aeea..", ".aaaaaa.", "aaaaaaaa", "bb.aa.bb",
          "...bb...", "........"]],
        [["...ee...", "..aaaa..", ".aaaaaa.", "aaabbaaa", "a.aaaa.a", "a..bb..a",
          "...bb...", "........"]],
    ],
    # Seen from above, coming down (Sky Raid's enemies).
    "raider": [
        [["..b..b..", "...bb...", "a.aaaa.a", "aaaaaaaa", ".aaeeaa.", "..aaaa..",
          "...aa...", "...aa..."]],
        [["........", "..aaaa..", ".aaaaaa.", "abebbeba", "aaaaaaaa", ".a.aa.a.",
          "........", "........"]],
        [["a......a", ".a....a.", "..aaaa..", ".aeaaea.", ".aaaaaa.", "..abba..",
          ".a....a.", "a......a"]],
    ],
    # Side view, facing right, two wingbeats (Glide).
    "flyer": [
        [["..a.....", "..aa....", "..aaa...", ".aaaaaeb", "aaaaaaa.", ".aaaa...",
          "........", "........"],
         ["........", "........", "........", ".aaaaaeb", "aaaaaaa.", ".aaaa...",
          "..aaa...", "..a....."]],
        [["...bb...", "..bbbb..", ".aaaaaa.", "aaaaaeab", "aaaaaaa.", ".aaaaa..",
          "........", "........"],
         ["........", "........", ".aaaaaa.", "aaaaaeab", "aaaaaaa.", ".aaaaa..",
          "..bbbb..", "...bb..."]],
        [["a.......", "aa......", ".aaaaa..", ".aaaaaea", "..aaaaab", "...aa...",
          "........", "........"],
         ["........", "........", ".aaaaa..", "aaaaaaea", "a.aaaaab", "...aa...",
          "........", "........"]],
    ],
    # Seen from above, facing up, sitting and mid-hop (Crossing).
    "hopper": [
        [[".ea..ae.", "..aaaa..", ".aaaaaa.", ".abaaba.", "..aaaa..", ".a....a.",
          "aa....aa", "........"],
         [".ea..ae.", "..aaaa..", ".aaaaaa.", ".abaaba.", "..aaaa..", "..a..a..",
          ".a....a.", "a......a"]],
        [["...aa...", "..aeea..", "..aaaa..", ".aabbaa.", ".aaaaaa.", "..aaaa..",
          "..b..b..", "........"],
         ["...aa...", "..aeea..", "..aaaa..", ".aabbaa.", ".aaaaaa.", "..aaaa..",
          ".b....b.", "b......b"]],
        [["..aaaa..", ".aeaaea.", ".aaaaaa.", "aabbbbaa", ".aaaaaa.", ".aa..aa.",
          ".b....b.", "........"],
         ["..aaaa..", ".aeaaea.", ".aaaaaa.", "aabbbbaa", ".aaaaaa.", "aa....aa",
          "b......b", "........"]],
    ],
    # Seen from above (or side-on), heading up-right at 45 degrees: with the "ship"
    # designs and quarter turns, a ship in eight headings (Cavern).
    "ship45": [
        [[".....aaa", "....aaea", "...aaaa.", "..aaaaa.", ".baaa...", "bbaa....",
          ".bb.....", "........"]],
        [["......aa", ".....aea", "....aaa.", "b..aaa..", "bbaaa...", ".baa....",
          "..b.....", "........"]],
        [["....aaaa", "...aeeaa", "..aaaaa.", ".aaaab..", "baaa....", "bba.....",
          ".b......", "........"]],
    ],
    # Seen from above, two frames (Dungeon's monsters).
    "crawler": [
        [["........", "..aaaa..", ".aaaaaa.", ".eaaaea.", "aaaaaaaa", "aaaaaaaa",
          ".bbbbbb.", "........"],
         ["........", "........", "..aaaa..", ".eaaaea.", "aaaaaaaa", "aaaaaaaa",
          "aabbbbaa", "........"]],
        [["a......a", "aa.aa.aa", ".aaaaaa.", ".aeaaea.", "..aaaa..", "..abba..",
          "........", "........"],
         ["........", "a..aa..a", "aaaaaaaa", ".aeaaea.", "..aaaa..", "..abba..",
          "........", "........"]],
        [["..aaaa..", ".aaaaaa.", ".ebaabe.", ".aaaaaa.", "..aaaa..", ".a.aa.a.",
          "a..aa..a", "........"],
         ["..aaaa..", ".aaaaaa.", ".ebaabe.", ".aaaaaa.", "..aaaa..", "a.aaaa.a",
          "..a..a..", "........"]],
    ],
    # Side view, 8 x 10, facing left, two strides (the run-and-gun's enemies).
    "walker": [
        [["........", "........", "........", "..aaaa..", ".aaaaaa.", ".eaaeaa.",
          "aaaaaaaa", "aaaaaaaa", "abababab", "bbbbbbbb"],
         ["........", "........", "........", "........", ".aaaaaa.", "aeaaeaaa",
          "aaaaaaaa", "aaaaaaaa", "abababab", "bbbbbbbb"]],
        [["..aaaa..", "..eaea..", "..aaaa..", "...bb...", ".aaaaaa.", "ba.aa.a.",
          "...aa...", "..a..a..", "..a..a..", ".bb..bb."],
         ["..aaaa..", "..eaea..", "..aaaa..", "...bb...", ".aaaaaa.", "ba.aa.a.",
          "...aa...", "...aa...", "...aa...", "...bb..."]],
        [["........", "........", "..aaaa..", ".aaaaaa.", "eaaaaaaa", "aaaaaaaa",
          ".bbbbbb.", "a.a..a.a", "a.a..a.a", "........"],
         ["........", "........", "..aaaa..", ".aaaaaa.", "eaaaaaaa", "aaaaaaaa",
          ".bbbbbb.", ".a.aa.a.", ".a.aa.a.", "........"]],
    ],
}


def make(kind: str, rng: np.random.Generator, main: int, second: int,
         eye: int = Color.WHITE, outline: int | None = Color.INK,
         design: int | None = None) -> list[np.ndarray]:
    """One of `kind`'s designs (picked by `rng`, or number `design`), in these colours:
    its frames."""
    designs = TEMPLATES[kind]
    design = designs[int(rng.integers(len(designs))) if design is None else design % len(designs)]
    slot = {"a": main, "b": second, "e": eye, "k": outline if outline is not None else main}
    frames = []
    for art in design:
        spr = np.array([[TRANSPARENT if ch == "." else slot[ch] for ch in row] for row in art],
                       np.uint8)
        if outline is not None:
            from games.theme import outline as draw_outline

            # An outline only where there's room: inside the box, around the shape.
            spr = draw_outline(spr, outline)
        frames.append(spr)
    return frames
