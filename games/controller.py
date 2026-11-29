"""One controller for every colour game: a d-pad and two buttons, as on the keyboard.

A key of the controller is what is held: the d-pad (nothing, up, down, left or
right; one direction at a time) and buttons A and B, each pressed or not -- 20
combinations, `key = dpad * 4 + A * 2 + B`. A model trained on several games reads
these, so the same key press is the same token whichever game is on screen; what it
*does* is up to the game:

    keyboard            controller   explorer       run-and-gun
    arrows / WASD       d-pad        walk           left/right run, up jumps
    Z / Space           A            nothing        jump
    X / J               B            nothing        shoot

`to_explore` / `to_gunner` turn a controller key into that game's own action, and
`from_explore` / `from_gunner` the other way for its bots (a bot's jump is A).
"""

from __future__ import annotations

import numpy as np

NONE, UP, DOWN, LEFT, RIGHT = range(5)  # the d-pad; the explorer's Action uses the same ids
NUM_KEYS = 20
DPAD_NAMES = ("", "U", "D", "L", "R")


def key(dpad: int = NONE, a: bool = False, b: bool = False) -> int:
    return dpad * 4 + int(a) * 2 + int(b)


def parts(k: int) -> tuple[int, bool, bool]:
    """(d-pad, A, B) of a controller key."""
    k = int(k)
    if not 0 <= k < NUM_KEYS:
        raise ValueError(f"key must be 0..{NUM_KEYS - 1}, got {k}")
    return k // 4, bool(k & 2), bool(k & 1)


KEY_NAMES = tuple(
    (DPAD_NAMES[d] + ("A" if a else "") + ("B" if b else "")) or "NONE"
    for d, a, b in (parts(k) for k in range(NUM_KEYS))
)


def to_explore(k: int) -> int:
    """The explorer walks with the d-pad; the buttons do nothing."""
    return parts(k)[0]


def from_explore(action: int) -> int:
    return key(int(action))


def to_gunner(k: int) -> int:
    """Left/right run, up or A jumps, B shoots; down does nothing."""
    from games.gunner.game import LEFT as G_LEFT
    from games.gunner.game import NONE as G_NONE
    from games.gunner.game import RIGHT as G_RIGHT
    from games.gunner.game import action

    dpad, a, b = parts(k)
    move = G_LEFT if dpad == LEFT else G_RIGHT if dpad == RIGHT else G_NONE
    return action(move, jump=a or dpad == UP, shoot=b)


def from_gunner(g: int) -> int:
    from games.gunner.game import LEFT as G_LEFT
    from games.gunner.game import RIGHT as G_RIGHT
    from games.gunner.game import parts as g_parts

    move, jump, shoot = g_parts(g)
    return key(LEFT if move == G_LEFT else RIGHT if move == G_RIGHT else NONE, jump, shoot)


def random_keys(rng: np.random.Generator, n: int, mean_hold: float) -> np.ndarray:
    """`n` keys from a player who never looks at the screen: one of the 20 controller
    keys, held for a geometric number of frames."""
    keys = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        hold = int(rng.geometric(1 / mean_hold))
        keys[i : i + hold] = rng.integers(NUM_KEYS)
        i += hold
    return keys
