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


def decides(t: int, key_frames: int) -> bool:
    """Whether a recorded clip's key may change at action t: 0, then the first action
    of each tubelet (t = 1, 3, 5, ... for key_frames 2). A model adds a tubelet's two
    actions, so "fire, nothing" and "nothing, fire" reach it as the same input; keys
    held for whole tubelets put every press on a tubelet's first frame (FINDINGS 37)."""
    return t == 0 or (t - 1) % key_frames == 0 or key_frames == 1


class Trigger:
    """A bot's trigger finger: buttons act on the press, so a bot that held fire down
    would fire once. It taps instead, at most every `every` game frames (counted in the
    game's ticks, so it means the same whether the bot is asked every frame or once a
    tubelet; the gunner bot's rule)."""

    def __init__(self, every: int = 6) -> None:
        self.every, self.last = every, -10**9

    def __call__(self, want: bool, tick: int) -> bool:
        if want and tick - self.last >= self.every:
            self.last = tick
            return True
        return False


def held(rng: np.random.Generator, n: int, mean_hold: float, choices: int) -> np.ndarray:
    """`n` values in 0..`choices` - 1, each held for a geometric number of steps."""
    out = np.empty(n, dtype=np.int64)
    i = 0
    while i < n:
        hold = int(rng.geometric(1 / mean_hold))
        out[i : i + hold] = rng.integers(choices)
        i += hold
    return out


def taps(rng: np.random.Generator, n: int, mean_gap: float) -> np.ndarray:
    """A button tapped: 0/1 over `n` steps, down for 1-2 steps after each geometric
    gap (mean `mean_gap`)."""
    on = np.zeros(n, dtype=np.int64)
    i = int(rng.geometric(1 / mean_gap)) - 1
    while i < n:
        length = int(rng.integers(1, 3))
        on[i : i + length] = 1
        i += length + int(rng.geometric(1 / mean_gap))
    return on


def random_keys(rng: np.random.Generator, n: int, mean_hold: float, a_gap: float = 16.0,
                b_gap: float = 8.0, hold_a: float = 0.0) -> np.ndarray:
    """`n` keys from a player who never looks at the screen: the d-pad (nothing or one
    of four directions) held for a geometric number of steps (mean `mean_hold`), A and
    B tapped -- each down for 1-2 steps after a geometric gap (mean `a_gap`, `b_gap`),
    independently. Buttons act on the press in every game, so held ones would record
    mostly presses that do nothing; taps make most of them count (the run-and-gun's
    rule, FINDINGS 37). A d-pad direction that acts as a button (up flaps in Glide,
    jumps in Ascent and the run-and-gun) is held like the d-pad: one press a hold.

    `hold_a`: the chance that A is also held down through a d-pad direction's whole
    hold, for a game where A held means something (the dungeon's strafe: taps alone
    almost never hold it 8 frames, FINDINGS 63). 0 draws nothing extra, so the keys are
    the same as before."""
    dpad, a, b = held(rng, n, mean_hold, 5), taps(rng, n, a_gap), taps(rng, n, b_gap)
    if hold_a > 0:
        starts = np.flatnonzero(np.r_[True, dpad[1:] != dpad[:-1]])
        for s, e in zip(starts, np.r_[starts[1:], n], strict=True):
            if dpad[s] and rng.random() < hold_a:
                a[s:e] = 1
    return dpad * 4 + a * 2 + b
