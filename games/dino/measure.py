"""Read the dino's state back out of a rendered frame.

Everything the game knows is drawn into the frame, so a generated clip can be
measured the same way a real one is -- which is how you check whether a model
actually did what its actions asked for, rather than whether its loss went down.

The dino stands at a fixed x, so its column band is known. Obstacles pass through
that band, and when one does it can be the lowest thing in it, so a single reading
can be wrong. Two defences: compare clips generated from the *same* noise with
different actions, where the obstacles are nearly the same and mostly cancel, and
average over several clips.
"""

from __future__ import annotations

import numpy as np

from games.dino import sprites
from games.dino.game import DinoConfig, DinoGame, draw_game_over

# Columns the dino can occupy: it is 11 wide standing and 15 ducking, at a fixed x.
DINO_COLUMNS = slice(DinoConfig.dino_x, DinoConfig.dino_x + sprites.DINO_DUCK[0].shape[1])
REST_ROW = DinoConfig.ground_y - 1  # the row a sprite's feet sit on at altitude 0
EMPTY = -1  # no sprite found in the band

_CONFIG = DinoConfig()
_GAME_OVER = np.zeros((_CONFIG.height, _CONFIG.width), dtype=bool)
draw_game_over(_GAME_OVER, _CONFIG)


def shows_game_over(frame: np.ndarray, min_share: float = 0.8) -> bool:
    """Whether the GAME OVER message is drawn: at least `min_share` of its pixels on.

    The message is 2x size in the middle of the sky, where nothing else is drawn
    densely, so an ordinary frame lights only a few of its pixels. Below 1 so a
    generated frame that draws it slightly wrong still counts as a crash.
    """
    return bool(frame[_GAME_OVER].mean() >= min_share)


def sprite_rows(frame: np.ndarray) -> tuple[int, int]:
    """(top, bottom) rows of what is drawn in the dino's band, or (EMPTY, EMPTY).

    Rows at and below the ground line are ignored, so the ground and its scrolling
    dots never count as the sprite.
    """
    band = frame[: DinoConfig.ground_y, DINO_COLUMNS]
    rows = np.flatnonzero(band.any(axis=1))
    if rows.size == 0:
        return EMPTY, EMPTY
    return int(rows[0]), int(rows[-1])


def altitude(frame: np.ndarray) -> int:
    """Pixels between the ground and the bottom of the dino, as the game counts them."""
    _, bottom = sprite_rows(frame)
    return EMPTY if bottom == EMPTY else REST_ROW - bottom


def sprite_height(frame: np.ndarray) -> int:
    """How tall the thing in the dino's band is: ~12 standing, ~7 ducking."""
    top, bottom = sprite_rows(frame)
    return EMPTY if top == EMPTY else bottom - top + 1


def altitude_trace(frames: np.ndarray) -> np.ndarray:
    """Altitude for every frame of a clip: (T,) ints."""
    return np.array([altitude(f) for f in frames])


def height_trace(frames: np.ndarray) -> np.ndarray:
    """Sprite height for every frame of a clip: (T,) ints."""
    return np.array([sprite_height(f) for f in frames])


def play(actions, seed: int = 0, config: DinoConfig | None = None) -> np.ndarray:
    """Play exactly these actions from a fresh game: (len(actions) + 1, H, W) bool.

    The game is deterministic given its seed, so replaying the same seed with one
    action changed gives the exact counterfactual -- the ground truth to hold a
    model's answer against.
    """
    game = DinoGame(seed=seed, config=config or DinoConfig())
    frames = [game.render()]
    for action in actions:
        frames.append(game.step(int(action)).copy())
    return np.array(frames)
