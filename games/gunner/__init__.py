"""A side-scrolling run-and-gun on an endless level, in 16 colours.

Pure numpy, like games.dino and games.explore. `games.gunner.play` (pygame) is
imported separately.
"""

from games.gunner.game import (
    ACTION_NAMES,
    LEFT,
    NONE,
    NUM_ACTIONS,
    RIGHT,
    GunnerConfig,
    GunnerGame,
    action,
    level,
    parts,
)

__all__ = ["ACTION_NAMES", "LEFT", "NONE", "NUM_ACTIONS", "RIGHT", "GunnerConfig",
           "GunnerGame", "action", "level", "parts"]
