"""A top-down explorer on an endless procedural map, in 16 colours, with treasure.

Pure numpy, like games.dino. `games.explore.play` (pygame) is imported separately.
"""

from games.explore.game import (
    Action,
    ExploreConfig,
    ExploreGame,
    Ground,
    Loot,
    terrain,
    treasure,
)

__all__ = ["Action", "ExploreConfig", "ExploreGame", "Ground", "Loot", "terrain", "treasure"]
