"""A top-down explorer on an endless procedural map, rendered as binary bitmaps.

Pure numpy, like games.dino. `games.explore.play` (pygame) is imported separately.
"""

from games.explore.game import Action, ExploreConfig, ExploreGame, Ground, terrain

__all__ = ["Action", "ExploreConfig", "ExploreGame", "Ground", "terrain"]
