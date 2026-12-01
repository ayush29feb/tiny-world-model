"""Players for the explorer: one that explores, one that wanders.

    bot = Explorer(np.random.default_rng(0))
    frame = game.step(bot.act(game))

Training data needs both. The Explorer plays like someone exploring: it walks to the
nearest ground it hasn't seen, so its clips cover new terrain and fill the minimap,
and now and then it walks back somewhere it has been -- the returns that show a
model the world stays put. But its keys follow the screen (it heads for the fog), and
in dino a model trained on a bot like that learned to predict the bot instead of
reading the keys. The Wanderer's keys never look at the screen: it holds a random
direction for a few tiles at a time.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from games.explore.game import STEP, Action, ExploreGame

DIRECTIONS = (Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT)


class Wanderer:
    """Holds a random direction for a geometric number of tiles (mean `mean_tiles`),
    pausing now and then. Never looks at the screen; walking into a wall just faces it."""

    def __init__(self, rng: np.random.Generator, mean_tiles: float = 4.0, pause: float = 0.1):
        self.rng, self.mean_tiles, self.pause = rng, mean_tiles, pause
        self.key, self.left = Action.NOOP, 0

    def act(self, game: ExploreGame) -> Action:
        if game.moving is not None:
            return self.key  # ignored mid-step; holding it is what a person does
        if self.left <= 0:
            self.key = (Action.NOOP if self.rng.random() < self.pause
                        else DIRECTIONS[int(self.rng.integers(4))])
            self.left = int(self.rng.geometric(1 / self.mean_tiles))
        self.left -= 1
        return self.key


class Explorer:
    """Goes for treasure it has seen within `reach` steps; otherwise walks to the
    nearest unexplored open tile. Paths are breadth-first over open ground, re-planned
    on arrival. With probability `revisit` a plan goes instead to a random tile it
    explored before, `back` to `2 * back` steps away."""

    def __init__(self, rng: np.random.Generator, revisit: float = 0.15, back: int = 8,
                 reach: int = 12):
        self.rng, self.revisit, self.back, self.reach = rng, revisit, back, reach
        self.path: list[Action] = []
        self.key = Action.NOOP

    def act(self, game: ExploreGame) -> Action:
        if game.moving is not None:
            if game.progress == game.config.step_frames - 1:
                # The step ends this frame. Let go: recorded keys hold for a whole
                # tubelet, and one held into the next frame would start a step the
                # plan never asked for (and, steps being an even number of frames,
                # keep doing it every step). A pause of one frame realigns it.
                return Action.NOOP
            return self.key  # ignored mid-step; holding it through is what a person does
        self.key = self._next(game)
        return self.key

    def _next(self, game: ExploreGame) -> Action:
        if not self.path:
            self.path = self._plan(game)
        if not self.path:  # nothing reachable left to explore: wander off
            return DIRECTIONS[int(self.rng.integers(4))]
        key = self.path.pop(0)
        dx, dy = STEP[key]
        if game.blocked(game.x + dx, game.y + dy):  # stale plan
            self.path = []
            return Action.NOOP
        return key

    def _plan(self, game: ExploreGame) -> list[Action]:
        open_, seen, loot, x0, y0 = game.surroundings()
        start = (game.y - y0, game.x - x0)
        revisiting = self.rng.random() < self.revisit
        order = [DIRECTIONS[i] for i in self.rng.permutation(4)]  # break ties at random
        came: dict[tuple[int, int], tuple[tuple[int, int], Action] | None] = {start: None}
        dist = {start: 0}
        queue = deque([start])
        candidates, frontier = [], None
        while queue:
            cell = queue.popleft()
            d = dist[cell]
            if revisiting:
                if self.back <= d <= 2 * self.back and seen[cell]:
                    candidates.append(cell)
                if d > 2 * self.back:
                    break
            else:
                if seen[cell] and loot[cell] and d <= self.reach:
                    return self._route(came, cell)  # the nearest treasure in reach
                if frontier is None and not seen[cell]:
                    frontier = cell
                if frontier is not None and d > self.reach:
                    break  # no treasure within reach: go explore
            for key in order:
                dx, dy = STEP[key]
                nxt = (cell[0] + dy, cell[1] + dx)
                if (0 <= nxt[0] < open_.shape[0] and 0 <= nxt[1] < open_.shape[1]
                        and open_[nxt] and nxt not in came):
                    came[nxt] = (cell, key)
                    dist[nxt] = d + 1
                    queue.append(nxt)
        if candidates:
            return self._route(came, candidates[int(self.rng.integers(len(candidates)))])
        if frontier is not None:
            return self._route(came, frontier)
        return []

    @staticmethod
    def _route(came, cell) -> list[Action]:
        keys = []
        while came[cell] is not None:
            cell, key = came[cell]
            keys.append(key)
        return keys[::-1]
