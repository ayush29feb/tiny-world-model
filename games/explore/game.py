"""A top-down explorer on an endless map, as a headless engine of 16-colour frames.

You walk one tile at a time with the arrow keys, looking for gold and diamonds; the
view scrolls to keep you in the middle. Step on treasure to collect it: it is gone
for good, which makes collected treasure the one way you change the world.

The side panel is a minimap, one pixel a tile, that fills in as you go: explored
tiles show the colour of their ground, treasure you have seen but not collected
shows yellow (gold) or light blue (diamond), the rest is dark fog, and you are the
white plus in the middle. It shows far more of the world than the view -- 15 tiles
either side and 28 up and down -- so what you've seen stays in the frame. Under it,
a tally strip gets one pixel per treasure collected, in its colour.

    game = ExploreGame(seed=0)
    frame = game.reset()               # (64, 96) uint8 palette indices, 0..15
    rgb = games.palette.to_rgb(frame)  # (64, 96, 3) for looking at it
    frame = game.step(Action.RIGHT)
    game.position, game.explored_count

The map is endless in every direction and never stored: the ground at a tile is a
pure function of (seed, x, y), layered value noise for elevation and forest cover
plus a per-tile hash for scattered rocks and flowers. Walk away and come back and
you find exactly the same world, which is what lets a world model's memory be
checked against the truth. Only what you have explored is state.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from games.explore import tiles
from games.palette import Color, stamp


class Action(IntEnum):
    NOOP = 0
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4


STEP = {Action.UP: (0, -1), Action.DOWN: (0, 1), Action.LEFT: (-1, 0), Action.RIGHT: (1, 0)}
FACING = {Action.UP: "up", Action.DOWN: "down", Action.LEFT: "left", Action.RIGHT: "right"}


class Ground(IntEnum):
    WATER = 0
    SAND = 1
    GRASS = 2
    FLOWERS = 3
    TREE = 4
    ROCK = 5


BLOCKED = (Ground.WATER, Ground.TREE, Ground.ROCK)
ATLAS = np.stack([tiles.WATER, tiles.SAND, tiles.GRASS, tiles.FLOWERS, tiles.TREE, tiles.ROCK])
# One colour per kind of ground on the minimap.
MAP_COLOR = np.array([Color.WATER, Color.SAND, Color.GRASS, Color.GRASS, Color.FOREST,
                      Color.ROCK], np.uint8)


class Loot(IntEnum):
    NONE = 0
    GOLD = 1
    DIAMOND = 2


LOOT_SPRITE = {Loot.GOLD: tiles.GOLD, Loot.DIAMOND: tiles.DIAMOND}
LOOT_COLOR = np.array([Color.INK, Color.YELLOW, Color.FOAM], np.uint8)


@dataclass(frozen=True)
class ExploreConfig:
    tile: int = 8  # pixels per tile, both ways
    view: int = 8  # tiles across and down the view
    panel: int = 32  # pixels of side panel to the right of the view
    step_frames: int = 4  # frames to walk one tile: 2 pixels a frame
    reveal: int = 4  # tiles within this distance of you count as explored
    map_scale: int = 1  # minimap pixels per tile; the minimap fills the panel

    # Terrain. Elevation below `water` is water, below `sand` is beach; forest
    # cover above `forest` grows trees on land.
    elevation_scale: float = 14.0
    forest_scale: float = 9.0
    water: float = 0.33
    sand: float = 0.38
    forest: float = 0.6
    rock_chance: float = 0.03
    flower_chance: float = 0.05
    gold_chance: float = 0.02  # of open tiles
    diamond_chance: float = 0.0025
    tally_rows: int = 5  # rows under the minimap, one pixel per treasure collected

    @property
    def height(self) -> int:
        return self.view * self.tile

    @property
    def width(self) -> int:
        return self.view * self.tile + self.panel


# --- the endless map -----------------------------------------------------------

_MASK = (1 << 64) - 1


def _hash(seed: int, x: np.ndarray, y: np.ndarray, salt: int) -> np.ndarray:
    """A well-mixed 64-bit hash of (seed, x, y, salt) per element (splitmix64).
    Multiplication wraps around on purpose."""
    with np.errstate(over="ignore"):
        return _mix(seed, x, y, salt)


def _mix(seed: int, x, y, salt: int) -> np.ndarray:
    h = (np.asarray(x, np.int64).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
         ^ np.asarray(y, np.int64).astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
         ^ np.uint64((seed * 0x165667B19E3779F9 + salt * 0x27D4EB2F165667C5) & _MASK))
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return h ^ (h >> np.uint64(31))


def _unit(seed: int, x, y, salt: int) -> np.ndarray:
    """A uniform number in [0, 1) per tile, fixed by (seed, x, y, salt)."""
    return (_hash(seed, x, y, salt) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _value_noise(seed: int, x: np.ndarray, y: np.ndarray, scale: float, salt: int) -> np.ndarray:
    """Smooth noise in [0, 1): random values on a lattice `scale` tiles apart,
    blended with a smoothstep between the four corners around each tile."""
    fx, fy = x / scale, y / scale
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    tx, ty = fx - x0, fy - y0
    sx, sy = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
    v00, v10 = _unit(seed, x0, y0, salt), _unit(seed, x0 + 1, y0, salt)
    v01, v11 = _unit(seed, x0, y0 + 1, salt), _unit(seed, x0 + 1, y0 + 1, salt)
    top = v00 + (v10 - v00) * sx
    bottom = v01 + (v11 - v01) * sx
    return top + (bottom - top) * sy


def terrain(seed: int, x, y, config: ExploreConfig = ExploreConfig()) -> np.ndarray:
    """The ground at tiles (x, y): a Ground per element, the same every time."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    c = config
    elevation = (0.65 * _value_noise(seed, x, y, c.elevation_scale, 1)
                 + 0.35 * _value_noise(seed, x, y, c.elevation_scale / 2.5, 2))
    forest = _value_noise(seed, x, y, c.forest_scale, 3)
    scatter = _unit(seed, x, y, 4)
    ground = np.full(x.shape, Ground.GRASS, np.int8)
    ground[scatter < c.rock_chance + c.flower_chance] = Ground.FLOWERS
    ground[scatter < c.rock_chance] = Ground.ROCK
    ground[(forest > c.forest) & (scatter < 0.75)] = Ground.TREE
    ground[elevation < c.sand] = Ground.SAND
    ground[elevation < c.water] = Ground.WATER
    return ground


def treasure(seed: int, x, y, config: ExploreConfig = ExploreConfig(),
             ground: np.ndarray | None = None) -> np.ndarray:
    """The treasure lying at tiles (x, y) before anyone collects it: a Loot per
    element, only ever on open ground. `ground`, if given, is terrain() there."""
    c = config
    if ground is None:
        ground = terrain(seed, x, y, c)
    u = _unit(seed, np.asarray(x, np.float64), np.asarray(y, np.float64), 5)
    loot = np.where(u < c.diamond_chance, Loot.DIAMOND,
                    np.where(u < c.diamond_chance + c.gold_chance, Loot.GOLD, Loot.NONE))
    return np.where(np.isin(ground, BLOCKED), Loot.NONE, loot).astype(np.int8)


# --- the game ------------------------------------------------------------------


WINDOW = 96  # tiles of terrain (and of what's explored) kept around you; see _ground
RECENTRE = 16  # recompute the window once you are this far from its centre
MIN_OPEN_AREA = 150  # tiles you must be able to walk to from where you start


class ExploreGame:
    def __init__(self, seed: int | None = None, config: ExploreConfig | None = None,
                 theme: str = "random") -> None:
        """`theme`: "random" -- each map its own look, terrain mix and walking speed,
        drawn from its seed (games/explore/theme.py) -- or "classic", the first look."""
        if theme not in ("random", "classic"):
            raise ValueError(f"theme must be 'random' or 'classic', got {theme!r}")
        self.base_config = config or ExploreConfig()
        self.theme_mode = theme
        self.reset(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        """A fresh game: a new map if `seed` is given, else the same one again.

        You start on open ground near the middle of the map; `rng` picks where, so
        two games on one map start in different places.
        """
        from dataclasses import replace

        from games.explore.theme import classic_theme, explore_theme

        if seed is not None or not hasattr(self, "seed"):
            self.seed = int(np.random.default_rng(seed).integers(2**31))
            self.theme = (classic_theme() if self.theme_mode == "classic"
                          else explore_theme(self.seed))
        self.config = replace(self.base_config, **self.theme.params)
        self.rng = np.random.default_rng(self.seed)
        self._window: np.ndarray | None = None
        self.explored: set[tuple[int, int]] = set()
        self.collected: set[tuple[int, int]] = set()
        self.found: list[Loot] = []  # what was collected, in order
        self.x, self.y = self._start()
        self.facing = Action.DOWN
        self.moving: Action | None = None
        self.progress = 0
        self.tick = 0
        self._reveal()
        self._collect()
        return self.render()

    def clone(self) -> ExploreGame:
        """An independent copy, for playing a branch without touching this game.

        Cheap (~10x faster than deepcopy once a lot is explored): the terrain and
        treasure windows are replaced, never edited, so the copy can share them; only
        what a step changes in place is copied.
        """
        other = copy.copy(self)
        other.rng = copy.deepcopy(self.rng)
        other.explored, other.collected = set(self.explored), set(self.collected)
        other.found = list(self.found)
        if self._window is not None:
            other._seen, other._taken = self._seen.copy(), self._taken.copy()
        return other

    # -- rules --

    def _ensure_window(self) -> None:
        """Keep terrain and explored-ness for the tiles around you in arrays.

        Computing the noise for every tile of every frame cost ~400 us a frame, and
        looking up ~2,000 minimap tiles in the explored set would cost as much again.
        You move one tile per `step_frames` frames, so a WINDOW-wide square, rebuilt
        only when you are RECENTRE tiles from its middle, serves the view (5 tiles
        each way), the minimap (15 across, 31 down) and the next step from memory.
        """
        half = WINDOW // 2
        if (self._window is not None and abs(self.x - self._wx - half) <= RECENTRE
                and abs(self.y - self._wy - half) <= RECENTRE):
            return
        self._wx, self._wy = self.x - half, self.y - half
        gx, gy = np.meshgrid(np.arange(self._wx, self._wx + WINDOW),
                             np.arange(self._wy, self._wy + WINDOW))
        self._window = terrain(self.seed, gx, gy, self.config)
        self._loot = treasure(self.seed, gx, gy, self.config, ground=self._window)
        self._seen = np.zeros((WINDOW, WINDOW), bool)
        self._taken = np.zeros((WINDOW, WINDOW), bool)
        for record, mask in ((self.explored, self._seen), (self.collected, self._taken)):
            for x, y in record:
                if 0 <= x - self._wx < WINDOW and 0 <= y - self._wy < WINDOW:
                    mask[y - self._wy, x - self._wx] = True

    def _ground(self, xs, ys) -> np.ndarray:
        """Terrain at tiles near you."""
        self._ensure_window()
        return self._window[np.asarray(ys) - self._wy, np.asarray(xs) - self._wx]

    def blocked(self, x: int, y: int) -> bool:
        return int(self._ground(x, y)) in BLOCKED

    def _start(self) -> tuple[int, int]:
        """An open tile from which at least MIN_OPEN_AREA tiles can be walked to, so
        a game never starts boxed into a pocket of forest."""
        r = 20
        for _ in range(1000):
            cx, cy = (int(v) for v in self.rng.integers(-10_000, 10_000, size=2))
            gx, gy = np.meshgrid(np.arange(cx - r, cx + r + 1), np.arange(cy - r, cy + r + 1))
            open_ = ~np.isin(terrain(self.seed, gx, gy, self.config), BLOCKED)
            if not open_[r, r]:
                continue
            seen, frontier = {(r, r)}, [(r, r)]
            while frontier and len(seen) < MIN_OPEN_AREA:
                i, j = frontier.pop()
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a, b = i + di, j + dj
                    if 0 <= a <= 2 * r and 0 <= b <= 2 * r and open_[a, b] and (a, b) not in seen:
                        seen.add((a, b))
                        frontier.append((a, b))
            if len(seen) >= MIN_OPEN_AREA:
                return cx, cy
        raise RuntimeError("found no open start in 1000 tries")

    def _reveal(self, moved: Action | None = None) -> None:
        """Mark the square of tiles within `reveal` of you explored. After a step only
        its leading edge can be new (9 tiles, not 81), so only that is added -- which
        is most of what a step costs when setting up maps with `warp`."""
        r = self.config.reveal
        if moved is None:
            self.explored.update(
                (self.x + dx, self.y + dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1))
        else:
            dx, dy = STEP[moved]
            if dx:
                edge = self.x + dx * r
                self.explored.update((edge, self.y + k) for k in range(-r, r + 1))
            else:
                edge = self.y + dy * r
                self.explored.update((self.x + k, edge) for k in range(-r, r + 1))
        self._ensure_window()
        i, j = self.y - self._wy, self.x - self._wx
        self._seen[i - r : i + r + 1, j - r : j + r + 1] = True

    def step(self, action: int | Action) -> np.ndarray:
        """Advance one frame. A key only matters when you're standing still: it turns
        you to face that way and, if the next tile is open, starts a step there that
        takes `step_frames` frames whatever is pressed meanwhile."""
        action = Action(action)
        if self.moving is None and action != Action.NOOP:
            self.facing = action
            dx, dy = STEP[action]
            if not self.blocked(self.x + dx, self.y + dy):
                self.moving, self.progress = action, 0
        if self.moving is not None:
            self.progress += 1
            if self.progress == self.config.step_frames:
                dx, dy = STEP[self.moving]
                self.x, self.y = self.x + dx, self.y + dy
                moved, self.moving, self.progress = self.moving, None, 0
                self._reveal(moved)
                self._collect()
        self.tick += 1
        return self.render()

    def warp(self, action: int | Action) -> bool:
        """A whole step at once, drawing nothing: for setting up a map that has
        already been explored. The same rules as `step` -- you face `action`, move a
        tile if it's open, explore and collect there -- without the frames between.
        Returns whether you moved."""
        action = Action(action)
        if action == Action.NOOP or self.moving is not None:
            return False
        self.facing = action
        dx, dy = STEP[action]
        if self.blocked(self.x + dx, self.y + dy):
            return False
        self.x, self.y = self.x + dx, self.y + dy
        self.tick += self.config.step_frames
        self._reveal(action)
        self._collect()
        return True

    # -- state --

    @property
    def position(self) -> tuple[int, int]:
        """Where you are in world pixels, mid-step included."""
        c = self.config
        px, py = self.x * c.tile, self.y * c.tile
        if self.moving is not None:
            dx, dy = STEP[self.moving]
            shift = self.progress * c.tile // c.step_frames
            px, py = px + dx * shift, py + dy * shift
        return px, py

    def _collect(self) -> None:
        self._ensure_window()
        i, j = self.y - self._wy, self.x - self._wx
        loot = Loot(int(self._loot[i, j]))
        if loot != Loot.NONE and not self._taken[i, j]:
            self._taken[i, j] = True
            self.collected.add((self.x, self.y))
            self.found.append(loot)

    @property
    def explored_count(self) -> int:
        return len(self.explored)

    @property
    def gold(self) -> int:
        return self.found.count(Loot.GOLD)

    @property
    def diamonds(self) -> int:
        return self.found.count(Loot.DIAMOND)

    def surroundings(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """What a player who could see the whole area would know: (open, seen, loot,
        x0, y0), WINDOW x WINDOW arrays over the tiles around you -- which are
        walkable, which you have explored, which still hold treasure (a Loot) -- and
        the tile coordinates of their top-left corner. Copies, for bots to plan on."""
        self._ensure_window()
        open_ = ~np.isin(self._window, BLOCKED)
        loot = np.where(self._taken, Loot.NONE, self._loot).astype(np.int8)
        return open_, self._seen.copy(), loot, self._wx, self._wy

    # -- drawing --

    def render(self) -> np.ndarray:
        c = self.config
        frame = np.full((c.height, c.width), self.theme.fog, dtype=np.uint8)
        frame[:, : c.view * c.tile] = self._view()
        self._panel(frame)
        return frame

    def _view(self) -> np.ndarray:
        c = self.config
        px, py = self.position
        # You stand on the view's middle tile; the view's top-left world pixel:
        ox, oy = px - (c.view // 2) * c.tile, py - (c.view // 2) * c.tile
        tx0, ty0 = ox // c.tile, oy // c.tile
        n = c.view + 1  # one extra tile each way covers a part-scrolled edge
        xs, ys = np.meshgrid(np.arange(tx0, tx0 + n), np.arange(ty0, ty0 + n))
        ground = self._ground(xs, ys)
        world = self.theme.atlas[ground].transpose(0, 2, 1, 3).reshape(n * c.tile, n * c.tile)
        view = world[oy - ty0 * c.tile :, ox - tx0 * c.tile :][: c.view * c.tile, : c.view * c.tile]
        view = view.copy()
        self._ensure_window()
        loot = self._loot[ys - self._wy, xs - self._wx]
        loot = np.where(self._taken[ys - self._wy, xs - self._wx], Loot.NONE, loot)
        for i, j in zip(*np.nonzero(loot), strict=True):
            stamp(view, self.theme.loot[int(loot[i, j])],
                  (tx0 + j) * c.tile - ox, (ty0 + i) * c.tile - oy)
        at = (c.view // 2) * c.tile
        stamp(view, self.theme.explorer[FACING[self.facing]], at, at)
        return view

    def _panel(self, frame: np.ndarray) -> None:
        """The minimap: the panel filled with the tiles around you, `map_scale` pixels
        each, coloured by their ground once explored and fog (ink) until then. Odd
        sizes, so you are exactly in the middle."""
        c = self.config
        left = c.view * c.tile
        fog = np.uint8(self.theme.fog)
        frame[:, left:] = fog  # the panel's edge, and fog wherever the map isn't
        s = c.map_scale
        nw, nh = (c.panel - 1) // s, (c.height - c.tally_rows - 1) // s
        nw, nh = nw - (nw + 1) % 2, nh - (nh + 1) % 2
        self._ensure_window()
        x0, y0 = self.x - nw // 2 - self._wx, self.y - nh // 2 - self._wy
        area = (slice(y0, y0 + nh), slice(x0, x0 + nw))
        seen = self._seen[area]
        loot = np.where(self._taken[area], Loot.NONE, self._loot[area])
        th = self.theme
        colours = np.where(loot != Loot.NONE, th.loot_color[loot], th.map_color[self._window[area]])
        cells = np.where(seen, colours, fog)
        minimap = np.repeat(np.repeat(cells, s, axis=0), s, axis=1)
        mx = left + 1
        frame[: nh * s, mx : mx + nw * s] = minimap
        # You: a plus at the centre (white in the classic look).
        cx, cy = mx + (nw // 2) * s, (nh // 2) * s
        frame[cy : cy + s, cx - s : cx + 2 * s] = th.marker
        frame[cy - s : cy + 2 * s, cx : cx + s] = th.marker
        # The tally: one pixel per treasure collected, in its colour, filling the rows
        # under the minimap left to right (the first nw * tally_rows of them).
        top = c.height - c.tally_rows
        for i, item in enumerate(self.found[: nw * c.tally_rows]):
            frame[top + i // nw, mx + i % nw] = th.loot_color[item]
