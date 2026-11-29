"""Crossing: hop up an endless stack of lanes -- roads, rivers, safe ground.

Seen from above, 12 tiles across and 8 lanes high. The d-pad hops one tile (4
frames, 2 px a frame); A and B do nothing. Roads carry traffic in one direction at
a lane's own speed: touch it and you lose a life. Rivers carry logs: stand on one
and it carries you, miss and you sink, ride it off the edge and you're gone. Safe
lanes may have obstacles you can't hop into. The view moves up as you get ahead
(never back down), and the tally gets a pixel for every new lane reached.

Lanes are a pure function of (seed, lane), and where every car and log is, of the
lane and the frame number -- so the traffic is never stored, only computed.
A world (`make_theme`) sets the look (grass, road, water, logs, vehicles, props,
the hopper) and how busy and fast it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from games import controller as C
from games import theme as K
from games.arcade import ArcadeGame, Hud
from games.explore.game import _unit
from games.palette import TRANSPARENT, stamp

H, W, T = 64, 96, 8
COLS, ROWS = W // T, H // T
SAFE, ROAD, RIVER = 0, 1, 2
SALT_KIND, SALT_SPEED, SALT_DIR, SALT_LEN, SALT_GAP, SALT_OFF, SALT_PROP = range(60, 67)
HOP = 4  # frames a hop takes


@dataclass
class World:
    grass: np.ndarray
    road: np.ndarray
    water: np.ndarray
    log: np.ndarray  # 8 x 8 log texture
    cars: list[np.ndarray]  # 8 x 8 vehicle tiles, facing right
    prop: np.ndarray  # an obstacle on safe ground
    hopper: list[np.ndarray]  # 8 x 8: still, mid-hop
    road_share: float
    river_share: float
    slow: float
    fast: float
    prop_chance: float
    hud: Hud


class Crossing(ArcadeGame):
    name = "crossing"

    def make_theme(self, rng: np.random.Generator) -> World:
        from games import pixelart

        r = K.roles(rng)
        grass = K.calm(rng, r["floor"], r["floor2"])
        # Each part from what it could be made of: asphalt or dirt, wood, water.
        road_c = K.pick(rng, [r["floor"]], 70, among=[11, 0, 6, 10])
        road = np.full((8, 8), road_c, np.uint8)
        road[3, 1::4] = road[3, 2::4] = K.pick(rng, [road_c], 80, among=[15, 14, 12])  # dashes
        water_c = K.pick(rng, [r["floor"], road_c], 70, among=[r["liquid"], 2, 3])
        water = K.liquid(rng, water_c, K.near(rng, water_c, 20, 90))
        log_c = K.pick(rng, [water_c], 80, among=[10, 6])
        log = K.tile(rng, "grain", log_c, K.near(rng, log_c, 20, 70))
        log[[0, 7]] = K.near(rng, log_c, 20, 70)
        cars = []
        for _ in range(3):
            c = K.pick(rng, [road_c, r["floor"]], 80, among=[13, 14, 15, 3, 2, 12])
            car = np.full((8, 8), TRANSPARENT, np.uint8)
            car[1:7, :] = c
            car[2:6, 5:7] = K.pick(rng, [c], 70, among=[4, 2, 0, 15])  # windscreen at the front
            car[[1, 6], 1] = car[[1, 6], 6] = 0  # wheels
            cars.append(car)
        prop = K.prop(rng, str(rng.choice(list(r["props"]))), r["obstacle"], r["obstacle2"],
                      r["ground2"])
        prop = prop[-8:] if len(prop) >= 8 else np.concatenate(
            [np.full((8 - len(prop), 8), TRANSPARENT, np.uint8), prop])
        hero = K.pick(rng, [r["floor"], road_c, water_c, log_c], 80, among=K.HEROES)
        hopper = pixelart.make("hopper", rng, hero, K.pick(rng, [hero], 60, among=K.HEROES + [8]),
                               eye=0 if K._LUMA[hero] > 100 else 15, outline=None)
        return World(grass=grass, road=road, water=water, log=log, cars=cars, prop=prop,
                     hopper=hopper, road_share=float(rng.uniform(0.25, 0.45)),
                     river_share=float(rng.uniform(0.15, 0.35)),
                     slow=float(rng.uniform(0.3, 0.7)), fast=float(rng.uniform(0.9, 1.8)),
                     prop_chance=float(rng.uniform(0.0, 0.25)), hud=Hud(rng, r))

    def classic_theme(self) -> World:
        """Grass, grey roads with white dashes, a blue river with brown logs, bright cars
        and a yellow hopper."""
        from games import pixelart

        rng = np.random.default_rng(0)
        road = np.full((8, 8), 11, np.uint8)
        road[3, 1::4] = road[3, 2::4] = 15
        log = K.tile(rng, "grain", 10, 6)
        log[[0, 7]] = 6
        cars = []
        for c, glass in ((13, 4), (15, 2), (2, 4)):
            car = np.full((8, 8), TRANSPARENT, np.uint8)
            car[1:7, :] = c
            car[2:6, 5:7] = glass
            car[[1, 6], 1] = car[[1, 6], 6] = 0
            cars.append(car)
        prop = K.prop(rng, "bush", 9, 8, 10)
        prop = np.concatenate([np.full((8 - len(prop), 8), TRANSPARENT, np.uint8), prop])
        return World(grass=K.tile(rng, "plain", 7, 8), road=road, water=K.tile(rng, "waves", 3, 4),
                     log=log, cars=cars, prop=prop,
                     hopper=pixelart.make("hopper", rng, 14, 6, eye=0, outline=None, design=0),
                     road_share=0.35, river_share=0.25, slow=0.5, fast=1.3, prop_chance=0.12,
                     hud=Hud.classic())

    # --- the lanes ------------------------------------------------------------------

    def lane(self, i: int) -> tuple[int, float, int, int, float]:
        """(kind, speed px/frame signed, object length tiles, period px, offset) of lane
        `i`. Lanes 0-1 are safe ground to start on. Cached: `_lane` is the truth."""
        if i not in self._lanes:
            if len(self._lanes) > 64:
                self._lanes.pop(next(iter(self._lanes)))
            self._lanes[i] = self._lane(i)
        return self._lanes[i]

    def _lane(self, i: int) -> tuple[int, float, int, int, float]:
        w = self.theme
        u = lambda salt: float(_unit(self.seed, np.array([i]), np.array([0]), salt)[0])  # noqa: E731
        k = u(SALT_KIND)
        kind = SAFE if i < 2 or k >= w.road_share + w.river_share else (
            ROAD if k < w.road_share else RIVER)
        speed = (w.slow + (w.fast - w.slow) * u(SALT_SPEED)) * (1 if u(SALT_DIR) < 0.5 else -1)
        length = 1 + int(u(SALT_LEN) * 2) if kind == ROAD else 2 + int(u(SALT_LEN) * 3)
        period = (length + 2 + int(u(SALT_GAP) * 4)) * T
        return kind, speed, length, period, u(SALT_OFF) * period

    def objects(self, i: int) -> list[float]:
        """Left edges (px) of the cars or logs in lane `i` now, on or near the screen."""
        kind, speed, length, period, off = self.lane(i)
        if kind == SAFE:
            return []
        start = (off + speed * self.tick) % period
        return [start + k * period - period for k in range(-1, W // period + 3)]

    def blocked(self, col: int, i: int) -> bool:
        if not 0 <= col < COLS:
            return True
        if i not in self._props:
            if len(self._props) > 64:
                self._props.pop(next(iter(self._props)))
            cols = np.arange(COLS)
            u = _unit(self.seed, cols, np.full(COLS, i), SALT_PROP)
            self._props[i] = (u < self.theme.prop_chance) & (self.lane(i)[0] == SAFE) & (i >= 2)
        return bool(self._props[i][col])

    # --- rules ----------------------------------------------------------------------

    def _start(self) -> None:
        self._lanes: dict[int, tuple] = {}
        self._props: dict[int, np.ndarray] = {}
        self.base = 0  # the lowest lane on screen
        self.col, self.row = COLS // 2, 0  # tile column, lane
        self.fx = float(self.col * T)  # x in px (logs carry you off the grid)
        self.hop: tuple[int, int] | None = None  # (d col, d lane) of a hop under way
        self.hop_t = 0
        self.best = 0
        self.safe_spot = (self.col, self.row)

    def _respawn(self) -> None:
        self.col, self.row = self.safe_spot
        self.fx = float(self.col * T)
        self.hop = None

    def _update(self, key: int) -> None:
        d, _, _ = C.parts(key)
        if self.hop is None and d != C.NONE:
            dc, dl = {C.UP: (0, 1), C.DOWN: (0, -1), C.LEFT: (-1, 0), C.RIGHT: (1, 0)}[d]
            col = int(round(self.fx / T)) + dc
            lane = self.row + dl
            if lane >= self.base and not self.blocked(col, lane):
                self.hop, self.hop_t = (dc, dl), 0
        if self.hop is not None:
            self.hop_t += 1
            self.fx += self.hop[0] * T / HOP
            if self.hop_t == HOP:
                self.row += self.hop[1]
                if self.lane(self.row)[0] != RIVER:  # off a log: back on the grid
                    self.fx = float(round(self.fx / T) * T)
                self.hop = None
                if self.row > self.best:
                    self.tally += self.row - self.best
                    self.best = self.row
                self.base = max(self.base, self.row - 3)
        if self.hop is None:
            self._check()

    def _check(self) -> None:
        kind, speed, length, _, _ = self.lane(self.row)
        x = self.fx
        if kind == SAFE:
            self.safe_spot = (int(round(x / T)), self.row)
            return
        on = [o for o in self.objects(self.row) if o - 3 <= x <= o + length * T - 5]
        if kind == ROAD and any(o - 6 < x < o + length * T - 2 for o in self.objects(self.row)):
            self.die(int(x), self.screen_y(self.row))
        elif kind == RIVER:
            if not on:
                self.die(int(x), self.screen_y(self.row))
            else:
                self.fx += speed
                if not -2 <= self.fx <= W - 6:
                    self.die(int(np.clip(self.fx, 0, W - 8)), self.screen_y(self.row))

    def screen_y(self, lane: int) -> int:
        return H - T * (lane - self.base + 1)

    # --- drawing --------------------------------------------------------------------

    def _draw(self, frame: np.ndarray) -> None:
        w = self.theme
        for i in range(self.base, self.base + ROWS):
            y = self.screen_y(i)
            kind, speed, length, _, _ = self.lane(i)
            ground = (w.grass, w.road, w.water)[kind]
            frame[y : y + T] = np.tile(ground, (1, COLS))
            if kind == SAFE:
                for c in range(COLS):
                    if self.blocked(c, i):
                        stamp(frame, w.prop, c * T, y)
            for o in self.objects(i):
                for k in range(length):
                    x = int(round(o)) + k * T
                    if kind == RIVER:
                        stamp(frame, w.log, x, y)
                    else:
                        car = w.cars[i % len(w.cars)]
                        stamp(frame, car if speed > 0 else car[:, ::-1], x, y)
        if self.player_visible:
            y = self.screen_y(self.row)
            if self.hop is not None:
                y -= int(self.hop[1] * T * self.hop_t / HOP)
            stamp(frame, w.hopper[1 if self.hop else 0], int(round(self.fx)), y)


class CrossingBot:
    """Looks ahead with copies of the game: of the hops it can make now (or waiting),
    takes the one that keeps it alive longest, preferring progress up."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def act(self, g: Crossing) -> int:
        if g.done or g.dying or g.hop is not None:
            return C.key()
        options = [C.UP, C.NONE, C.LEFT, C.RIGHT, C.DOWN]
        best, best_score = C.NONE, -1e9
        for d in options:
            sim = g.clone()
            lives = sim.lives
            sim.step(C.key(d), render=False)
            alive = 0
            for _ in range(10):
                if sim.lives < lives or sim.dying:
                    break
                sim.step(C.key(), render=False)
                alive += 1
            score = alive * 10 + (sim.row - g.row) * 25 + self.rng.normal(0, 3)
            if score > best_score:
                best, best_score = d, score
        return C.key(best)
