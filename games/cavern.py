"""Cavern: fly a thrust ship through an endless winding cave.

Side view; the camera follows the ship on both axes. Left/right turn the ship (eight
headings, 45 degrees apart) one step a press, A or up thrusts the way it points while
held, B fires that way on the press (up to 3 shots out).
Gravity pulls down and the ship keeps its momentum, so flying is steering against
it. Touching rock costs a life; you come back in the middle of the tunnel, still.
Crystals float along the way (a pixel on the tally each); turrets on the floor and
ceiling shoot at you and can be shot (a pixel each).

The cave is a pure function of (seed, x): the tunnel's centre line and half-height
wander smoothly, and outcrops of rock from a 2D noise crowd its edges, never its
middle. Crystals and turrets come every so many pixels, from (seed, index). A world
(`make_theme`) sets the art direction -- rock, its edge, the open air, glints -- the
ship and turret, and the physics: gravity, thrust, drag, turn rate, how wide and
twisty the tunnel is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from games import controller as C
from games import pixelart
from games import theme as K
from games.arcade import ArcadeGame, Hud
from games.explore.game import _unit, _value_noise
from games.palette import TRANSPARENT, stamp

H, W = 64, 96
SHIP_X, SHIP_Y = 44, 28  # where the camera keeps the ship
HEADINGS = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]
SALT_C, SALT_H, SALT_OUT, SALT_ITEM = range(80, 84)


@dataclass
class World:
    air: int
    glint: int
    rock: np.ndarray  # 8 x 8 texture
    edge: int  # the rock's surface
    ships: list[np.ndarray]  # 8 headings
    turret: np.ndarray
    crystal: np.ndarray
    shot: int
    enemy_shot: int
    gravity: float
    thrust: float
    drag: float
    width: float  # mean tunnel half-height, px
    twist: float  # how far the centre line wanders, px
    scale: float  # px between the centre line's lattice points
    item_every: int
    turret_share: float
    hud: Hud


class Cavern(ArcadeGame):
    name = "cavern"

    def make_theme(self, rng: np.random.Generator) -> World:
        r = K.roles(rng)
        rock = K.calm(rng, r["ground"], r["ground2"])  # bricks read as a wall, not rock
        hero = K.pick(rng, [r["sky"], r["ground"]], 90, among=K.HEROES)
        trim = K.pick(rng, [hero], 60, among=K.HEROES + [11])
        design = int(rng.integers(3))
        up = pixelart.make("ship", rng, hero, trim, eye=r["ui"], outline=None, design=design)[0]
        diag = pixelart.make("ship45", rng, hero, trim, eye=r["ui"], outline=None,
                             design=design)[0]
        ships = []
        for i in range(8):
            base = up if i % 2 == 0 else diag
            ships.append(np.ascontiguousarray(np.rot90(base, -(i // 2))))  # quarter turns clockwise
        bunker = K.bunker(rng, K.pick(rng, [r["ground"]], 60, among=[11, 12, 10, 0, 1]),
                          r["hazard"], r["pickup"])
        crystal = np.full((5, 5), TRANSPARENT, np.uint8)
        crystal[0, 2] = crystal[4, 2] = crystal[2, 0] = crystal[2, 4] = r["pickup"]
        crystal[1:4, 1:4] = r["pickup"]
        crystal[2, 2] = K.pick(rng, [r["pickup"]], 60, among=[15, 14, 4])
        return World(
            # A cave is dark inside, whatever the rock: black or deep blue air.
            air=K.pick(rng, [r["ground"], r["lip"]], 60, among=[0, 1]),
            glint=K.pick(rng, [0, 1], 20, among=[2, 1, 11]), rock=rock,
            edge=r["lip"], ships=ships, turret=bunker["whole"], crystal=crystal,
            shot=K.pick(rng, [r["sky"], r["ground"]], 100, among=K.SHOTS),
            enemy_shot=K.pick(rng, [r["sky"], r["ground"]], 80, among=K.SHOTS + [12]),
            gravity=float(rng.uniform(0.03, 0.07)), thrust=float(rng.uniform(0.14, 0.24)),
            drag=float(rng.uniform(0.96, 0.99)),
            width=float(rng.uniform(14, 22)), twist=float(rng.uniform(8, 22)),
            scale=float(rng.uniform(40, 80)), item_every=int(rng.integers(40, 80)),
            turret_share=float(rng.uniform(0.2, 0.5)), hud=Hud(rng, r))

    def classic_theme(self) -> World:
        """Brown rock round a dark blue cave, a white ship, pale blue crystals."""
        rng = np.random.default_rng(0)
        up = pixelart.make("ship", rng, 15, 13, eye=3, outline=None, design=0)[0]
        diag = pixelart.make("ship45", rng, 15, 13, eye=3, outline=None, design=0)[0]
        ships = [np.ascontiguousarray(np.rot90(up if i % 2 == 0 else diag, -(i // 2)))
                 for i in range(8)]
        crystal = np.full((5, 5), TRANSPARENT, np.uint8)
        crystal[0, 2] = crystal[4, 2] = crystal[2, 0] = crystal[2, 4] = 4
        crystal[1:4, 1:4] = 4
        crystal[2, 2] = 15
        return World(
            air=1, glint=2, rock=K.tile(rng, "plain", 10, 6), edge=6, ships=ships,
            turret=K.bunker(rng, 11, 13, 14)["whole"], crystal=crystal, shot=14, enemy_shot=13,
            gravity=0.05, thrust=0.18, drag=0.975, width=18.0, twist=14.0,
            scale=60.0, item_every=60, turret_share=0.3, hud=Hud.classic())

    # --- the cave -------------------------------------------------------------------

    def centre(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The tunnel's centre line (world y) and half-height at world columns `x`
        (rounded to whole columns). Computed 256 columns at a time and cached: a column
        at a time cost ~120 us a call, most of a frame; `_centre` is the truth."""
        xi = np.round(np.asarray(x, float)).astype(np.int64)
        blocks = np.floor_divide(xi, 256)
        for b in np.unique(blocks).tolist():
            if b not in self._cols:
                if len(self._cols) > 64:
                    self._cols.clear()
                self._cols[b] = np.stack(self._centre(np.arange(b * 256, b * 256 + 256,
                                                                dtype=float)))
        if blocks.size and np.all(blocks == blocks.flat[0]):
            table = self._cols[int(blocks.flat[0])]
            return table[0][xi - blocks * 256], table[1][xi - blocks * 256]
        c = np.empty(xi.shape)
        h = np.empty(xi.shape)
        for b in np.unique(blocks).tolist():
            m = blocks == b
            c[m] = self._cols[b][0][xi[m] - b * 256]
            h[m] = self._cols[b][1][xi[m] - b * 256]
        return c, h

    def _centre(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = self.theme
        z = np.zeros_like(x, dtype=float)
        c = 2 * (_value_noise(self.seed, x / w.scale, z, 1.0, SALT_C) - 0.5) * w.twist
        h = w.width * (0.75 + 0.5 * _value_noise(self.seed, x / (1.7 * w.scale), z, 1.0, SALT_H))
        return c, h

    def solid(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Rock at world pixels (xs, ys), same shape."""
        cols = np.unique(xs)
        c, h = self.centre(cols.astype(float))
        idx = np.searchsorted(cols, xs)
        off = np.abs(ys - c[idx])
        rock = off > h[idx]
        # Outcrops: lumps of rock reaching in from the walls, never into the middle.
        return rock | (self._lumps(np.floor_divide(xs, 8), np.floor_divide(ys, 8))
                       & (off > 0.55 * h[idx]))

    def _lumps(self, tx: np.ndarray, ty: np.ndarray) -> np.ndarray:
        """Which 8 x 8 tiles hold an outcrop; noise per tile, cached (per pixel it cost
        ~0.8 ms a frame)."""
        keys = tx.astype(np.int64) * 100_003 + ty.astype(np.int64)
        uniq, inverse = np.unique(keys, return_inverse=True)
        missing = [k for k in uniq.tolist() if k not in self._lump]
        if missing:
            if len(self._lump) > 20_000:
                self._lump.clear()
            m = np.array(missing, np.int64)
            mx, my = np.floor_divide(m + 50_001, 100_003), None
            my = m - mx * 100_003
            vals = _value_noise(self.seed, mx / 3.0, my / 3.0, 1.0, SALT_OUT) > 0.68
            self._lump.update(zip(missing, vals.tolist(), strict=True))
        table = np.array([self._lump[k] for k in uniq.tolist()])
        return table[inverse].reshape(tx.shape)

    def item(self, k: int) -> tuple[float, float, bool]:
        """(x, y, is a turret) of item k: crystals in the tunnel, turrets on its walls."""
        if k not in self._items:
            self._items[k] = self._item(k)
        return self._items[k]

    def _item(self, k: int) -> tuple[float, float, bool]:
        w = self.theme
        x = 120.0 + k * w.item_every
        c, h = self.centre(np.array([x]))
        u = float(_unit(self.seed, np.array([k]), np.array([0]), SALT_ITEM)[0])
        if u < w.turret_share:  # on the floor or the ceiling
            floor = u < w.turret_share / 2
            y = c[0] + h[0] - 8 if floor else c[0] - h[0]
            return x, float(y), True
        return x, float(c[0] + (u - 0.5) * h[0]), False

    def items_near(self) -> list[tuple[int, float, float, bool]]:
        """Items within 70 px, not taken or destroyed; once a frame."""
        key = (int(self.x), len(self.gone))
        if self._near_key != key:
            self._near_key, self._near = key, self._items_near()
        return self._near

    def _items_near(self) -> list[tuple[int, float, float, bool]]:
        w = self.theme
        k0 = max(0, int((self.x - 60 - 120) // w.item_every))
        out = []
        for k in range(k0, k0 + int(140 // w.item_every) + 2):
            if k in self.gone:
                continue
            x, y, turret = self.item(k)
            if abs(x - self.x) < 70:
                out.append((k, x, y, turret))
        return out

    # --- rules ----------------------------------------------------------------------

    def _start(self) -> None:
        self._lump: dict[int, bool] = {}
        self._cols: dict[int, np.ndarray] = {}  # block of 256 columns -> centre, half
        self._items: dict[int, tuple[float, float, bool]] = {}
        self._near_key, self._near = None, []
        self._glints = np.random.default_rng([self.seed, 5]).random((64, 64)) < 0.01
        self.x = 20.0
        c, _ = self.centre(np.array([self.x]))
        self.y = float(c[0] - 4)
        self.vx, self.vy = 0.6, 0.0
        self.heading = 2  # pointing right
        self.shots: list[list[float]] = []  # [x, y, vx, vy]
        self.enemy_shots: list[list[float]] = []
        self.gone: set[int] = set()  # items taken or destroyed

    def _respawn(self) -> None:
        c, _ = self.centre(np.array([self.x]))
        self.y, self.vx, self.vy, self.heading = float(c[0] - 4), 0.3, 0.0, 2
        self.enemy_shots.clear()

    def _update(self, key: int) -> None:
        w = self.theme
        d, a, b = C.parts(key)
        if d in (C.LEFT, C.RIGHT) and self.pressed(key, lambda dd, a, b: dd == d):
            self.heading = (self.heading + (1 if d == C.RIGHT else -1)) % 8
        hx, hy = HEADINGS[self.heading]
        n = np.hypot(hx, hy)
        if a or d == C.UP:
            self.vx += w.thrust * hx / n
            self.vy += w.thrust * hy / n
        self.vy += w.gravity
        self.vx, self.vy = self.vx * w.drag, self.vy * w.drag
        speed = np.hypot(self.vx, self.vy)
        if speed > 2.5:
            self.vx, self.vy = self.vx * 2.5 / speed, self.vy * 2.5 / speed
        self.x += self.vx
        self.y += self.vy
        if self.pressed(key, lambda d, a, b: b) and len(self.shots) < 3:
            self.shots.append([self.x + 3, self.y + 3, 3 * hx / n + self.vx, 3 * hy / n + self.vy])
        ship = w.ships[self.heading] != TRANSPARENT
        ys, xs = np.nonzero(ship)
        if self.solid(np.round(self.x).astype(int) + xs, np.round(self.y).astype(int) + ys).any():
            self.die(SHIP_X, SHIP_Y)
            return
        for k, x, y, turret in self.items_near():
            if not turret and abs(x + 2 - self.x - 4) < 6 and abs(y + 2 - self.y - 4) < 6:
                self.gone.add(k)
                self.tally += 1
        for s in self.enemy_shots:
            if abs(s[0] - self.x - 4) < 4 and abs(s[1] - self.y - 4) < 4:
                self.die(SHIP_X, SHIP_Y)
                return

    def _world_tick(self) -> None:
        kept = []
        for s in self.shots:
            s[0] += s[2]
            s[1] += s[3]
            hit = next((k for k, x, y, t in self.items_near()
                        if t and abs(x + 4 - s[0]) < 5 and abs(y + 4 - s[1]) < 5), None)
            if hit is not None:
                self.gone.add(hit)
                self.tally += 1
                self.blasts.append([int(s[0] - self.x + SHIP_X - 4),
                                    int(s[1] - self.y + SHIP_Y - 4), 8])
            elif abs(s[0] - self.x) < 70 and not self.solid(np.array([int(s[0])]),
                                                            np.array([int(s[1])]))[0]:
                kept.append(s)
        self.shots = kept
        for k, x, y, turret in self.items_near():
            due = (self.tick + 17 * k) % 70 == 0
            if turret and due and not self.dying and abs(x - self.x) < 60:
                dx, dy = self.x - x, self.y - y
                n = max(np.hypot(dx, dy), 1e-6)
                self.enemy_shots.append([x + 4, y + 4, 1.2 * dx / n, 1.2 * dy / n])
        self.enemy_shots = [[x + vx, y + vy, vx, vy] for x, y, vx, vy in self.enemy_shots
                            if abs(x - self.x) < 70 and not self.solid(
                                np.array([int(x)]), np.array([int(y)]))[0]]

    # --- drawing --------------------------------------------------------------------

    def _draw(self, frame: np.ndarray) -> None:
        w = self.theme
        cx, cy = int(round(self.x)) - SHIP_X, int(round(self.y)) - SHIP_Y
        ys, xs = np.mgrid[cy : cy + H, cx : cx + W]
        rock = self.solid(xs, ys)
        frame[:] = w.air
        glints = self._glints[ys % 64, xs % 64] & ~rock  # specks in the air, fixed to the world
        frame[glints] = w.glint
        texture = w.rock[ys % 8, xs % 8]
        frame[rock] = texture[rock]
        edge = rock & ~np.roll(rock, 1, axis=0) | rock & ~np.roll(rock, -1, axis=0)
        frame[edge] = w.edge
        for _, x, y, turret in self.items_near():
            spr = w.turret if turret else w.crystal
            if turret and y < self.centre(np.array([x]))[0][0]:
                spr = spr[::-1]  # hanging from the ceiling
            stamp(frame, spr, int(x) - cx, int(y) - cy)
        for s in self.shots:
            sx, sy = int(s[0]) - cx, int(s[1]) - cy
            if 0 <= sx < W and 0 <= sy < H:
                frame[sy, sx] = w.shot
        for s in self.enemy_shots:
            sx, sy = int(s[0]) - cx, int(s[1]) - cy
            if 0 <= sx < W - 1 and 0 <= sy < H - 1:
                frame[sy : sy + 2, sx : sx + 2] = w.enemy_shot
        if self.player_visible:
            stamp(frame, w.ships[self.heading], SHIP_X, SHIP_Y)


class CavernBot:
    """Aims a little ahead along the tunnel's centre line, leaning up against gravity:
    turns toward that heading and thrusts when pointing roughly there."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.trigger = C.Trigger()
        self.turned = C.NONE  # a turn is one step a press: let go between steps

    def act(self, g: Cavern) -> int:
        if g.done or g.dying:
            self.turned = C.NONE
            return C.key()
        ahead = g.x + 24
        c, _ = g.centre(np.array([ahead]))
        want_x, want_y = 24 - 6 * g.vx, (c[0] - 4 - g.y) - 10 * g.vy - 6
        target = int(np.argmax([hx * want_x + hy * want_y / 1.0 for hx, hy in
                                [(hx / np.hypot(hx, hy), hy / np.hypot(hx, hy))
                                 for hx, hy in HEADINGS]]))
        diff = (target - g.heading) % 8
        d = C.NONE if diff == 0 else C.RIGHT if diff <= 4 else C.LEFT
        d = self.turned = C.NONE if d == self.turned else d
        thrust = diff in (0, 1, 7) and (g.vy > -0.4 or g.y > c[0])
        turret_ahead = any(t and 0 < x - g.x < 50 for _, x, _, t in g.items_near())
        fire = self.trigger(turret_ahead and self.rng.random() < 0.5, g.tick)
        return C.key(d, a=bool(thrust), b=fire)
