"""Ascent: jump from platform to platform up an endless climb.

Side view. Left/right run, A or up jumps (from a platform, on the press: holding it doesn't
jump again on landing); B does nothing. Platforms
are one-way (you land on them from above, jump up through them). The view rises
with you and never comes back down, so falling off its bottom edge costs a life;
you come back on a low platform, blinking. Some platforms slide back and forth and
carry you; some have a creature pacing them (touch it and you lose a life); gems sit
on others, one pixel on the tally each.

Row k of platforms is a pure function of (seed, k), and where a moving platform or a
pacing creature is, of the row and the frame number: none of it is stored. Each
row's main platform drifts smoothly from the row below, never further than a jump
can reach. A world (`make_theme`) sets the art direction, the climber and the
creatures, and the physics: gravity, jump height (always above the row spacing),
run speed, row spacing, platform widths, how many move, creatures and gems.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from games import controller as C
from games import pixelart
from games import theme as K
from games.arcade import ArcadeGame, Hud
from games.bitmap import overlaps
from games.explore.game import _unit, _value_noise
from games.palette import TRANSPARENT, stamp

H, W = 64, 96
FLOOR_Y = 56  # world row of the floor at the bottom; up is negative
SALT_X, SALT_W, SALT_TWO, SALT_MOVE, SALT_ENEMY, SALT_GEM, SALT_STAR = range(70, 77)


@dataclass
class World:
    sky: int
    sky2: int
    split: int
    stars: int
    ledge: np.ndarray  # 4 x 8
    floor_top: np.ndarray
    floor_body: np.ndarray
    climber: dict[str, np.ndarray]
    creature: list[np.ndarray]
    gem: np.ndarray
    gravity: float
    jump: float
    run: float
    spacing: int
    width_min: int
    width_max: int
    move_chance: float
    enemy_chance: float
    gem_chance: float
    hud: Hud


class Ascent(ArcadeGame):
    name = "ascent"

    def make_theme(self, rng: np.random.Generator) -> World:
        r = K.roles(rng)
        stars, _ = K.sky_and_sun(rng, r)
        top, body = K.ground_tiles(rng, r)
        ledge = K.calm(rng, r["ground2"], r["ground"])[:4].copy()
        ledge[0] = r["lip"]
        ledge[3] = TRANSPARENT
        ledge[3, [1, 6]] = r["ground2"]
        climber = K.humanoid(rng, r["hero"], r["hero2"], r["skin"], r["hero2"])
        creature = pixelart.make("walker", rng, r["enemy"], r["enemy2"], outline=None)
        gem = np.full((5, 5), TRANSPARENT, np.uint8)
        gem[0, 2] = gem[4, 2] = gem[2, 0] = gem[2, 4] = r["pickup"]
        gem[1:4, 1:4] = r["pickup"]
        gem[2, 2] = K.pick(rng, [r["pickup"]], 60, among=[15, 14, 4])
        g = float(rng.uniform(0.22, 0.38))
        spacing = int(rng.integers(12, 19))
        peak = float(rng.uniform(spacing + 6, spacing + 12))  # always above the next row
        return World(sky=r["sky"], sky2=r["sky2"], split=int(rng.integers(30, 50)), stars=stars,
                     ledge=ledge, floor_top=top, floor_body=body, climber=climber,
                     creature=creature, gem=gem, gravity=g, jump=float(np.sqrt(2 * g * peak)),
                     run=float(rng.uniform(1.2, 2.0)), spacing=spacing,
                     width_min=int(rng.integers(16, 25)), width_max=int(rng.integers(28, 41)),
                     move_chance=float(rng.uniform(0.0, 0.35)),
                     enemy_chance=float(rng.uniform(0.0, 0.25)),
                     gem_chance=float(rng.uniform(0.1, 0.35)), hud=Hud(rng, r))

    def classic_theme(self) -> World:
        """A blue sky, grassy earth ledges, a climber in red, green crawlers, gold gems."""
        rng = np.random.default_rng(0)
        top, body = K.ground_tiles(rng, {"ground": 10, "ground2": 6, "lip": 7, "style": "meadow"})
        ledge = K.tile(rng, "plain", 10, 6)[:4].copy()
        ledge[0] = 7
        ledge[3] = TRANSPARENT
        ledge[3, [1, 6]] = 6
        gem = np.full((5, 5), TRANSPARENT, np.uint8)
        gem[0, 2] = gem[4, 2] = gem[2, 0] = gem[2, 4] = 14
        gem[1:4, 1:4] = 14
        gem[2, 2] = 15
        g, spacing = 0.3, 15
        return World(sky=3, sky2=4, split=44, stars=-1, ledge=ledge, floor_top=top,
                     floor_body=body, climber=K.humanoid(rng, 13, 1, 5, 1),
                     creature=pixelart.make("walker", rng, 8, 9, eye=15, outline=None, design=0),
                     gem=gem, gravity=g, jump=float(np.sqrt(2 * g * (spacing + 9))), run=1.5,
                     spacing=spacing, width_min=20, width_max=34, move_chance=0.15,
                     enemy_chance=0.12, gem_chance=0.2, hud=Hud.classic())

    # --- the climb ------------------------------------------------------------------

    def _u(self, k: int, salt: int, j: int = 0) -> float:
        return float(_unit(self.seed, np.array([k]), np.array([j]), salt)[0])

    def row(self, k: int) -> list[dict]:
        """Row k's platforms now: dicts with x, y, w, dx (this frame), creature (bool),
        gem (bool). Row 0 is the floor. Cached per row; positions follow the frame."""
        if k not in self._rows:
            if len(self._rows) > 64:
                self._rows.pop(next(iter(self._rows)))
            self._rows[k] = self._layout(k)
        out = []
        for p in self._rows[k]:
            x = p["x0"]
            dx = 0.0
            if p["amp"]:
                x = p["x0"] + p["amp"] * np.sin(self.tick * p["speed"] + p["phase"])
                dx = p["amp"] * p["speed"] * np.cos(self.tick * p["speed"] + p["phase"])
            out.append({**p, "x": float(x), "dx": float(dx)})
        return out

    def _layout(self, k: int) -> list[dict]:
        w = self.theme
        y = FLOOR_Y - k * w.spacing
        if k == 0:
            return [{"x0": 0.0, "y": y, "w": W, "amp": 0.0, "speed": 0.0, "phase": 0.0,
                     "creature": False, "gem": False, "k": k, "i": 0}]
        out = []
        n = 1 + (self._u(k, SALT_TWO) < 0.45)
        for i in range(n):
            width = int(w.width_min + (w.width_max - w.width_min) * self._u(k, SALT_W, i))
            if i == 0:  # the main platform: drifts smoothly row to row, always reachable
                c = 14 + (W - 28) * float(_value_noise(self.seed, np.array([k / 3.0]),
                                                       np.array([0.0]), 1.0, SALT_X)[0])
            else:
                c = 8 + (W - 16) * self._u(k, SALT_X, 1)
            moving = i == 0 and self._u(k, SALT_MOVE) < w.move_chance
            out.append({
                "x0": float(np.clip(c - width / 2, 0, W - width)), "y": y, "w": width,
                "amp": 8.0 + 10 * self._u(k, SALT_MOVE, 1) if moving else 0.0,
                "speed": 0.02 + 0.03 * self._u(k, SALT_MOVE, 2), "phase": 6.28 * self._u(k, 9),
                "creature": (width >= 24 and not moving
                             and self._u(k, SALT_ENEMY, i) < w.enemy_chance),
                "gem": self._u(k, SALT_GEM, i) < w.gem_chance, "k": k, "i": i})
        return out

    def creature_x(self, p: dict) -> float:
        """A creature paces its platform, a triangle wave in time."""
        span = max(p["w"] - 8, 1)
        t = (self.tick * 0.5 + 37 * p["k"]) % (2 * span)
        return p["x"] + (t if t < span else 2 * span - t)

    def rows_on_screen(self) -> range:
        sp = self.theme.spacing
        lo = max(0, int((FLOOR_Y - (self.cam + H)) // sp))
        hi = int((FLOOR_Y - self.cam) // sp) + 1
        return range(lo, hi + 1)

    # --- rules ----------------------------------------------------------------------

    def _start(self) -> None:
        self._rows: dict[int, list[dict]] = {}
        self.cam = 0.0  # world row at the top of the screen; goes up (negative), never down
        self.x, self.y, self.vy = 44.0, float(FLOOR_Y - 10), 0.0
        self.on: dict | None = None  # the platform you stand on
        self.facing = 1
        self.running = False
        self.taken: set[tuple[int, int]] = set()  # gems collected (row, platform)

    def _respawn(self) -> None:
        # Back on the lowest platform still on screen.
        for k in self.rows_on_screen():
            for p in self.row(k):
                if p["y"] - self.cam < H - 6:
                    self.x, self.y = p["x"] + p["w"] / 2 - 4, float(p["y"] - 10)
                    self.vy, self.on = 0.0, p
                    return

    def _update(self, key: int) -> None:
        w = self.theme
        d, a, _ = C.parts(key)
        self.running = d in (C.LEFT, C.RIGHT)
        if self.running:
            self.facing = -1 if d == C.LEFT else 1
            self.x = float(np.clip(self.x + self.facing * w.run, 0, W - 8))
        if self.on is not None:  # a moving platform carries you
            now = next((p for p in self.row(self.on["k"]) if p["i"] == self.on["i"]), None)
            if now is not None:
                self.x = float(np.clip(self.x + now["dx"], 0, W - 8))
                if not (now["x"] - 6 < self.x < now["x"] + now["w"] - 2):
                    self.on = None  # walked off the end
            if self.on is not None and self.pressed(key, lambda d, a, b: a or d == C.UP):
                self.vy, self.on = -w.jump, None
        if self.on is None:
            self.vy = min(self.vy + w.gravity, 4.0)
            feet, new_feet = self.y + 10, self.y + 10 + self.vy
            self.y += self.vy
            if self.vy > 0:
                for k in self.rows_on_screen():
                    for p in self.row(k):
                        if feet <= p["y"] + 1e-6 <= new_feet + 1e-6 and \
                                p["x"] - 6 < self.x < p["x"] + p["w"] - 2:
                            self.y, self.vy, self.on = float(p["y"] - 10), 0.0, p
        self.cam = min(self.cam, self.y - 24)
        me = self.climber_sprite() != TRANSPARENT
        for k in self.rows_on_screen():
            for p in self.row(k):
                if p["creature"] and overlaps(me, int(self.x), int(self.y),
                                              w.creature[0] != TRANSPARENT,
                                              int(self.creature_x(p)), int(p["y"] - 10)):
                    self.die(int(self.x), int(self.y - self.cam))
                    return
                if p["gem"] and (p["k"], p["i"]) not in self.taken:
                    gx, gy = p["x"] + p["w"] / 2 - 2, p["y"] - 8
                    if abs(self.x + 4 - gx - 2) < 5 and abs(self.y + 5 - gy - 2) < 7:
                        self.taken.add((p["k"], p["i"]))
                        self.tally += 1
        if self.y - self.cam > H:
            self.die(int(self.x), H - 10)

    def climber_sprite(self) -> np.ndarray:
        c = self.theme.climber
        if self.on is None:
            spr = c["jump"]
        elif self.running:
            spr = c["run0"] if int(self.x) // 4 % 2 else c["run1"]
        else:
            spr = c["stand"]
        return spr if self.facing > 0 else spr[:, ::-1]

    # --- drawing --------------------------------------------------------------------

    def _draw(self, frame: np.ndarray) -> None:
        w = self.theme
        frame[:] = w.sky
        frame[w.split :] = w.sky2
        if w.stars >= 0:  # stars drift down slowly as you climb: depth
            off = int(-self.cam // 4)
            for i in range(24):
                sy = (int(_unit(self.seed, np.array([i]), np.array([1]), SALT_STAR)[0] * 200)
                      + off) % (H + 8) - 4
                sx = int(_unit(self.seed, np.array([i]), np.array([2]), SALT_STAR)[0] * W)
                if 0 <= sy < H:
                    frame[sy, sx] = w.stars
        cam = int(np.floor(self.cam))
        for k in self.rows_on_screen():
            for p in self.row(k):
                sy = p["y"] - cam
                if k == 0:
                    for x in range(0, W, 8):
                        stamp(frame, w.floor_top, x, sy)
                        for yy in range(sy + 8, H, 8):
                            stamp(frame, w.floor_body, x, yy)
                    continue
                x0 = int(round(p["x"]))
                for x in range(x0, x0 + p["w"], 8):
                    part = w.ledge[:, : min(8, x0 + p["w"] - x)]
                    stamp(frame, part, x, sy)
                if p["gem"] and (p["k"], p["i"]) not in self.taken:
                    stamp(frame, w.gem, int(p["x"] + p["w"] / 2 - 2), sy - 8)
                if p["creature"]:
                    cx = self.creature_x(p)
                    spr = w.creature[(self.tick // 6) % 2]
                    stamp(frame, spr, int(cx), sy - 10)
        if self.player_visible:
            stamp(frame, self.climber_sprite(), int(self.x), int(self.y) - cam)


class AscentBot:
    """Heads for the main platform of the row above and jumps when under it."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def act(self, g: Ascent) -> int:
        if g.done or g.dying:
            return C.key()
        k_now = g.on["k"] if g.on is not None else None
        if k_now is None:  # in the air: steer toward the platform below or ahead
            rows = [p for k in g.rows_on_screen() for p in g.row(k) if p["y"] > g.y + 10]
            if not rows:
                return C.key()
            target = min(rows, key=lambda p: p["y"])
            cx = target["x"] + target["w"] / 2 - 4
            return C.key(C.RIGHT if cx > g.x + 2 else C.LEFT if cx < g.x - 2 else C.NONE)
        nxt = [p for p in g.row(k_now + 1)]
        target = nxt[0] if nxt else None
        if target is None:
            return C.key()
        cx = target["x"] + target["w"] / 2 - 4
        here = g.on
        danger = here["creature"] and abs(g.creature_x(here) - g.x) < 14
        d = C.RIGHT if cx > g.x + 3 else C.LEFT if cx < g.x - 3 else C.NONE
        under = abs(cx - g.x) < 14 or danger
        return C.key(d, a=bool(under and self.rng.random() < 0.9))
