"""Glide: flap through the gaps of an endless row of pillars, scrolling right.

The world slides left at the world's pace (1 or 2 px a frame) under a fixed camera
that keeps you a quarter of the way in. Gravity pulls you down; A or up flaps (a
fixed kick, on the press: holding it flaps once), down dives. Pillars stand at even
spacing with a gap in each, the gaps wandering up and down; touching a pillar or the
ground costs a life and brings you back in the next gap, blinking. Every gap passed
adds a pixel to the tally.

A world (`make_theme`) sets the look -- sky, far layers, ground, pillar texture and
caps, the flyer -- and the physics: gravity, flap strength, pace, gap size, spacing.
The pillars are a pure function of (seed, pillar index).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from games import controller as C
from games import theme as K
from games.arcade import ArcadeGame, Hud
from games.bitmap import overlaps
from games.explore.game import _unit
from games.palette import TRANSPARENT, stamp

H, W = 64, 96
GROUND = 56  # the ground's top row
PLAYER_X = 22
SALT_GAP, SALT_WIDE = 50, 51


@dataclass
class World:
    sky: int
    sky2: int
    split: int
    layers: list[tuple[str, int, float, int, int, int]]
    ground: np.ndarray  # 8 x 8
    pillar: np.ndarray  # 8 x 8 texture of a pillar
    cap: np.ndarray  # 3 x 8 (widened to the pillar), the end of a pillar at the gap
    flyer: list[np.ndarray]  # 8 x 8: wings up, wings down
    gravity: float
    flap: float
    dive: float
    pace: int
    gap: int
    spacing: int
    hud: Hud


class Glide(ArcadeGame):
    name = "glide"

    def make_theme(self, rng: np.random.Generator) -> World:
        from games import pixelart

        r = K.roles(rng)
        layers = []
        for i in range(int(rng.integers(1, 3))):
            style = r["skylines"][int(rng.integers(len(r["skylines"])))]
            layers.append((style, [r["far"], r["mid"]][i], (0.25, 0.5)[i],
                           int(rng.integers(12, 24)) - 6 * i, int(rng.integers(4, 10)), 60 + i))
        top, _ = K.ground_tiles(rng, r)
        pc = K.pick(rng, [r["sky"], r["sky2"], r["far"], r["mid"]], 80,
                    among=[r["obstacle"], r["obstacle2"], r["ground"], 11, 12, 10, 8, 9, 6])
        pillar = K.calm(rng, pc, K.near(rng, pc, 20, 70), stone=True)
        cap = np.full((3, 8), K.pick(rng, [pc, r["sky"]], 50, among=[r["lip"], 12, 15, 5, 7]),
                      np.uint8)
        cap[2] = K.near(rng, int(cap[0, 0]), 20, 90)
        hero = K.pick(rng, [r["sky"], r["sky2"], r["far"], r["mid"], pc], 90, among=K.HEROES)
        flyer = pixelart.make("flyer", rng, hero, K.pick(rng, [hero], 60, among=K.HEROES + [11]),
                              eye=0 if K._LUMA[hero] > 100 else 15, outline=None)
        g = float(rng.uniform(0.18, 0.32))
        gap = int(rng.integers(20, 29))
        rise = float(rng.uniform(8, 0.55 * gap))  # one flap's climb: always under the gap
        return World(
            sky=r["sky"], sky2=r["sky2"], split=int(rng.integers(30, 48)), layers=layers,
            ground=top, pillar=pillar, cap=cap, flyer=flyer, gravity=g,
            flap=float(np.sqrt(2 * g * rise)), dive=2 * g, pace=int(rng.choice([1, 1, 2])),
            gap=gap, spacing=int(rng.integers(36, 56)), hud=Hud(rng, r))

    def classic_theme(self) -> World:
        """A blue sky over green hills, grey stone pillars, a yellow bird."""
        from games import pixelart

        rng = np.random.default_rng(0)
        top, _ = K.ground_tiles(rng, {"ground": 10, "ground2": 6, "lip": 7, "style": "meadow"})
        pillar = K.tile(rng, "bricks", 11, 12)
        cap = np.full((3, 8), 12, np.uint8)
        cap[2] = 11
        g, gap = 0.25, 24
        return World(
            sky=3, sky2=4, split=40, layers=[("hills", 8, 0.5, 14, 6, 60)], ground=top,
            pillar=pillar, cap=cap,
            flyer=pixelart.make("flyer", rng, 14, 13, eye=0, outline=None, design=1),
            gravity=g, flap=float(np.sqrt(2 * g * 0.45 * gap)), dive=2 * g, pace=1, gap=gap,
            spacing=44, hud=Hud.classic())

    # --- the pillars ------------------------------------------------------------------

    def pillar(self, i: int) -> tuple[int, int, int]:
        """(world x, width, gap top) of pillar `i`; pillar 0 is a screen ahead. Cached:
        `_pillar` is the truth."""
        if i not in self._pillars:
            if len(self._pillars) > 32:
                self._pillars.pop(next(iter(self._pillars)))
            self._pillars[i] = self._pillar(i)
        return self._pillars[i]

    def _pillar(self, i: int) -> tuple[int, int, int]:
        w = self.theme
        x = W + i * w.spacing
        wide = 8 if _unit(self.seed, np.array([i]), np.array([0]), SALT_WIDE)[0] < 0.7 else 16
        # Gaps wander, but never so far from the last one that it can't be reached.
        u = _unit(self.seed, np.arange(i - 3, i + 1), np.zeros(4, np.int64), SALT_GAP)
        centre = 12 + w.gap // 2 + (GROUND - 24 - w.gap) * u.mean()
        return x, wide, int(centre - w.gap // 2)

    def pillars_on_screen(self) -> list[tuple[int, int, int]]:
        sp = self.theme.spacing
        first = max(0, (self.travel - W - 16) // sp)
        out = []
        for i in range(first, first + W // sp + 3):
            x, wide, gap_top = self.pillar(i)
            sx = x - self.travel
            if -16 < sx < W:
                out.append((sx, wide, gap_top))
        return out

    # --- rules --------------------------------------------------------------------

    def _start(self) -> None:
        self._pillars: dict[int, tuple[int, int, int]] = {}
        self.travel = 0  # px the world has slid by
        self.y, self.vy = 28.0, 0.0
        self.flapped = False  # a flap began this frame (read by games.coverage)
        self.passed = 0  # pillars flown past

    def _respawn(self) -> None:
        sp = self.theme.spacing
        nxt = max(0, (self.travel + PLAYER_X - W) // sp + 1)
        _, _, gap_top = self.pillar(nxt)
        self.y, self.vy = float(gap_top + self.theme.gap // 2 - 4), 0.0

    def _update(self, key: int) -> None:
        w = self.theme
        d, a, _ = C.parts(key)
        self.flapped = self.pressed(key, lambda d, a, b: a or d == C.UP)
        if self.flapped:
            self.vy = -w.flap
        self.vy = min(self.vy + w.gravity + (w.dive if d == C.DOWN else 0.0), 4.0)
        self.y = max(0.0, self.y + self.vy)
        me = w.flyer[0] != TRANSPARENT
        if self.y + 8 >= GROUND:
            self.die(PLAYER_X, int(self.y))
            return
        y = int(self.y)
        for sx, wide, gap_top in self.pillars_on_screen():
            if sx >= PLAYER_X + 8 or sx + wide <= PLAYER_X:
                continue  # not level with you: nothing to touch
            block = np.ones((H, wide), bool)
            block[gap_top : gap_top + w.gap] = False
            block[GROUND:] = False
            if overlaps(me, PLAYER_X, y, block, sx, 0):
                self.die(PLAYER_X, y)
                return

    def _world_tick(self) -> None:
        w = self.theme
        self.travel += w.pace
        # Pillar i's far edge is at most W + i * spacing + 16: past us once that is
        # behind PLAYER_X.
        passed = max(0, (self.travel + PLAYER_X - W - 16) // w.spacing + 1)
        if passed > self.passed and not self.dying:
            self.tally += passed - self.passed
        self.passed = passed

    # --- drawing ------------------------------------------------------------------

    def _draw(self, frame: np.ndarray) -> None:
        w = self.theme
        frame[:] = w.sky
        frame[w.split :] = w.sky2
        rows = np.arange(H)[:, None]
        for style, colour, speed, base, amp, salt in w.layers:
            u = int(self.travel * speed) + np.arange(W)
            heights = K.skyline(style, self.seed, u, base, amp, salt)
            frame[(rows >= GROUND - heights[None, :]) & (rows < GROUND)] = colour
        back = frame.copy()  # the sky and far layers, to show through the gaps
        for sx, wide, gap_top in self.pillars_on_screen():
            for x in range(sx, sx + wide, 8):
                for y in range(0, GROUND, 8):
                    stamp(frame, w.pillar, x, y)
            x0, x1 = max(sx, 0), min(sx + wide, W)
            frame[gap_top : gap_top + w.gap, x0:x1] = back[gap_top : gap_top + w.gap, x0:x1]
            for x in range(sx, sx + wide, 8):
                stamp(frame, w.cap, x, gap_top - 3)
                stamp(frame, w.cap, x, gap_top + w.gap)
        off = self.travel % 8
        for x in range(-off, W, 8):
            stamp(frame, w.ground, x, GROUND)
        if self.player_visible:
            stamp(frame, w.flyer[0 if self.vy < 0 else 1], PLAYER_X, int(self.y))


class GlideBot:
    """Aims for the middle of the next gap: flaps when below it and falling."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def act(self, g: Glide) -> int:
        if g.done or g.dying:
            return C.key()
        w = g.theme
        ahead = [p for p in g.pillars_on_screen() if p[0] + p[1] > PLAYER_X - 2]
        gap_top = ahead[0][2] if ahead else 20
        target = gap_top + w.gap / 2 - 4 + self.rng.normal(0, 1.0)
        apex = g.y - w.flap ** 2 / (2 * w.gravity)  # where a flap now would top out
        if g.y > target and g.vy >= -0.5 and apex > gap_top + 1:
            return C.key(a=True) if self.rng.random() < 0.8 else C.key(C.UP)
        return C.key()
