"""Sky Raid: a vertical scrolling shooter over an endless procedural land and sea.

The ground scrolls down under you as you fly up (1 or 2 px a frame, by world). The
d-pad flies your ship anywhere on screen, B fires straight up, A fires a spread of
three. Air enemies come in from the top in waves set by the map row they appear at:
drifters weave down, divers home in on your column, gunners hang back and shoot.
Turrets sit on the land, aim at you and stay wrecked once shot. One hit costs a
life; the tally counts kills.

Everything about a world -- palette, sea and land textures, props, cloud layer,
ship and enemy sprites, speeds, how crowded it is -- comes from its seed
(`make_theme`). The ground is a pure function of (seed, tile column, tile row), so
it never needs storing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from games import controller as C
from games import theme as K
from games.arcade import ArcadeGame, Hud
from games.bitmap import overlaps
from games.explore.game import _unit, _value_noise
from games.palette import TRANSPARENT, stamp

H, W, T = 64, 96, 8
COLS = W // T
SEA, SHORE, LAND, PROP1, PROP2 = range(5)
SALT_TERRAIN, SALT_PROP, SALT_TURRET, SALT_WAVE, SALT_KIND, SALT_X, SALT_CLOUD = range(40, 47)


@dataclass
class World:
    atlas: np.ndarray  # (5, 8, 8): sea, shore, land, land + prop, land + other prop
    sea: float  # noise below this is sea
    scale: float  # tiles between terrain lattice points
    scroll: int  # px a frame the ground moves
    ship: np.ndarray  # 8 x 8, nose up
    enemies: list[np.ndarray]  # 8 x 8 per kind: drifter, diver, gunner
    turret: np.ndarray
    wreck: np.ndarray
    shot: np.ndarray  # 1 wide x 3 tall
    enemy_shot: np.ndarray  # 2 x 2
    cloud: int  # cloud colour, or -1
    ship_speed: int
    shot_speed: int
    cooldown: int
    wave_chance: float  # of map rows bringing a wave
    turret_chance: float
    enemy_shot_speed: float
    hud: Hud


@dataclass
class Plane:
    x: float
    y: float
    kind: int  # 0 drifter, 1 diver, 2 gunner
    phase: float


class SkyRaid(ArcadeGame):
    name = "skyraid"

    def make_theme(self, rng: np.random.Generator) -> World:
        from games import pixelart

        r = K.roles(rng)
        # Seen from above: the floor of the place over its liquid, calm textures.
        land = K.calm(rng, r["floor"], r["floor2"])
        sea_c = r["liquid"] if r["liquid"] != r["floor"] else 2
        sea = K.liquid(rng, sea_c, r["liquid2"])
        shore_c = K.pick(rng, [r["floor"], sea_c], 50, among=[5, 6, 12])
        shore = K.calm(rng, shore_c, K.near(rng, shore_c, 20, 70))
        props = []
        for kind in rng.choice(list(r["props"]), 2, replace=len(r["props"]) < 2):
            p = K.prop(rng, str(kind), r["obstacle"], r["obstacle2"], r["ground2"])
            spr = land.copy()
            top = p[-8:] if len(p) >= 8 else np.concatenate(
                [np.full((8 - len(p), 8), TRANSPARENT, np.uint8), p])
            spr[top != TRANSPARENT] = top[top != TRANSPARENT]
            props.append(spr)
        atlas = np.stack([sea, shore, land, *props]).astype(np.uint8)
        backdrop = [sea_c, r["floor"], shore_c]
        hero = K.pick(rng, backdrop, 90, among=K.HEROES)
        ship = pixelart.make("ship", rng, hero, K.pick(rng, [hero], 60, among=K.HEROES + [11]),
                             eye=r["ui"], outline=None)[0]
        enemy_c = K.pick(rng, backdrop + [hero], 80, among=K.ENEMIES)
        enemy2 = K.pick(rng, [enemy_c], 60, among=K.ENEMIES + [12, 15])
        enemies = [pixelart.make("raider", rng, enemy_c, enemy2, eye=r["hazard2"], outline=None,
                                 design=i)[0] for i in range(3)]
        bunker = K.bunker(rng, K.pick(rng, [r["floor"]], 60, among=[11, 12, 10, 0, 1]),
                          r["hazard"], r["pickup"])
        shot_c = K.pick(rng, backdrop + [enemy_c], 100, among=K.SHOTS, avoid=[enemy_c])
        shot = np.array([[shot_c], [shot_c], [r["ui"]]], np.uint8)
        es = K.pick(rng, backdrop + [shot_c], 90, among=K.SHOTS + [12], avoid=[shot_c])
        enemy_shot = np.array([[es, es], [es, es]], np.uint8)
        clouds = not r["dark"] and rng.random() < 0.5
        return World(
            atlas=atlas, sea=float(rng.uniform(0.3, 0.6)), scale=float(rng.uniform(5, 10)),
            scroll=int(rng.choice([1, 1, 2])), ship=ship, enemies=enemies,
            turret=bunker["whole"], wreck=bunker["rubble"], shot=shot, enemy_shot=enemy_shot,
            cloud=K.pick(rng, backdrop, 60, among=[15, 4, 12]) if clouds else -1,
            ship_speed=int(rng.integers(2, 4)), shot_speed=int(rng.integers(4, 7)),
            cooldown=int(rng.integers(4, 9)), wave_chance=float(rng.uniform(0.15, 0.4)),
            turret_chance=float(rng.uniform(0.01, 0.05)),
            enemy_shot_speed=float(rng.uniform(1.0, 2.0)), hud=Hud(rng, r))

    def classic_theme(self) -> World:
        """Green islands in a blue sea, a white fighter, grey raiders."""
        from games import pixelart

        rng = np.random.default_rng(0)
        land = K.tile(rng, "plain", 7, 8)
        sea = K.tile(rng, "waves", 2, 3)
        shore = K.tile(rng, "plain", 5, 6)
        props = []
        for kind in ("tree", "bush"):
            p = K.prop(rng, kind, 9, 8, 10)
            spr = land.copy()
            top = p[-8:] if len(p) >= 8 else np.concatenate(
                [np.full((8 - len(p), 8), TRANSPARENT, np.uint8), p])
            spr[top != TRANSPARENT] = top[top != TRANSPARENT]
            props.append(spr)
        bunker = K.bunker(rng, 11, 13, 14)
        return World(
            atlas=np.stack([sea, shore, land, *props]).astype(np.uint8), sea=0.45, scale=7.0,
            scroll=1, ship=pixelart.make("ship", rng, 15, 13, eye=3, outline=None, design=0)[0],
            enemies=[pixelart.make("raider", rng, 11, 0, eye=13, outline=None, design=i)[0]
                     for i in range(3)],
            turret=bunker["whole"], wreck=bunker["rubble"],
            shot=np.array([[14], [14], [15]], np.uint8),
            enemy_shot=np.full((2, 2), 13, np.uint8), cloud=-1, ship_speed=2, shot_speed=5,
            cooldown=6, wave_chance=0.25, turret_chance=0.03, enemy_shot_speed=1.5,
            hud=Hud.classic())

    # --- the map --------------------------------------------------------------------

    def terrain(self, tx: np.ndarray, ty: np.ndarray) -> np.ndarray:
        """Tile kinds at map tiles (tx, ty): ty counts up the map as you fly."""
        w = self.theme
        n = _value_noise(self.seed, tx.astype(float), ty.astype(float), w.scale, SALT_TERRAIN)
        kind = np.where(n < w.sea, SEA, np.where(n < w.sea + 0.05, SHORE, LAND))
        p = _unit(self.seed, tx, ty, SALT_PROP)
        kind = np.where((kind == LAND) & (p < 0.12), PROP1, kind)
        kind = np.where((kind == LAND) & (p > 0.92), PROP2, kind)
        return kind

    def row(self, ty: int) -> tuple[np.ndarray, np.ndarray]:
        """(tile kinds, turret columns) of map row `ty`, computed once per row. A cache:
        `terrain` is the truth."""
        if ty not in self._rows:
            if len(self._rows) > 64:
                self._rows.pop(next(iter(self._rows)))
            tx = np.arange(COLS)
            kinds = self.terrain(tx, np.full(COLS, ty))
            turret = (kinds == LAND) & (_unit(self.seed, tx, np.full(COLS, ty), SALT_TURRET)
                                        < self.theme.turret_chance)
            self._rows[ty] = (kinds, turret)
        return self._rows[ty]

    def row_top(self, ty: int) -> int:
        """Screen row where map tile row `ty` starts."""
        return H - T * (ty + 1) + self.travel

    # --- rules ----------------------------------------------------------------------

    def _start(self) -> None:
        self._rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._turret_key, self._turret_list = None, []
        self.travel = 0  # px of map flown over
        self.x, self.y = 44, 48
        self.cooldown = 0
        self.shots: list[list[int]] = []  # [x, y, dx]
        self.enemy_shots: list[list[float]] = []  # [x, y, vx, vy]
        self.planes: list[Plane] = []
        self.waved: set[int] = set()  # map rows whose wave has come
        self.wrecked: set[tuple[int, int]] = set()

    def _respawn(self) -> None:
        self.x, self.y = 44, 48
        self.enemy_shots.clear()

    def _update(self, key: int) -> None:
        w = self.theme
        d, a, b = C.parts(key)
        dx = {C.LEFT: -1, C.RIGHT: 1}.get(d, 0)
        dy = {C.UP: -1, C.DOWN: 1}.get(d, 0)
        self.x = int(np.clip(self.x + dx * w.ship_speed, 0, W - 8))
        self.y = int(np.clip(self.y + dy * w.ship_speed, 8, H - 8))
        self.cooldown = max(0, self.cooldown - 1)
        if self.cooldown == 0 and (a or b) and len(self.shots) < 6:
            spread = (-1, 0, 1) if a else (0,)
            for sx in spread:
                self.shots.append([self.x + 3, self.y - 3, sx])
            self.cooldown = w.cooldown * (3 if a else 1)
        me = w.ship != TRANSPARENT
        for p in self.planes:
            if overlaps(me, self.x, self.y, w.enemies[p.kind] != TRANSPARENT, int(p.x), int(p.y)):
                self.die(self.x, self.y)
        for s in self.enemy_shots:
            if overlaps(me, self.x, self.y, w.enemy_shot != TRANSPARENT, int(s[0]), int(s[1])):
                self.die(self.x, self.y)

    def _world_tick(self) -> None:
        """Scrolling, waves, enemy flight and fire, and shots: these go on while you're
        down, as the world doesn't wait."""
        w = self.theme
        self.travel += w.scroll
        top_row = (self.travel + H) // T
        if top_row not in self.waved:  # a new map row came into view
            self.waved.add(top_row)
            u = _unit(self.seed, np.array([top_row]), np.array([0]), SALT_WAVE)[0]
            if u < w.wave_chance and top_row > 6:
                kind = int(_unit(self.seed, np.array([top_row]), np.array([1]), SALT_KIND)[0] * 3)
                count = 1 + int(u * 10) % 3
                x0 = 8 + int(_unit(self.seed, np.array([top_row]), np.array([2]), SALT_X)[0] * 64)
                for i in range(count):
                    self.planes.append(Plane(float(x0 + 12 * i - 12 * (count // 2)), -8.0 - 10 * i,
                                             kind, float(i)))
        kept = []
        for p in self.planes:
            if p.kind == 0:
                p.y += 1.0
                p.x += np.sin((self.tick + 8 * p.phase) / 8.0)
            elif p.kind == 1:
                p.y += 1.5
                p.x += np.clip(self.x - p.x, -1, 1)
            else:
                p.y += 0.5 if p.y < 20 else 0.1
                if (self.tick + 11 * int(p.phase)) % 50 == 0 and not self.done:
                    self._aim(p.x + 3, p.y + 8)
            p.x = float(np.clip(p.x, -4, W - 4))
            if p.y < H + 8:
                kept.append(p)
        self.planes = kept
        for tx, ty, sy in self._turrets():
            if (self.tick + 7 * tx + 13 * ty) % 60 == 0 and 0 <= sy < H - 16:
                self._aim(tx * T + 3, sy + 3)
        self.enemy_shots = [[x + vx, y + vy, vx, vy] for x, y, vx, vy in self.enemy_shots
                            if -4 < x < W + 4 and -4 < y < H + 4]
        self._move_shots()

    def _aim(self, x: float, y: float) -> None:
        dx, dy = self.x + 4 - x, self.y + 4 - y
        n = max(np.hypot(dx, dy), 1e-6)
        v = self.theme.enemy_shot_speed
        self.enemy_shots.append([x, y, dx / n * v, dy / n * v])

    def _turrets(self) -> list[tuple[int, int, int]]:
        """(tile column, map row, screen row) of the turrets on screen, still standing.
        Asked several times a frame, so remembered until the map moves or one falls."""
        key = (self.travel, len(self.wrecked))
        if self._turret_key != key:
            self._turret_key, self._turret_list = key, self._find_turrets()
        return self._turret_list

    def _find_turrets(self) -> list[tuple[int, int, int]]:
        out = []
        for ty in range(self.travel // T, (self.travel + H) // T + 1):
            for tx in np.flatnonzero(self.row(ty)[1]):
                if (int(tx), ty) not in self.wrecked:
                    out.append((int(tx), ty, self.row_top(ty)))
        return out

    def _move_shots(self) -> None:
        w = self.theme
        kept = []
        for s in self.shots:
            s[0] += s[2]
            s[1] -= w.shot_speed
            hit = False
            for p in self.planes:
                if abs(p.x + 4 - s[0]) < 5 and abs(p.y + 4 - s[1]) < 5:
                    self.planes.remove(p)
                    self.blasts.append([int(p.x), int(p.y), 8])
                    self.tally += 1
                    hit = True
                    break
            if not hit:
                for tx, ty, sy in self._turrets():
                    if abs(tx * T + 4 - s[0]) < 5 and abs(sy + 4 - s[1]) < 5:
                        self.wrecked.add((tx, ty))
                        self.blasts.append([tx * T, sy, 8])
                        self.tally += 1
                        hit = True
                        break
            if not hit and s[1] > -4:
                kept.append(s)
        self.shots = kept

    # --- drawing --------------------------------------------------------------------

    def _draw(self, frame: np.ndarray) -> None:
        w = self.theme
        ty0 = self.travel // T
        rows = (H // T) + 2
        tys = np.arange(ty0, ty0 + rows)
        kinds = np.stack([self.row(int(ty))[0] for ty in tys])  # row 0 = bottom of the screen
        tiles = w.atlas[kinds[::-1]]  # top of the screen first
        image = tiles.transpose(0, 2, 1, 3).reshape(rows * T, COLS * T)
        top = self.row_top(int(tys[-1]))  # screen row where the top tile row starts
        frame[:] = image[-top: -top + H] if top < 0 else image[:H]
        for ty in tys:
            sy = self.row_top(int(ty))
            for tx in range(COLS):
                if (tx, int(ty)) in self.wrecked:
                    stamp(frame, w.wreck, tx * T, sy)
        for tx, _, sy in self._turrets():
            stamp(frame, w.turret, tx * T, sy)
        if w.cloud >= 0:  # a cloud layer drifting faster than the ground: depth
            cy = (self.travel * 2) % (H + 40) - 20
            for i, cx in enumerate((10, 50, 78)):
                yy = (cy + 23 * i) % (H + 20) - 10
                frame[max(yy, 0) : max(yy + 5, 0), cx : cx + 12] = w.cloud
        for p in self.planes:
            stamp(frame, w.enemies[p.kind], int(p.x), int(p.y))
        for s in self.shots:
            stamp(frame, w.shot, int(s[0]), int(s[1]))
        for s in self.enemy_shots:
            stamp(frame, w.enemy_shot, int(s[0]), int(s[1]))
        if self.player_visible:
            stamp(frame, w.ship, self.x, self.y)


class SkyBot:
    """Lines up under the nearest enemy and fires; slides away from anything coming
    at it; keeps to the lower part of the screen."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def act(self, g: SkyRaid) -> int:
        if g.done or g.dying:
            return C.key()
        targets = [(p.x, p.y) for p in g.planes if p.y < g.y] + [
            (tx * T, sy) for tx, _, sy in g._turrets() if sy < g.y]
        danger = [(s[0], s[1]) for s in g.enemy_shots] + [(p.x, p.y) for p in g.planes]
        dpad = C.NONE
        threat = [(x, y) for x, y in danger if abs(x + 2 - (g.x + 4)) < 9 and 0 < g.y - y < 24]
        if threat:
            x = threat[0][0]
            dpad = C.LEFT if x > g.x + 2 and g.x > 4 or g.x > W - 14 else C.RIGHT
        elif targets:
            tx = min(targets, key=lambda t: abs(t[0] - g.x) + 0.3 * (g.y - t[1]))[0]
            if tx > g.x + 2:
                dpad = C.RIGHT
            elif tx < g.x - 2:
                dpad = C.LEFT
        if dpad == C.NONE:
            dpad = C.DOWN if g.y < 40 else C.UP if g.y > 52 else C.NONE
        fire = bool(targets) or self.rng.random() < 0.2
        return C.key(dpad, a=fire and self.rng.random() < 0.1, b=fire)
