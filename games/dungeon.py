"""Dungeon: walk an endless grid of rooms, shooting what lives in them.

Seen from above. Each room fills the screen: 12 x 8 tiles of 8 px, walls round the
edge with a 2-tile doorway in some of them. Walk through a doorway and the next room
slides in (12 frames across, 8 up or down; keys are ignored meanwhile). The d-pad
walks and turns you; B shoots the way you face (on the press, up to 3 shots out); A
held keeps your facing while you walk (strafing). Monsters wake 30 frames after you
enter: wanderers roam, chasers come for you, shooters fire along rows and columns.
Touch one or its shot and you lose a life, coming back in the middle of the room. A
kill or a gem is a pixel on the tally; killed monsters and taken gems stay gone when
you come back.

Rooms are a pure function of (seed, room x, room y): which doorways are open (both
rooms agree, since a doorway belongs to the wall between them, and the row y = 0 is
always open east and west, so there is always somewhere new), the blocks inside (a
pattern mirrored across the room, never on the cross through its middle that joins
the doorways), the monsters and where they start, and a gem. Only kills and taken
gems are state. A world (`make_theme`) sets the look (walls, floor, blocks, the hero
recoloured from the explorer, three monsters) and the numbers: speeds, fire rates,
how crowded and how open.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from games import controller as C
from games import pixelart
from games import theme as K
from games.arcade import ArcadeGame, Hud
from games.explore import tiles
from games.explore.game import _unit
from games.palette import TRANSPARENT, Color, stamp

H, W, T = 64, 96, 8
COLS, ROWS = W // T, H // T
SALT_EW, SALT_NS, SALT_LAYOUT, SALT_BLOCK, SALT_N, SALT_SPOT, SALT_KIND, SALT_GEM = range(90, 98)
WANDERER, CHASER, SHOOTER = range(3)
FACING = {C.UP: "up", C.DOWN: "down", C.LEFT: "left", C.RIGHT: "right"}
STEP = {C.UP: (0, -1), C.DOWN: (0, 1), C.LEFT: (-1, 0), C.RIGHT: (1, 0)}
WAKE = 30  # frames after entering a room before monsters move
CENTRE = (5 * T + 4 - 4, 3 * T + 4)  # where you come back: the middle of the cross


@dataclass
class World:
    wall: np.ndarray  # 8 x 8 textures
    floor: np.ndarray
    block: np.ndarray
    door: int  # the doorway's sill
    hero: dict[str, np.ndarray]  # facing -> 8 x 8
    monsters: list[list[np.ndarray]]  # kind -> two frames
    gem: np.ndarray
    shot: int
    enemy_shot: int
    speed: float
    monster_speed: float
    shot_speed: float
    fire_every: int
    most_monsters: int
    door_chance: float
    blocks: float
    gem_chance: float
    hud: Hud


def _recolour(spr: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    out = spr.copy()
    for a, b in mapping.items():
        out[spr == a] = b
    return out


class Dungeon(ArcadeGame):
    name = "dungeon"

    def make_theme(self, rng: np.random.Generator) -> World:
        r = K.roles(rng)
        # Built things, not landscape: floors of stone, earth or sand (never grass or
        # water), walls of stone or earth, blocks of stone or wood.
        floor_c = K.pick(rng, [], 0, among=[5, 6, 12, 11, 10])
        floor2 = K.near(rng, floor_c, 20, 90)
        wall_c = K.pick(rng, [floor_c, floor2], 90, among=[11, 10, 12, 6, 0])
        wall = K.calm(rng, wall_c, K.near(rng, wall_c, 20, 90), stone=True)
        block_c = K.pick(rng, [floor_c, floor2, wall_c], 70,
                         among=[10, 11, 12, 6])
        block = K.tile(rng, str(rng.choice(["bricks", "plain", "plain"])), block_c,
                       K.near(rng, block_c, 20, 90), density=0.5)
        block[7] = block[:, 7] = K.near(rng, block_c, 30, 110)  # a shadow edge: reads as raised
        scene = [floor_c, floor2, wall_c, block_c]
        hero_c = K.pick(rng, scene, 80, among=K.HEROES)
        hero = {f: _recolour(s, {Color.RED: hero_c, Color.TRUNK: r["hero2"], Color.SAND: r["skin"],
                                 Color.NAVY: K.pick(rng, [hero_c], 60, among=[1, 2, 0, 10, 3])})
                for f, s in tiles.EXPLORER.items()}
        monsters, used = [], scene + [hero_c]
        for kind in range(3):
            c = K.pick(rng, used, 70, among=K.ENEMIES + [5, 12, 4], avoid=[hero_c])
            used.append(c)
            monsters.append(pixelart.make("crawler", rng, c, K.near(rng, c, 30, 110),
                                          eye=K.pick(rng, [c], 90, among=[15, 14, 0]),
                                          outline=None, design=kind))
        gem_c = K.pick(rng, scene, 80, among=[14, 4, 15, 13], avoid=used[len(scene):])
        gem = np.full((6, 6), TRANSPARENT, np.uint8)
        gem[1:5, 1:5] = gem_c
        gem[0, 2:4] = gem[5, 2:4] = gem[2:4, 0] = gem[2:4, 5] = gem_c
        gem[1:3, 1:3] = K.pick(rng, [gem_c], 60, among=[15, 14, 4, 12])
        shot = K.pick(rng, scene, 100, among=K.SHOTS)
        return World(
            # The floor is most of the screen: half the usual detail keeps it calm.
            wall=wall, floor=K.tile(rng, str(rng.choice(K.CALM)), floor_c, floor2, density=0.5),
            block=block,
            door=K.near(rng, floor_c, 20, 70), hero=hero, monsters=monsters, gem=gem, shot=shot,
            enemy_shot=K.pick(rng, scene + [shot], 80, among=K.SHOTS + [12], avoid=[shot]),
            speed=float(rng.uniform(1.0, 1.6)), monster_speed=float(rng.uniform(0.35, 0.7)),
            shot_speed=float(rng.uniform(2.5, 4.0)),
            fire_every=int(rng.integers(45, 90)), most_monsters=int(rng.integers(2, 6)),
            door_chance=float(rng.uniform(0.55, 0.85)), blocks=float(rng.uniform(0.1, 0.35)),
            gem_chance=float(rng.uniform(0.3, 0.6)), hud=Hud(rng, {**r, "sky": wall_c}))

    def classic_theme(self) -> World:
        """Grey stone walls, an earth floor, stone blocks; the explorer in blue; a green
        slime, a red bat and a dark blue caster; light blue gems."""
        rng = np.random.default_rng(0)
        block = K.tile(rng, "plain", 12, 11)
        block[7] = block[:, 7] = 11
        hero = {f: _recolour(s, {Color.RED: 3}) for f, s in tiles.EXPLORER.items()}
        gem = np.full((6, 6), TRANSPARENT, np.uint8)
        gem[1:5, 1:5] = 4
        gem[0, 2:4] = gem[5, 2:4] = gem[2:4, 0] = gem[2:4, 5] = 4
        gem[1:3, 1:3] = 15
        monsters = [pixelart.make("crawler", rng, c, c2, eye=e, outline=None, design=i)
                    for i, (c, c2, e) in enumerate(((7, 8, 0), (13, 0, 14), (1, 2, 14)))]
        return World(
            wall=K.tile(rng, "bricks", 11, 0), floor=K.tile(rng, "plain", 6, 5, density=0.5),
            block=block, door=5, hero=hero, monsters=monsters, gem=gem, shot=15, enemy_shot=13,
            speed=1.3, monster_speed=0.5, shot_speed=3.0, fire_every=60,
            most_monsters=4, door_chance=0.7, blocks=0.22, gem_chance=0.45, hud=Hud.classic())

    # --- the rooms ------------------------------------------------------------------

    def _u(self, rx: int, ry: int, salt: int) -> float:
        return float(_unit(self.seed, np.array([rx]), np.array([ry]), salt)[0])

    def doors(self, rx: int, ry: int) -> dict[int, bool]:
        """Which walls of room (rx, ry) have a doorway: d-pad direction -> open."""
        def ew(x, y):  # the wall between (x, y) and (x + 1, y)
            return y == 0 or self._u(x, y, SALT_EW) < self.theme.door_chance

        def ns(x, y):  # the wall between (x, y) and (x, y + 1)
            return self._u(x, y, SALT_NS) < self.theme.door_chance

        return {C.RIGHT: ew(rx, ry), C.LEFT: ew(rx - 1, ry), C.DOWN: ns(rx, ry),
                C.UP: ns(rx, ry - 1)}

    def room(self, rx: int, ry: int) -> dict:
        """Room (rx, ry): its `solid` tiles (8 x 12), `doors`, monster starts
        [(index, kind, x, y)] and gem (x, y) or None. Cached."""
        key = (rx, ry)
        if key not in self._rooms:
            if len(self._rooms) > 200:
                self._rooms.clear()
                self._backgrounds.clear()
            self._rooms[key] = self._room(rx, ry)
        return self._rooms[key]

    def _room(self, rx: int, ry: int) -> dict:
        w = self.theme
        doors = self.doors(rx, ry)
        solid = np.zeros((ROWS, COLS), bool)
        solid[[0, -1]] = True
        solid[:, [0, -1]] = True
        if doors[C.LEFT]:
            solid[3:5, 0] = False
        if doors[C.RIGHT]:
            solid[3:5, -1] = False
        if doors[C.UP]:
            solid[0, 5:7] = False
        if doors[C.DOWN]:
            solid[-1, 5:7] = False
        # Blocks: a pattern in one quarter, mirrored. Rows 3-4 and columns 5-6 (the
        # cross joining the doorways) stay clear.
        mirror_rows = self._u(rx, ry, SALT_LAYOUT) < 0.6
        density = w.blocks * 2 * self._u(rx, ry, SALT_LAYOUT + 100)
        for row in (1, 2):
            for col in (1, 2, 3, 4):
                top = self._u(rx * 16 + col, ry * 16 + row, SALT_BLOCK) < density
                # Mirrored top to bottom too, or the bottom half from its own draw.
                bottom = top if mirror_rows else \
                    self._u(rx * 16 + col, ry * 16 + row, SALT_BLOCK + 1) < density
                for rr, on in ((row, top), (7 - row, bottom)):
                    if on:
                        solid[rr, col] = solid[rr, 11 - col] = True
        # Where you can walk from the middle; monsters and gems go only there, away
        # from the doorways.
        reach = np.zeros_like(solid)
        todo = deque([(3, 5)])
        reach[3, 5] = True
        while todo:
            y, x = todo.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                inside = 0 < ny < ROWS - 1 and 0 < nx < COLS - 1
                if inside and not solid[ny, nx] and not reach[ny, nx]:
                    reach[ny, nx] = True
                    todo.append((ny, nx))
        def from_doors(y, x):  # tiles from the nearest doorway, roughly
            return min(abs(y - 3.5) + min(x, 11 - x), min(y, 7 - y) + abs(x - 5.5))

        spots = [(y, x) for y in range(1, ROWS - 1) for x in range(1, COLS - 1)
                 if reach[y, x] and from_doors(y, x) > 3]
        start = rx == 0 and ry == 0
        n = 0 if start else int(self._u(rx, ry, SALT_N) * (w.most_monsters + 1))
        monsters = []
        for i in range(min(n, len(spots))):
            y, x = spots[int(self._u(rx * 8 + i, ry, SALT_SPOT) * len(spots))]
            kind = int(self._u(rx * 8 + i, ry, SALT_KIND) * 3)
            monsters.append((i, kind, float(x * T), float(y * T)))
        gem = None
        if spots and self._u(rx, ry, SALT_GEM) < w.gem_chance:
            y, x = spots[int(self._u(rx, ry, SALT_GEM + 100) * len(spots))]
            gem = (x * T + 1, y * T + 1)
        return {"solid": solid, "doors": doors, "monsters": monsters, "gem": gem}

    def background(self, rx: int, ry: int) -> np.ndarray:
        """The room's 64 x 96 picture without anyone in it. Cached."""
        key = (rx, ry)
        if key not in self._backgrounds:
            w = self.theme
            solid = self.room(rx, ry)["solid"]
            y, x = np.mgrid[0:H, 0:W]
            img = w.floor[y % T, x % T].copy()
            edge = np.zeros((ROWS, COLS), bool)
            edge[[0, -1]] = edge[:, [0, -1]] = True
            walls = np.repeat(np.repeat(solid & edge, T, 0), T, 1)
            blocks = np.repeat(np.repeat(solid & ~edge, T, 0), T, 1)
            img[walls] = w.wall[y % T, x % T][walls]
            img[blocks] = w.block[y % T, x % T][blocks]
            gaps = np.repeat(np.repeat(edge & ~solid, T, 0), T, 1)
            img[gaps & ((x < T) | (x >= W - T)) & ((y == 3 * T) | (y == 5 * T - 1))] = w.door
            img[gaps & ((y < T) | (y >= H - T)) & ((x == 5 * T) | (x == 7 * T - 1))] = w.door
            self._backgrounds[key] = img
        return self._backgrounds[key]

    def blocked(self, x: float, y: float) -> bool:
        """Would an 8 x 8 figure at (x, y) touch a wall or block? Its feet-and-body box
        is the middle 6 x 6, so doorways and the cross are easy to walk."""
        solid = self.room(self.rx, self.ry)["solid"]
        x0, y0 = int(np.floor(x + 1)), int(np.floor(y + 1))
        x1, y1 = int(np.floor(x + 6.99)), int(np.floor(y + 6.99))
        for ty in {y0 // T, y1 // T}:
            for tx in {x0 // T, x1 // T}:
                if 0 <= ty < ROWS and 0 <= tx < COLS and solid[ty, tx]:
                    return True
        return False

    # --- rules ----------------------------------------------------------------------

    def _start(self) -> None:
        self._rooms: dict = {}
        self._backgrounds: dict = {}
        self.rx = self.ry = 0
        self.x, self.y = float(CENTRE[0]), float(CENTRE[1])
        self.facing = C.DOWN
        self.killed: set[tuple[int, int, int]] = set()
        self.taken: set[tuple[int, int]] = set()
        self.slide = 0  # frames of the room change left
        self.slide_from = (0, 0)  # the room we came from, and how it moves off
        self.slide_dir = C.NONE
        self.visited = {(0, 0)}
        self._enter()

    def _enter(self) -> None:
        """Wake the current room: its monsters that are still alive, at their starts."""
        spec = self.room(self.rx, self.ry)
        self.monsters = [[i, kind, x, y, int(self.rng.integers(1, 5)), 0]
                         for i, kind, x, y in spec["monsters"]
                         if (self.rx, self.ry, i) not in self.killed]
        self.shots: list[list[float]] = []
        self.enemy_shots: list[list[float]] = []
        self.awake_in = WAKE

    def _respawn(self) -> None:
        self.x, self.y = float(CENTRE[0]), float(CENTRE[1])
        self._enter()

    def _update(self, key: int) -> None:
        w = self.theme
        if self.slide:
            return
        d, a, b = C.parts(key)
        if d != C.NONE:
            if not a:
                self.facing = d
            dx, dy = STEP[d]
            nx, ny = self.x + dx * w.speed, self.y + dy * w.speed
            if not self.blocked(nx, ny):
                self.x, self.y = nx, ny
            else:  # slide along a wall into a doorway or gap: snap toward the tile line
                if dx and not self.blocked(nx, round(self.y / T) * T):
                    self.y += np.clip(round(self.y / T) * T - self.y, -1, 1)
                elif dy and not self.blocked(round(self.x / T) * T, ny):
                    self.x += np.clip(round(self.x / T) * T - self.x, -1, 1)
        if self.pressed(key, lambda d, a, b: b) and len(self.shots) < 3:
            dx, dy = STEP[self.facing]
            self.shots.append([self.x + 4 + 4 * dx, self.y + 4 + 4 * dy,
                               dx * w.shot_speed, dy * w.shot_speed])
        spec = self.room(self.rx, self.ry)
        gem = spec["gem"]
        if gem and (self.rx, self.ry) not in self.taken and \
                abs(gem[0] + 3 - self.x - 4) < 6 and abs(gem[1] + 3 - self.y - 4) < 6:
            self.taken.add((self.rx, self.ry))
            self.tally += 1
        if not self.invulnerable:
            for m in self.monsters:
                if abs(m[2] - self.x) < 6 and abs(m[3] - self.y) < 6:
                    self.die(int(self.x), int(self.y))
                    return
            for s in self.enemy_shots:
                if self.x + 1 <= s[0] <= self.x + 7 and self.y + 1 <= s[1] <= self.y + 7:
                    self.die(int(self.x), int(self.y))
                    return
        self._leave()

    def _leave(self) -> None:
        """Through a doorway: the next room slides in."""
        d = (C.RIGHT if self.x > W - 6 else C.LEFT if self.x < -2 else
             C.DOWN if self.y > H - 6 else C.UP if self.y < -2 else C.NONE)
        if d == C.NONE:
            return
        dx, dy = STEP[d]
        self.slide_from = (self.rx, self.ry)
        self.rx, self.ry = self.rx + dx, self.ry + dy
        self.x -= dx * W
        self.y -= dy * H
        self.slide = 12 if dx else 8
        self.slide_dir = d
        self.visited.add((self.rx, self.ry))
        self._enter()

    def _world_tick(self) -> None:
        if self.slide:
            self.slide -= 1
            if not self.slide:  # step clear of the doorway
                dx, dy = STEP[self.slide_dir]
                self.x += 4 * dx if dx else 0
                self.y += 4 * dy if dy else 0
            return
        kept = []
        for s in self.shots:
            s[0] += s[2]
            s[1] += s[3]
            hit = next((m for m in self.monsters
                        if m[2] - 1 <= s[0] <= m[2] + 8 and m[3] - 1 <= s[1] <= m[3] + 8), None)
            if hit is not None:
                self.monsters.remove(hit)
                self.killed.add((self.rx, self.ry, hit[0]))
                self.tally += 1
                self.blasts.append([int(hit[2]), int(hit[3]), 8])
            elif 0 <= s[0] < W and 0 <= s[1] < H and not self._solid_at(s[0], s[1]):
                kept.append(s)
        self.shots = kept
        self.enemy_shots = [[x + vx, y + vy, vx, vy] for x, y, vx, vy in self.enemy_shots
                            if 0 <= x + vx < W and 0 <= y + vy < H
                            and not self._solid_at(x + vx, y + vy)]
        if self.awake_in:
            self.awake_in -= 1
            return
        for m in self.monsters:
            self._move(m)

    def _solid_at(self, x: float, y: float) -> bool:
        return bool(self.room(self.rx, self.ry)["solid"][int(y) // T, int(x) // T])

    def _move(self, m: list) -> None:
        """One frame of a monster: [index, kind, x, y, heading, timer]."""
        w = self.theme
        _, kind, x, y, heading, timer = m
        alive = not self.dying and not self.done
        if kind == CHASER and alive:
            dx, dy = self.x - x, self.y - y
            first = (C.RIGHT if dx > 0 else C.LEFT) if abs(dx) > abs(dy) else \
                (C.DOWN if dy > 0 else C.UP)
            second = (C.DOWN if dy > 0 else C.UP) if abs(dx) > abs(dy) else \
                (C.RIGHT if dx > 0 else C.LEFT)
            heading = first if not self._monster_blocked(x, y, first) else second
            speed = 1.2 * w.monster_speed
        else:
            if self.rng.random() < 0.02 or self._monster_blocked(x, y, heading):
                heading = int(self.rng.integers(1, 5))
            speed = w.monster_speed * (0.6 if kind == SHOOTER else 1.0)
        if not self._monster_blocked(x, y, heading, speed):
            sx, sy = STEP[heading]
            m[2], m[3] = x + sx * speed, y + sy * speed
        m[4] = heading
        m[5] = timer + 1
        if kind == SHOOTER and alive and m[5] % w.fire_every == 0:
            dx, dy = self.x - m[2], self.y - m[3]
            sx, sy = (np.sign(dx), 0) if abs(dx) > abs(dy) else (0, np.sign(dy))
            v = 0.5 * w.shot_speed
            self.enemy_shots.append([m[2] + 4 + 4 * sx, m[3] + 4 + 4 * sy, sx * v, sy * v])

    def _monster_blocked(self, x: float, y: float, heading: int, speed: float = 1.0) -> bool:
        sx, sy = STEP[heading]
        nx, ny = x + sx * speed, y + sy * speed
        # Monsters keep out of doorways: the whole 8 x 8 stays inside the room.
        return not (T <= nx <= W - 2 * T and T <= ny <= H - 2 * T) or self.blocked(nx, ny)

    # --- drawing --------------------------------------------------------------------

    def _draw(self, frame: np.ndarray) -> None:
        w = self.theme
        ox = oy = 0
        if self.slide:
            dx, dy = STEP[self.slide_dir]
            total = 12 if dx else 8
            k = self.slide / total  # 1 -> 0: how far the new room still has to come
            ox, oy = int(round(dx * W * k)), int(round(dy * H * k))
            old = self.background(*self.slide_from)
            frame[:] = 0
            _paste(frame, old, ox - dx * W, oy - dy * H)
            _paste(frame, self.background(self.rx, self.ry), ox, oy)
        else:
            frame[:] = self.background(self.rx, self.ry)
        gem = self.room(self.rx, self.ry)["gem"]
        if gem and (self.rx, self.ry) not in self.taken:
            stamp(frame, w.gem, gem[0] + ox, gem[1] + oy)
        step = (self.tick // 8) % 2
        for _, kind, x, y, _, _ in self.monsters:
            spr = w.monsters[kind][0 if self.awake_in else step]
            stamp(frame, spr, int(round(x)) + ox, int(round(y)) + oy)
        for s in self.shots:
            frame[int(s[1]), int(s[0])] = w.shot
            frame[int(s[1] - np.sign(s[3])) % H, int(s[0] - np.sign(s[2])) % W] = w.shot
        for x, y, _, _ in self.enemy_shots:
            frame[int(y) : int(y) + 2, int(x) : int(x) + 2] = w.enemy_shot
        if self.player_visible:
            stamp(frame, w.hero[FACING[self.facing]], int(round(self.x)) + ox,
                  int(round(self.y)) + oy)


def _paste(frame: np.ndarray, img: np.ndarray, x: int, y: int) -> None:
    """Copy `img` (frame-sized) with its top-left at (x, y), clipped."""
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + W, W), min(y + H, H)
    if x0 < x1 and y0 < y1:
        frame[y0:y1, x0:x1] = img[y0 - y : y1 - y, x0 - x : x1 - x]


class DungeonBot:
    """Shoots a monster it lines up with, lines up with the nearest one otherwise
    (backing off when one is close), and when the room is clear -- or it has spent
    long enough there -- walks to a doorway, preferring rooms it hasn't seen."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.room, self.since, self.exit = None, 0, None
        self.trigger = C.Trigger()

    def act(self, g: Dungeon) -> int:
        d, a, b = C.parts(self._act(g))
        return C.key(d, a, self.trigger(b, g.tick))

    def _act(self, g: Dungeon) -> int:
        if g.done or g.dying or g.slide:
            return C.key()
        if self.room != (g.rx, g.ry):
            self.room, self.since, self.exit = (g.rx, g.ry), 0, None
        self.since += 1
        px, py = g.x + 4, g.y + 4
        threats = [(m[2] + 4, m[3] + 4) for m in g.monsters]
        for mx, my in threats if self.since < 900 else ():  # lined up, clear line: fire
            if abs(my - py) < 3 and abs(mx - px) < 70 and self._clear(g, px, py, mx, py):
                d = C.RIGHT if mx > px else C.LEFT
                return C.key(d if g.facing != d else C.NONE, b=True)
            if abs(mx - px) < 3 and abs(my - py) < 50 and self._clear(g, px, py, px, my):
                d = C.DOWN if my > py else C.UP
                return C.key(d if g.facing != d else C.NONE, b=True)
        if threats and self.since < 400:
            mx, my = min(threats, key=lambda t: abs(t[0] - px) + abs(t[1] - py))
            if abs(mx - px) + abs(my - py) < 14:  # too close: back off
                d = (C.LEFT if mx > px else C.RIGHT) if abs(mx - px) > abs(my - py) else \
                    (C.UP if my > py else C.DOWN)
                return C.key(d, a=True)
            # Line up on the nearer axis, keeping the facing for the shot.
            if abs(my - py) < abs(mx - px):
                d = C.DOWN if my > py else C.UP
            else:
                d = C.RIGHT if mx > px else C.LEFT
            return C.key(self._walkable(g, d), a=self.rng.random() < 0.5)
        return C.key(self._to_exit(g), b=self.rng.random() < 0.05)

    @staticmethod
    def _clear(g: Dungeon, x0: float, y0: float, x1: float, y1: float) -> bool:
        """No wall or block on the straight line between two points."""
        n = int(max(abs(x1 - x0), abs(y1 - y0)) // 4) + 1
        return not any(g._solid_at(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n)
                       for i in range(n + 1))

    def _walkable(self, g: Dungeon, d: int) -> int:
        dx, dy = STEP[d]
        if not g.blocked(g.x + dx * g.theme.speed, g.y + dy * g.theme.speed):
            return d
        return self._to_exit(g)

    def _to_exit(self, g: Dungeon) -> int:
        spec = g.room(g.rx, g.ry)
        if self.exit is None:
            open_ = [d for d, o in spec["doors"].items() if o]
            new = [d for d in open_ if (g.rx + STEP[d][0], g.ry + STEP[d][1]) not in g.visited]
            pool = new or open_
            self.exit = pool[int(self.rng.integers(len(pool)))]
        target = {C.RIGHT: (3, 11), C.LEFT: (3, 0), C.DOWN: (7, 5), C.UP: (0, 5)}[self.exit]
        solid = spec["solid"]
        here = (int((g.y + 4) // T), int((g.x + 4) // T))
        # Breadth-first over tiles back from the doorway, then step to a neighbour
        # nearer to it, aligning to the tile first.
        dist = {target: 0}
        todo = deque([target])
        while todo:
            y, x = todo.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (y + dy, x + dx)
                if 0 <= n[0] < ROWS and 0 <= n[1] < COLS and not solid[n] and n not in dist:
                    dist[n] = dist[(y, x)] + 1
                    todo.append(n)
        if here == target or here not in dist:
            return self.exit
        best = min(((y, x) for y, x in ((here[0] + 1, here[1]), (here[0] - 1, here[1]),
                                        (here[0], here[1] + 1), (here[0], here[1] - 1))
                    if (y, x) in dist), key=lambda n: dist[n])
        ty, tx = best[0] * T, best[1] * T
        if best[0] != here[0]:  # moving vertically: centre on the column first
            if abs(g.x - tx) > 1:
                return C.RIGHT if tx > g.x else C.LEFT
            return C.DOWN if ty > g.y else C.UP
        if abs(g.y - ty) > 1:
            return C.DOWN if ty > g.y else C.UP
        return C.RIGHT if tx > g.x else C.LEFT
