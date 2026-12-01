"""A side-scrolling run-and-gun on an endless level, as a headless engine of 16-colour
frames.

You run left or right, jump, and shoot. Soldiers run at you and bunkers fire along
the ground; one touch or one shot costs a life, and so does falling into the water
in a pit. Three lives, then GAME OVER and the frame freezes. The camera keeps you a
little left of centre and follows you both ways.

    game = GunnerGame(seed=0)
    frame = game.reset()                          # (64, 96) uint8 palette indices
    frame = game.step(action(RIGHT, jump=True))   # one of 12 key combinations

The level is endless and never stored: a column's ground height, pits, ledges,
bushes and where soldiers and bunkers stand are pure functions of (seed, column),
like the explorer's map. It runs through zones of 48 columns (four screens), each one
of four biomes -- jungle, desert, snow and fortress -- with its own ground, sky,
backdrop, decoration and pits, and its own mix of hills, pits, ledges and enemies.
Walk away and come back and the ground is the same; what changed is only what you
changed -- the soldiers already sent, the bunkers already shot -- which the engine
keeps as state.

Everything that matters is drawn: lives top left, a tally of kills top right (one
pixel each), GAME OVER on the frozen last frame. What isn't: how long you have left
blinking after a respawn, and when a bunker fires next.

Jump and fire act on the frame their button goes down (`buttons_on_press`): a press
jumps if you are on the ground and fires if fewer than three shots are out; holding
the button does nothing more. So whether a key does anything follows from the screen
and the keys before it, never from a hidden timer. The first version fired again
every `shot_cooldown` frames while B was held and hopped again on landing while
jump was held: 4 in 5 recorded B presses did nothing for a reason the frame doesn't
show (FINDINGS 36).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from games import bitmap
from games.explore.game import _unit, _value_noise
from games.gunner import sprites as S
from games.palette import TRANSPARENT, Color, stamp

# --- keys: 3 ways to move x jump or not x shoot or not = 12 actions ----------------

NONE, LEFT, RIGHT = 0, 1, 2
NUM_ACTIONS = 12


def action(move: int = NONE, jump: bool = False, shoot: bool = False) -> int:
    """The action index for a key combination: move * 4 + jump * 2 + shoot."""
    return move * 4 + int(jump) * 2 + int(shoot)


def parts(a: int) -> tuple[int, bool, bool]:
    """(move, jump, shoot) of an action index."""
    a = int(a)
    if not 0 <= a < NUM_ACTIONS:
        raise ValueError(f"action must be 0..{NUM_ACTIONS - 1}, got {a}")
    return a // 4, bool(a & 2), bool(a & 1)


ACTION_NAMES = tuple(
    ("" if m == NONE else "L" if m == LEFT else "R") + ("J" if j else "") + ("S" if s else "")
    or "NOOP"
    for m, j, s in (parts(a) for a in range(NUM_ACTIONS))
)


@dataclass(frozen=True)
class GunnerConfig:
    height: int = 64
    width: int = 96
    tile: int = 8
    screen_x: int = 36  # the camera keeps your left edge this far from the screen's

    run_speed: int = 2  # pixels a frame
    gravity: float = 0.35
    jump_speed: float = 3.9  # a jump peaks ~21 px up: two tiles, onto a ledge
    max_fall: float = 4.0
    bullet_speed: int = 4
    shot_cooldown: int = 6  # frames between shots; only when buttons_on_press is off
    buttons_on_press: bool = True  # jump and fire on the press, not while held
    max_bullets: int = 3
    lives: int = 3
    dying_frames: int = 16
    invulnerable_frames: int = 45  # after a respawn; you blink meanwhile

    soldier_speed: int = 1
    turret_period: int = 48  # frames between a bunker's shots
    turret_range: int = 80  # it fires when you are this close, sideways
    turret_hits: int = 2
    enemy_bullet_speed: int = 2
    blast_frames: int = 8

    # The level, in stretches of `segment` columns of one height (1-3 tiles), in zones
    # of `zone` columns of one look (the world's theme: how it looks, and how often
    # pits, ledges and enemies come).
    # A pit is 2 columns inside one segment, so both banks are the same height and
    # every pit can be jumped; a ledge is one-way, two tiles up.
    segment: int = 4
    zone: int = 48
    level_scale: float = 2.5  # segments between the noise's lattice points
    safe: int = 8  # columns either side of the start without pits or enemies


class Biome:
    """How one kind of zone looks and plays. Chances are per segment (pits, ledges) or
    per column (soldiers, bunkers, decoration); `hills` is how many ground heights it
    uses, from 1 tile up."""

    def __init__(self, name, sky, far, stars, ridge, top, body, ledge, decor, pit,
                 pit_fill, hills, pit_chance, ledge_chance, soldier_chance, turret_chance,
                 decor_chance):
        self.__dict__.update(locals())
        del self.__dict__["self"]


CLASSIC_BIOMES = (
    Biome("jungle", Color.NAVY, Color.DEEP, True, "hills", S.GROUND_TOP, S.GROUND, S.LEDGE,
          S.BUSH, S.WATER_TOP, Color.DEEP, 3, 0.15, 0.2, 0.07, 0.05, 0.25),
    Biome("desert", Color.DEEP, Color.SAND_DARK, False, "dunes", S.SAND_TOP, S.SAND_BODY,
          S.PLANK, S.CACTUS, S.CHASM, Color.INK, 2, 0.1, 0.12, 0.09, 0.03, 0.15),
    Biome("snow", Color.INK, Color.ROCK, True, "peaks", S.SNOW_TOP, S.SNOW_BODY, S.ICE,
          S.PINE, S.ICY_WATER, Color.WATER, 3, 0.2, 0.25, 0.05, 0.05, 0.3),
    Biome("fortress", Color.INK, Color.NAVY, False, "walls", S.STONE_TOP, S.STONE_BODY,
          S.STONE_LEDGE, S.TORCH, S.FIRE, Color.RED, 3, 0.12, 0.35, 0.06, 0.1, 0.2),
)


THEMES = ("random", "styles", "styles-heldout", "classic", *(b.name for b in CLASSIC_BIOMES))
NO_GROUND = 10_000  # ground top of a pit column: nothing to stand on
WINDOW = 256  # columns of level kept as arrays around you; see _level
STAR_WINDOW = 512

# Salts for the level's hashes.
(SALT_LEVEL, SALT_PIT, SALT_BIOME, SALT_LEDGE, SALT_SOLDIER, SALT_TURRET, SALT_BUSH,
 SALT_PHASE, SALT_STAR, SALT_STAR_Y, SALT_RIDGE) = range(20, 31)
_CLASSIC_TABLE = {k: np.array([getattr(b, k) for b in CLASSIC_BIOMES]) for k in (
    "hills", "pit_chance", "ledge_chance", "soldier_chance", "turret_chance", "decor_chance")}


def level(seed: int, columns, config: GunnerConfig = GunnerConfig(),
          table: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """The level at `columns` (world tile indices), the same every time: its biome
    (an index into the theme's looks; `table` holds each look's mix, as
    GunnerTheme.table() gives it, by default the classic four biomes), ground height in
    tiles (0 in a pit), ledge top in pixels
    (-1 for none), flags for a soldier, a bunker and a decoration, and each bunker's
    firing phase."""
    c = config
    col = np.asarray(columns, np.int64)
    seg = np.floor_divide(col, c.segment)
    zero = np.zeros_like(seg)
    zone = np.floor_divide(col, c.zone)
    table = _CLASSIC_TABLE if table is None else table
    looks = len(table["hills"])
    biome = np.minimum((_unit(seed, zone, zero, SALT_BIOME) * looks).astype(np.int64), looks - 1)
    t = {k: v[biome] for k, v in table.items()}
    noise = _value_noise(seed, seg.astype(np.float64), zero.astype(np.float64), c.level_scale,
                         SALT_LEVEL)
    seg_height = np.clip(1 + np.floor(t["hills"] * noise), 1, 3).astype(np.int64)
    safe = np.abs(col) <= c.safe
    safe_seg = np.abs(seg) <= (c.safe // c.segment) + 1

    pit = (_unit(seed, seg, zero, SALT_PIT) < t["pit_chance"]) & ~safe_seg
    offset = col - seg * c.segment
    in_pit = pit & (offset >= 1) & (offset < 3)
    height = np.where(in_pit, 0, seg_height)

    ledge = _unit(seed, seg, zero, SALT_LEDGE) < t["ledge_chance"]
    ledge_top = np.where(ledge, c.height - c.tile * (seg_height + 2), -1)

    open_ground = (height > 0) & ~safe
    soldier = open_ground & (_unit(seed, col, zero, SALT_SOLDIER) < t["soldier_chance"])
    turret = open_ground & ~soldier & (_unit(seed, col, zero, SALT_TURRET) < t["turret_chance"])
    decor = (height > 0) & ~turret & (_unit(seed, col, zero, SALT_BUSH) < t["decor_chance"])
    phase = (_unit(seed, col, zero, SALT_PHASE) * c.turret_period).astype(np.int64)
    return {"biome": biome, "height": height, "ledge_top": ledge_top, "soldier": soldier,
            "turret": turret, "decor": decor, "phase": phase}


def shows_game_over(frame: np.ndarray) -> bool:
    """True if a frame shows the GAME OVER banner: a dark box with white text in
    the middle. For frames a model drew, so it reads pixels, not game state."""
    box = frame[22:38, 12:84]
    return (box == Color.INK).mean() > 0.6 and (box == Color.WHITE).sum() > 60


def _mask(sprite: np.ndarray) -> np.ndarray:
    return sprite != TRANSPARENT


@dataclass
class Soldier:
    x: int
    y: float
    direction: int  # -1 left, +1 right
    vy: float = 0.0


class GunnerGame:
    def __init__(self, seed: int | None = None, config: GunnerConfig | None = None,
                 theme: str = "random") -> None:
        """`theme`: "random" -- each level its own look and physics, drawn from its seed
        (games/gunner/theme.py) -- "styles", one art style per level with the jungle's
        physics and layout (only the drawing changes) -- "classic", the hand-made four
        biomes, or one of them
        alone ("jungle", "desert", "snow", "fortress"): the classic cast and physics,
        and every zone that biome."""
        if theme not in THEMES:
            raise ValueError(f"theme must be one of {THEMES}, got {theme!r}")
        self.base_config = config or GunnerConfig()
        self.theme_mode = theme
        self.reset(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        """A fresh game: a new level if `seed` is given, else the same one again."""
        from dataclasses import replace

        from games.gunner.theme import classic_theme, gunner_theme, style_theme

        if seed is not None or not hasattr(self, "seed"):
            self.seed = int(np.random.default_rng(seed).integers(2**31))
            mode = self.theme_mode
            self.theme = (gunner_theme(self.seed) if mode == "random"
                          else style_theme(self.seed) if mode == "styles"
                          else style_theme(self.seed, held_out=True) if mode == "styles-heldout"
                          else classic_theme() if mode == "classic"
                          else classic_theme(only=(mode,)))
            self._art = _Art(self.theme)
        self.config = replace(self.base_config, **self.theme.physics)
        self._table = self.theme.table()
        c = self.config
        self._lo = None
        self._layers: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
        self.tick = 0
        self.done = False
        self.lives = c.lives
        self.kills = 0
        self.x = 2 * c.tile
        self.y = float(self.ground_top_under(self.x) - 10)
        self.vy = 0.0
        self.on_ground = True
        self.facing = 1
        self.running = False
        self.cooldown = 0
        self.jump_held = False  # the last key's buttons: a press is one that wasn't held
        self.shoot_held = False
        self.fired = False  # a shot left the gun this frame (for the benchmark's readers)
        self.dying = 0
        self.invulnerable = 0
        self.safe = (self.x, self.y)  # where you last stood: where you come back
        self.bullets: list[list[int]] = []  # [x, y, direction]
        self.enemy_bullets: list[list[int]] = []
        self.soldiers: list[Soldier] = []
        self.sent: set[int] = set()  # columns whose soldier has come out already
        self.turret_hits: dict[int, int] = {}
        self.blasts: list[list[int]] = []  # [x, y, frames left]
        self._frame = None
        return self.render()

    def release_buttons(self) -> None:
        """Forget the buttons held, so the next one held counts as a press. Recording a
        clip does this: the model never saw the keys of the unrecorded lead-in."""
        self.jump_held = self.shoot_held = False

    def clone(self) -> GunnerGame:
        """An independent copy of the game; the theme (read-only) is shared."""
        return copy.deepcopy(self, {id(self.theme): self.theme, id(self._art): self._art})

    # --- the level around you ------------------------------------------------------

    def _level(self, column: int) -> int:
        """Index of `column` in the cached level arrays, refilling them around it if
        it is near their edge. The arrays are a cache; level() is the truth."""
        if self._lo is None or not (self._lo + 32 <= column < self._lo + WINDOW - 32):
            self._lo = column - WINDOW // 2
            self._arrays = level(self.seed, np.arange(self._lo, self._lo + WINDOW), self.config,
                                 self._table)
        return column - self._lo

    def column_info(self, column: int, key: str):
        i = self._level(column)  # first: it may refill the arrays
        return self._arrays[key][i]

    def ground_top(self, column: int) -> int:
        """The row a column's ground starts at, or NO_GROUND over a pit."""
        h = int(self.column_info(column, "height"))
        return self.config.height - self.config.tile * h if h else NO_GROUND

    def ledge_top(self, column: int) -> int:
        return int(self.column_info(column, "ledge_top"))

    def ground_top_under(self, x: int) -> int:
        """The highest ground under a body at x (columns x+1 .. x+6)."""
        t = self.config.tile
        return min(self.ground_top((x + 1) // t), self.ground_top((x + 6) // t))

    @property
    def camera(self) -> int:
        return self.x - self.config.screen_x

    # --- moving bodies -------------------------------------------------------------

    def _landing(self, x: int, feet: float, new_feet: float) -> float | None:
        """The surface a body at x lands on while its feet go from `feet` down to
        `new_feet`: ground, or a ledge it was above. None if it keeps falling."""
        t = self.config.tile
        tops = []
        for col in {(x + 1) // t, (x + 6) // t}:
            for top in (self.ground_top(col), self.ledge_top(col)):
                if top >= 0 and feet <= top + 1e-6 and new_feet >= top:
                    tops.append(top)
        return min(tops) if tops else None

    def _blocked(self, x: int, feet: float, direction: int) -> bool:
        """True if a body at x moving one way would walk into a wall of ground."""
        lead = x + 6 if direction > 0 else x + 1
        return self.ground_top(lead // self.config.tile) < feet - 0.5

    def _fall(self, x: int, y: float, vy: float) -> tuple[float, float, bool]:
        """One frame of gravity for a 10-pixel-tall body: new y, vy, on the ground."""
        c = self.config
        vy = min(vy + c.gravity, c.max_fall)
        feet, new_feet = y + 10, y + vy + 10
        if vy >= 0:
            top = self._landing(x, feet, new_feet)
            if top is not None:
                return float(top - 10), 0.0, True
        return y + vy, vy, False

    # --- one frame -----------------------------------------------------------------

    def step(self, a: int, render: bool = True) -> np.ndarray | None:
        """Advance one frame with key combination `a` (see `action`). After GAME OVER
        the frame is frozen. With render=False nothing is drawn (fast-forwarding)."""
        if self.done:
            return self.render() if render else None
        move, jump, shoot = parts(a)
        c = self.config
        self.tick += 1
        self._frame = None
        self.fired = False
        if c.buttons_on_press:
            jump, self.jump_held = jump and not self.jump_held, jump
            shoot, self.shoot_held = shoot and not self.shoot_held, shoot

        if self.dying:
            self.dying -= 1
            if self.dying == 0:
                if self.lives == 0:
                    self.done = True
                else:
                    self.x, self.y = self.safe
                    self.vy, self.on_ground = 0.0, True
                    self.invulnerable = c.invulnerable_frames
                    self.enemy_bullets.clear()
        else:
            self._move_player(move, jump, shoot)
        self.invulnerable = max(0, self.invulnerable - 1)
        self.cooldown = max(0, self.cooldown - 1)

        self._move_bullets()
        self._spawn_soldiers()
        self._move_soldiers()
        self._fire_turrets()
        self._hits()
        self.blasts = [[x, y, n - 1] for x, y, n in self.blasts if n > 1]
        return self.render() if render else None

    def _move_player(self, move: int, jump: bool, shoot: bool) -> None:
        c = self.config
        self.running = False
        if move != NONE:
            self.facing = -1 if move == LEFT else 1
            nx = self.x + self.facing * c.run_speed
            if not self._blocked(nx, self.y + 10, self.facing):
                self.x = nx
                self.running = True
        if jump and self.on_ground:
            self.vy = -c.jump_speed
        self.y, self.vy, self.on_ground = self._fall(self.x, self.y, self.vy)
        if self.on_ground:
            self.safe = (self.x, self.y)
        if self.y > c.height:  # into the water
            self._die()
            return
        ready = c.buttons_on_press or self.cooldown == 0
        if shoot and ready and len(self.bullets) < c.max_bullets:
            bx = self.x + 8 if self.facing > 0 else self.x - 3
            self.bullets.append([bx, int(self.y) + 4, self.facing])
            self.cooldown = c.shot_cooldown
            self.fired = True

    def _die(self) -> None:
        self.blasts.append([self.x, int(self.y) + 1, self.config.dying_frames])
        self.dying = self.config.dying_frames
        self.lives -= 1

    def _on_screen(self, x: int, margin: int) -> bool:
        cam = self.camera
        return cam - margin <= x < cam + self.config.width + margin

    def _solid(self, x: int, y: int) -> bool:
        return y >= self.ground_top(x // self.config.tile)

    def _move_bullets(self) -> None:
        c = self.config
        for group, speed in ((self.bullets, c.bullet_speed), (self.enemy_bullets,
                                                              c.enemy_bullet_speed)):
            kept = []
            for b in group:
                b[0] += b[2] * speed
                front = b[0] + (2 if b[2] > 0 else 0)
                if self._on_screen(b[0], 8) and not self._solid(front, b[1]):
                    kept.append(b)
            group[:] = kept

    def _spawn_soldiers(self) -> None:
        c = self.config
        cam = self.camera
        for col in range((cam - 16) // c.tile, (cam + c.width + 16) // c.tile + 1):
            if col in self.sent or not self.column_info(col, "soldier"):
                continue
            self.sent.add(col)
            x = col * c.tile
            direction = -1 if self.x < x else 1
            self.soldiers.append(Soldier(x, float(self.ground_top_under(x) - 10), direction))

    def _move_soldiers(self) -> None:
        c = self.config
        kept = []
        for s in self.soldiers:
            nx = s.x + s.direction * c.soldier_speed
            if self._blocked(nx, s.y + 10, s.direction):
                s.direction = -s.direction
            else:
                s.x = nx
            s.y, s.vy, _ = self._fall(s.x, s.y, s.vy)
            if s.y <= c.height and self._on_screen(s.x, 64):
                kept.append(s)
        self.soldiers = kept

    def turrets_near(self) -> list[tuple[int, int, int]]:
        """(column, x, ground top) of the bunkers in or just off the screen."""
        c = self.config
        cam = self.camera
        out = []
        for col in range((cam - 8) // c.tile, (cam + c.width) // c.tile + 1):
            if self.column_info(col, "turret"):
                out.append((col, col * c.tile, self.ground_top(col)))
        return out

    def turret_alive(self, col: int) -> bool:
        return self.turret_hits.get(col, 0) < self.config.turret_hits

    def _turret_sprite(self, col: int, x: int) -> np.ndarray:
        """A bunker aims at you: barrel left if you are left of it."""
        return self._art.bunker[(col in self.turret_hits, -1 if self.x < x else 1)]

    def _fire_turrets(self) -> None:
        c = self.config
        for col, x, top in self.turrets_near():
            if not self.turret_alive(col) or self.dying or not self._on_screen(x, 0):
                continue
            if abs(self.x - x) > c.turret_range:
                continue
            if (self.tick + int(self.column_info(col, "phase"))) % c.turret_period == 0:
                d = -1 if self.x < x else 1
                self.enemy_bullets.append([x - 2 if d < 0 else x + 8, top - 6, d])

    def _hits(self) -> None:
        """Bullets against soldiers and bunkers; soldiers and enemy bullets against
        you. Pixel-perfect, from the same placements the frame is drawn from."""
        c = self.config
        hit_bullets = set()
        for i, (bx, by, _) in enumerate(self.bullets):
            for s in self.soldiers:
                if bitmap.overlaps(self._art.enemy_mask[s.direction], s.x, int(s.y),
                                   self._art.shot_mask, bx, by):
                    self.soldiers.remove(s)
                    self.blasts.append([s.x, int(s.y) + 1, c.blast_frames])
                    self.kills += 1
                    hit_bullets.add(i)
                    break
            if i in hit_bullets:
                continue
            for col, x, top in self.turrets_near():
                if self.turret_alive(col) and bitmap.overlaps(
                        _mask(self._turret_sprite(col, x)), x, top - 8, self._art.shot_mask,
                        bx, by):
                    self.turret_hits[col] = self.turret_hits.get(col, 0) + 1
                    if not self.turret_alive(col):
                        self.blasts.append([x, top - 8, c.blast_frames])
                        self.kills += 1
                    hit_bullets.add(i)
                    break
        self.bullets = [b for i, b in enumerate(self.bullets) if i not in hit_bullets]

        if self.dying or self.invulnerable or self.done:
            return
        me = _mask(self._player_sprite())
        py = int(self.y)
        hit = any(bitmap.overlaps(me, self.x, py, self._art.enemy_mask[s.direction], s.x,
                                  int(s.y)) for s in self.soldiers)
        for b in self.enemy_bullets:
            if bitmap.overlaps(me, self.x, py, self._art.enemy_shot_mask, b[0], b[1]):
                hit = True
                self.enemy_bullets.remove(b)
                break
        if hit:
            self._die()

    # --- drawing -------------------------------------------------------------------

    def _player_sprite(self) -> np.ndarray:
        """Standing, jumping, or one of two strides. The stride follows your
        position, not a clock, so the frame alone says which leg is forward."""
        if not self.on_ground:
            name = "jump"
        elif self.running:
            name = "run0" if (self.x // 4) % 2 else "run1"
        else:
            name = "stand"
        return self._art.hero[(name, self.facing)]

    def _skyline(self, look_i: int, layer_i: int, u0: int) -> np.ndarray:
        """Heights of a look's far layer over the screen, starting at parallax column
        `u0`. Cached in a window of columns, like the level."""
        key = (look_i, layer_i)
        lo, heights = self._layers.get(key, (None, None))
        W = self.config.width
        if lo is None or not (lo <= u0 and u0 + W <= lo + STAR_WINDOW):
            from games.theme import skyline

            style, _, _, base, amp, salt = self.theme.looks[look_i].layers[layer_i]
            lo = u0 - STAR_WINDOW // 2
            heights = skyline(style, self.seed, np.arange(lo, lo + STAR_WINDOW), base, amp, salt)
            self._layers[key] = (lo, heights)
        return heights[u0 - lo : u0 - lo + W]

    def render(self) -> np.ndarray:
        if self._frame is not None:
            return self._frame
        from games.explore.game import _unit as unit

        c = self.config
        H, W, T = c.height, c.width, c.tile
        cam = self.camera
        looks = self.theme.looks
        art = self._art

        # The sky and far layers of each screen column follow the look of the ground
        # under it, so crossing into a new zone sweeps a new scene in from the edge.
        under = np.array([self.column_info((cam + x) // T, "biome") for x in range(0, W, T)]
                         + [self.column_info((cam + W) // T, "biome")])
        first_px = (cam // T) * T - cam  # where the first column starts, 0..-7
        look_x = under[(np.arange(W) - first_px) // T]
        frame = np.empty((H, W), np.uint8)
        rows = np.arange(H)[:, None]
        xs = np.arange(W)
        for i, look in enumerate(looks):
            here = look_x == i
            if not here.any():
                continue
            frame[:, here] = look.sky
            if look.split < H:
                frame[look.split :, here] = look.sky2
            if look.stars >= 0:
                u = cam // 4 + xs
                lit = here & (unit(self.seed, u, np.zeros_like(u), SALT_STAR) < 0.04)
                star_y = 2 + (unit(self.seed, u, np.zeros_like(u), SALT_STAR_Y) * 24).astype(int)
                frame[star_y[lit], xs[lit]] = look.stars
            if look.sun is not None:
                colour, sx, sy, r = look.sun
                disc = ((xs[None, :] - sx) ** 2 + (rows - sy) ** 2 <= r * r) & here[None, :]
                frame[disc] = colour
            for j, (_, colour, speed, _, _, _) in enumerate(look.layers):
                heights = self._skyline(i, j, int(cam * speed))
                frame[(rows >= H - heights[None, :]) & here[None, :]] = colour

        first = cam // T
        for col in range(first, (cam + W) // T + 1):
            sx = col * T - cam
            look = looks[int(self.column_info(col, "biome"))]
            h = int(self.column_info(col, "height"))
            if h == 0:
                frame[H - 4 :, max(sx, 0) : max(sx + T, 0)] = look.pit_fill
                stamp(frame, look.pit, sx, H - 6)
                continue
            top = H - T * h
            stamp(frame, look.top, sx, top)
            for y in range(top + T, H, T):
                stamp(frame, look.body, sx, y)
            if self.column_info(col, "decor"):
                prop = look.decor[col % len(look.decor)]
                stamp(frame, prop, sx, top - prop.shape[0])
        for col in range(first, (cam + W) // T + 1):
            lt = self.ledge_top(col)
            if lt >= 0:
                stamp(frame, looks[int(self.column_info(col, "biome"))].ledge, col * T - cam, lt)
        for col, x, top in self.turrets_near():
            if not self.turret_alive(col):
                stamp(frame, art.rubble, x - cam, top - 8)
            else:
                stamp(frame, self._turret_sprite(col, x), x - cam, top - 8)
        for s in self.soldiers:
            stamp(frame, art.enemy[((s.x // 4) % 2, s.direction)], s.x - cam, int(s.y))
        visible = not self.dying and not (self.invulnerable and (self.invulnerable // 3) % 2)
        if visible and not self.done:
            stamp(frame, self._player_sprite(), self.x - cam, int(self.y))
        for bx, by, d in self.bullets:
            stamp(frame, art.shot[d], bx - cam, by)
        for bx, by, _ in self.enemy_bullets:
            stamp(frame, art.enemy_shot, bx - cam, by)
        for bx, by, n in self.blasts:
            stamp(frame, art.blast[0] if n > c.blast_frames // 2 else art.blast[1], bx - cam, by)

        cast = self.theme.cast
        for i in range(self.lives):
            stamp(frame, cast.life, W - 5 - 4 * i if cast.lives_right else 2 + 4 * i, 2)
        for k in range(min(self.kills, 48)):
            x = 2 + 2 * (k % 24) if cast.lives_right else W - 3 - 2 * (k % 24)
            frame[2 + 2 * (k // 24), x] = cast.tally
        if self.done:
            text = np.zeros((H, W), bool)
            w = bitmap.text_width("GAME OVER", 2)
            frame[22:38, (W - w) // 2 - 3 : (W + w) // 2 + 3] = Color.INK
            bitmap.draw_text(text, "GAME OVER", (W - w) // 2, 25, scale=2)
            frame[text] = Color.WHITE
        self._frame = frame
        return frame


class _Art:
    """A theme's sprites facing both ways, with collision masks, built once."""

    def __init__(self, theme) -> None:
        cast = theme.cast
        flip = S.mirrored
        self.hero = {(name, d): spr if d > 0 else flip(spr)
                     for name, spr in cast.hero.items() for d in (-1, 1)}
        self.enemy = {(k, d): cast.enemy[k] if d < 0 else flip(cast.enemy[k])
                      for k in (0, 1) for d in (-1, 1)}
        self.enemy_mask = {d: _mask(self.enemy[(0, d)]) for d in (-1, 1)}
        self.bunker = {(hit, d): (cast.bunker["hit"] if hit else cast.bunker["whole"]) if d < 0
                       else flip(cast.bunker["hit"] if hit else cast.bunker["whole"])
                       for hit in (False, True) for d in (-1, 1)}
        self.rubble = cast.bunker["rubble"]
        self.shot = {1: cast.shot, -1: flip(cast.shot)}
        self.shot_mask = _mask(cast.shot)
        self.enemy_shot = cast.enemy_shot
        self.enemy_shot_mask = _mask(cast.enemy_shot)
        self.blast = cast.blast
