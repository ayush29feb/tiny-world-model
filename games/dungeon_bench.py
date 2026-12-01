"""The dungeon's mechanics benchmark: given the same start and the same keys, does a
model walk, turn, strafe, shoot, take a gem, go through a doorway and come back the way
the real game does? (The shared part -- scenarios, plan vs control, saving, scoring --
is games/bench.py.)

    python -m games.dungeon_bench build --look classic   # -> benchmarks/dungeon-classic
    python -m games.dungeon_bench check --look classic

Mechanics (16 scenarios each, keys held for whole 2-frame tubelets as in training):
walking each way (the hero moves as far as the engine's, facing that way), a wall or
block stopping you (you turn, you don't move), strafing (A held: you move but keep your
facing; the control, the d-pad alone, turns you), a doorway (the next room slides in,
the same way, within 2 frames), a shot leaving the hero on B's press, a kill and a gem
(the tally gains a pixel within a few frames of the engine's), being hit (a life lost),
GAME OVER, and coming back through a doorway (the room you left is drawn again).

**Readers** turn any frame -- engine's or model's -- into what a player sees: the hero
(where, which way) by matching the world's four hero sprites where the hero's own
colour is; a room sliding by the 8 px shift that lines a frame up with the one before;
shots by the shot colour away from the hero; the tally and lives off the HUD (the
run-and-gun's readers); GAME OVER off the banner. `self_test` checks them against the
engine's state.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from games import bench as core
from games import controller as C
from games.arcade import shows_game_over
from games.bench import PROMPT, Mechanic, Scenario, first, keys
from games.dungeon import STEP, Dungeon, DungeonBot, H, W
from games.explore import tiles
from games.gunner.bench import read_kills as read_tally
from games.gunner.bench import read_lives
from games.palette import TRANSPARENT, Color

NAME = "dungeon"
OWN_ACTIONS = C.NUM_KEYS  # the dungeon takes controller keys itself


def to_own(k: int) -> int:
    return k


DIRS = {"U": C.UP, "D": C.DOWN, "L": C.LEFT, "R": C.RIGHT}
NAMES = {C.UP: "up", C.DOWN: "down", C.LEFT: "left", C.RIGHT: "right"}
OPPOSITE = {"U": "D", "D": "U", "L": "R", "R": "L"}
HUD_ROWS = 8  # lives and tally live in the top wall; the room readers skip it
SLIDE_PX = 8  # a sliding room moves 8 px a frame, across (12 frames) and down (8)


def strafe(d: str) -> str:
    """The key name for d-pad `d` with A held: walk without turning."""
    return C.KEY_NAMES[C.key(DIRS[d], a=True)]


# --- what the engine did ------------------------------------------------------------


def _drawn(game: Dungeon) -> tuple[int, int]:
    """Where the hero is drawn: its position plus the slide's offset, as `_draw`."""
    ox = oy = 0
    if game.slide:
        dx, dy = STEP[game.slide_dir]
        total = 12 if dx else 8
        k = game.slide / total
        ox, oy = int(round(dx * W * k)), int(round(dy * H * k))
    return int(round(game.x)) + ox, int(round(game.y)) + oy


def state(game: Dungeon) -> dict:
    x, y = _drawn(game)
    return {"x": x, "y": y, "fx": float(game.x), "fy": float(game.y),
            "facing": NAMES[game.facing], "visible": bool(game.player_visible),
            "slide": int(game.slide), "room": [game.rx, game.ry], "lives": game.lives,
            "tally": game.tally, "done": bool(game.done), "dying": int(game.dying),
            "shots": len(game.shots), "taken": len(game.taken), "killed": len(game.killed)}


def play(game: Dungeon, plan: list[int]) -> tuple[np.ndarray, dict]:
    """Play `plan` (controller keys) on `game` (changed): frames, and the engine's state
    after each one, as lists."""
    frames, t = [], {}
    for k in plan:
        before = len(game.shots)
        frames.append(game.step(k))
        s = state(game)
        s["fired"] = len(game.shots) > before
        for key, v in s.items():
            t.setdefault(key, []).append(v)
    return np.stack(frames), t


# --- readers ------------------------------------------------------------------------


@dataclass
class Look:
    """The sprites and colours a world draws with, which the readers match. `life`,
    `lives_right` and `tally` are what the run-and-gun's HUD readers use."""

    hero: dict  # facing name -> 8 x 8 sprite
    hero_colour: int  # the colour only the hero is drawn in
    shot: int
    life: np.ndarray
    lives_right: bool
    tally: int

    @classmethod
    def of(cls, game: Dungeon) -> Look:
        w = game.theme
        key = int(w.hero["down"][tiles.EXPLORER["down"] == Color.RED][0])
        return cls(dict(w.hero), key, int(w.shot), w.hud.life.copy(), bool(w.hud.lives_right),
                   int(w.hud.tally))

    def to_json(self) -> dict:
        return {"hero": {k: v.tolist() for k, v in self.hero.items()},
                "hero_colour": self.hero_colour, "shot": self.shot, "life": self.life.tolist(),
                "lives_right": self.lives_right, "tally": self.tally}

    @classmethod
    def from_json(cls, d: dict) -> Look:
        return cls({k: np.array(v, np.uint8) for k, v in d["hero"].items()}, d["hero_colour"],
                   d["shot"], np.array(d["life"], np.uint8), d["lives_right"], d["tally"])


def read_hero(frame: np.ndarray, look: Look, threshold: float = 0.8):
    """(x, y, facing) of the best-matching hero sprite, or None. Only places where the
    sprite's own-colour pixels land on that colour in the frame are tried (a vote, as a
    Hough transform), so a frame takes a few hundred comparisons, not a full search."""
    ys, xs = np.nonzero(frame == look.hero_colour)
    if len(ys) == 0:
        return None
    best, out = threshold, None
    for name, spr in look.hero.items():
        sy, sx = np.nonzero(spr == look.hero_colour)
        votes = np.zeros((H + 8, W + 8), np.int32)
        np.add.at(votes, ((ys[:, None] - sy[None] + 8).ravel(),
                          (xs[:, None] - sx[None] + 8).ravel()), 1)
        need = max(2, len(sy) // 2)
        for vy, vx in zip(*np.nonzero(votes >= need), strict=True):
            y, x = vy - 8, vx - 8
            y0, x0, y1, x1 = max(y, 0), max(x, 0), min(y + 8, H), min(x + 8, W)
            if y1 - y0 < 5 or x1 - x0 < 5:
                continue
            part = spr[y0 - y:y1 - y, x0 - x:x1 - x]
            opaque = part != TRANSPARENT
            score = (frame[y0:y1, x0:x1][opaque] == part[opaque]).mean()
            if score > best:
                best, out = score, (int(x), int(y), name)
    return out


_SHIFTS = ((-SLIDE_PX, 0), (SLIDE_PX, 0), (0, -SLIDE_PX), (0, SLIDE_PX))


def read_slide(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """How far the room moved from frame a to b: (0, 0), or the 8 px shift that lines
    them up when a room is sliding (the content moves against the way you go)."""
    rows = slice(HUD_ROWS, H)
    still = (a[rows] == b[rows]).mean()
    best, agree = (0, 0), still
    for dx, dy in _SHIFTS:
        # b[y, x] == a[y - dy, x - dx] where both are on screen
        ya, yb = (slice(HUD_ROWS, H - dy), slice(HUD_ROWS + dy, H)) if dy >= 0 else \
            (slice(HUD_ROWS - dy, H), slice(HUD_ROWS, H + dy))
        xa, xb = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
        m = (a[ya, xa] == b[yb, xb]).mean()
        if m > agree:
            best, agree = (dx, dy), m
    return best if best != (0, 0) and agree >= 0.85 and agree > still + 0.1 else (0, 0)


def read_shots(frame: np.ndarray, look: Look, hero) -> int:
    """Pixels in the shot colour below the HUD and away from the hero's sprite."""
    mask = frame == look.shot
    mask[:HUD_ROWS] = False
    if hero is not None:
        x, y, _ = hero
        mask[max(y - 1, 0):y + 9, max(x - 1, 0):x + 9] = False
    return int(mask.sum())


def room_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Share of the room's pixels (below the HUD) two frames agree on."""
    return float((a[HUD_ROWS:] == b[HUD_ROWS:]).mean())


@dataclass
class Timeline:
    hero: list  # (x, y, facing) or None, per frame
    slide: list  # (dx, dy) per frame
    shots: list
    tally: list
    lives: list
    over: list
    ref_hero: tuple | None
    ref_shots: int
    ref_tally: int
    ref_lives: int
    last: np.ndarray
    slides: list = None  # [(onset, (dx, dy))]
    shot_onset: int | None = None
    tally_onset: int | None = None
    death_onset: int | None = None
    over_onset: int | None = None

    @classmethod
    def read(cls, last_prompt: np.ndarray, frames: np.ndarray, look: Look) -> Timeline:
        h0 = read_hero(last_prompt, look)
        t = cls([], [], [], [], [], [], h0, read_shots(last_prompt, look, h0),
                read_tally(last_prompt, look), read_lives(last_prompt, look), frames[-1])
        prev = last_prompt
        for f in frames:
            h = read_hero(f, look)
            t.hero.append(h)
            t.slide.append(read_slide(prev, f))
            t.shots.append(read_shots(f, look, h))
            t.tally.append(read_tally(f, look))
            t.lives.append(read_lives(f, look))
            t.over.append(shows_game_over(f))
            prev = f
        n = len(frames)

        def lasting(cond):  # true here and on the next frame (or the last frame)
            return first([cond[i] and (i == n - 1 or cond[i + 1]) for i in range(n)])

        t.slides = [(i, s) for i, s in enumerate(t.slide)
                    if s != (0, 0) and (i == 0 or t.slide[i - 1] != s)]
        # A shot is drawn as 2 pixels (head and tail); one stray pixel in the shot
        # colour, which models sometimes draw, isn't one.
        t.shot_onset = first([s >= t.ref_shots + 2 for s in t.shots])
        t.tally_onset = lasting([k > t.ref_tally for k in t.tally])
        t.death_onset = lasting([lv < t.ref_lives for lv in t.lives])
        t.over_onset = lasting(t.over)
        return t

    @property
    def facing_end(self):
        h = self.hero[-1]
        return h[2] if h else None

    @property
    def moved(self):
        """(dx, dy) from the last prompt frame's hero to the last frame's, or None."""
        if self.ref_hero is None or self.hero[-1] is None:
            return None
        return self.hero[-1][0] - self.ref_hero[0], self.hero[-1][1] - self.ref_hero[1]


def read(last_prompt: np.ndarray, frames: np.ndarray, look: Look) -> Timeline:
    return Timeline.read(last_prompt, frames, look)


# --- the mechanics: what the engine must show to keep a start ------------------------


def _calm(s, *ts) -> bool:
    """Nobody dies, nothing is scored, no room changes: a plain stretch."""
    return all(t["lives"][-1] == s["lives"] and t["tally"][-1] == s["tally"]
               and not any(t["dying"]) and not any(t["slide"]) and t["room"][-1] == s["room"]
               for t in ts) and not s["slide"] and not s["dying"]


def _moved(s, t) -> tuple[float, float]:
    return t["fx"][-1] - s["fx"], t["fy"][-1] - s["fy"]


def _still(s, t) -> bool:
    return _moved(s, t) == (0.0, 0.0) and t["facing"][-1] == s["facing"]


def _shown(s, *ts) -> bool:
    """The hero is on screen at the start and the end (not blinking), so a reader can
    tell where it went."""
    return s["visible"] and all(t["visible"][-1] for t in ts)


def _acc_walk(d):
    dx, dy = STEP[DIRS[d]]

    def accept(s, p, c):
        mx, my = _moved(s, p)
        return (_calm(s, p, c) and _shown(s, p, c) and mx * dx + my * dy >= 12
                and _still(s, c))
    return accept


def _acc_wall(s, p, c):
    mx, my = _moved(s, p)
    return (_calm(s, p, c) and _shown(s, p, c) and abs(mx) + abs(my) <= 1.0
            and p["facing"][-1] != s["facing"] and _still(s, c))


def _acc_strafe(s, p, c):
    mp, mc = _moved(s, p), _moved(s, c)
    return (_calm(s, p, c) and _shown(s, p, c) and abs(mp[0]) + abs(mp[1]) >= 10
            and p["facing"][-1] == s["facing"] and c["facing"][-1] != s["facing"]
            and abs(mc[0]) + abs(mc[1]) >= 10)


def _acc_door(s, p, c):
    t = first(p["slide"])
    return (t is not None and t <= 16 and not any(c["slide"]) and not s["slide"]
            and not any(p["dying"]) and not any(c["dying"]) and p["lives"][-1] == s["lives"]
            and c["lives"][-1] == s["lives"] and s["visible"])


def _acc_shoot(s, p, c):
    return (s["shots"] == 0 and _calm(s, p, c) and sum(p["fired"]) == 1 and p["fired"][0]
            and not any(c["fired"]) and _shown(s, p, c))


def _acc_kill(s, p, c):
    t = first([k > s["killed"] for k in p["killed"]])
    return (t is not None and t <= 18 and p["taken"][-1] == s["taken"]
            and not any(p["dying"]) and not any(p["slide"]) and c["tally"][-1] == s["tally"]
            and not any(c["fired"]) and s["tally"] < 47 and not s["slide"])


def _acc_gem(s, p, c):
    t = first([k > s["taken"] for k in p["taken"]])
    return (t is not None and t <= 20 and p["killed"][-1] == s["killed"]
            and not any(p["dying"]) and not any(p["slide"]) and c["tally"][-1] == s["tally"]
            and s["tally"] < 47 and not s["slide"])


def _acc_hit(s, p, c):
    t = first([lv < s["lives"] for lv in p["lives"]])
    return (s["lives"] > 1 and t is not None and 2 <= t <= 18 and c["lives"][-1] == s["lives"]
            and not any(c["dying"]) and p["tally"][-1] == s["tally"]
            and not any(p["slide"]) and not any(c["slide"]) and not s["slide"])


def _acc_over(s, p, c):
    return (s["lives"] == 1 and any(p["done"]) and first(p["done"]) <= 28
            and not any(c["done"]) and c["lives"][-1] == 1 and not any(c["dying"]))


def _acc_back(s, p, c):
    rooms = [tuple(r) for r in p["room"]]
    away = any(r != tuple(s["room"]) for r in rooms)
    return (away and rooms[-1] == tuple(s["room"]) and not p["slide"][-1]
            and not any(p["dying"]) and p["lives"][-1] == s["lives"] and not s["slide"]
            and not any(c["slide"]) and not any(c["dying"]) and s["visible"])


# --- verdicts: the model's timelines against the engine's ---------------------------


def _near(a, b, tol) -> bool:
    return a is not None and b is not None and all(abs(x - y) <= tol for x, y in
                                                   zip(a, b, strict=True))


def _v_walk(mp, ep, mc, ec):
    m, e = mp.moved, ep.moved
    tol = max(4, 0.25 * (abs(e[0]) + abs(e[1]))) if e else 4
    ok_p = _near(m, e, tol) and mp.facing_end == ep.facing_end
    ok_c = _near(mc.moved, ec.moved, 2) and mc.facing_end == ec.facing_end
    return ok_p, ok_c, f"moved {m} vs {e}, facing {mp.facing_end} vs {ep.facing_end}"


def _v_wall(mp, ep, mc, ec):
    ok_p = _near(mp.moved, ep.moved, 2) and mp.facing_end == ep.facing_end
    ok_c = _near(mc.moved, ec.moved, 2) and mc.facing_end == ec.facing_end
    return ok_p, ok_c, f"moved {mp.moved} vs {ep.moved}, facing {mp.facing_end} vs " \
        f"{ep.facing_end}"


def _v_strafe(mp, ep, mc, ec):
    def ok(m, e):
        tol = max(4, 0.25 * (abs(e.moved[0]) + abs(e.moved[1]))) if e.moved else 4
        return _near(m.moved, e.moved, tol) and m.facing_end == e.facing_end
    return ok(mp, ep), ok(mc, ec), f"facing {mp.facing_end} vs {ep.facing_end} (A held), " \
        f"{mc.facing_end} vs {ec.facing_end} (d-pad alone)"


def _v_door(mp, ep, mc, ec):
    m = mp.slides[0] if mp.slides else None
    e = ep.slides[0] if ep.slides else None
    ok_p = m is not None and e is not None and m[1] == e[1] and abs(m[0] - e[0]) <= 2
    return ok_p, not mc.slides, f"slide {m} vs {e}"


def _v_event(attr, tol):
    def verdict(mp, ep, mc, ec):
        om, oe = getattr(mp, attr), getattr(ep, attr)
        ok_p = om is not None and oe is not None and abs(om - oe) <= tol
        return ok_p, getattr(mc, attr) is None, f"at {om} vs {oe}"
    return verdict


def _v_back(mp, ep, mc, ec):
    agree = room_agreement(mp.last, ep.last)
    went = len(mp.slides) >= 2
    ok_c = room_agreement(mc.last, ec.last) >= 0.9 and not mc.slides
    return agree >= 0.9 and went, ok_c, f"room back {agree:.0%} as the engine's, " \
        f"{len(mp.slides)} slides vs {len(ep.slides)}"


N24, N32 = keys(("NONE", 24)), keys(("NONE", 32))
ACROSS = {"U": ("L", "R"), "D": ("L", "R"), "L": ("U", "D"), "R": ("U", "D")}
# Buttons act on the press; keys change once per tubelet: B for a tubelet, then nothing.
TAPS = keys(*[("B", 2), ("NONE", 2)] * 6)


def _turn_then(d, rest):
    return keys((d, 2), *rest)


MECHANICS = (
    *(Mechanic(f"walk {NAMES[a]}", f"hold {NAMES[a]}: the hero moves as far as the engine's "
               "(25%, at least 4 px) and faces that way; control: still",
               ((keys((d, 24)), N24),), _acc_walk(d), _v_walk) for d, a in DIRS.items()),
    Mechanic("wall stops you", "press toward a wall or block next to you: the hero turns "
             "to face it and doesn't move (2 px)", tuple((keys((d, 24)), N24) for d in DIRS),
             _acc_wall, _v_wall),
    Mechanic("strafe (A held)", "hold A with the d-pad: the hero walks but keeps its "
             "facing; control (the d-pad alone): it turns",
             tuple((keys((strafe(d), 24)), keys((d, 24))) for d in DIRS),
             _acc_strafe, _v_strafe),
    Mechanic("doorway", "walk into a doorway: the next room slides in the same way within "
             "2 frames of the engine's; control: no slide",
             tuple((keys((d, 24)), N24) for d in DIRS), _acc_door, _v_door),
    Mechanic("shoot", "tap B: a shot leaves the hero within a frame of the engine's; "
             "control: none", ((keys(("B", 2), ("NONE", 22)), N24),
                               *((_turn_then(d, [("B", 2), ("NONE", 20)]),
                                  _turn_then(d, [("NONE", 22)])) for d in DIRS)),
             _acc_shoot, _v_event("shot_onset", 1)),
    Mechanic("kill", "fire at a monster: the tally gains a pixel within 3 frames of the "
             "engine's; control (no B): it doesn't",
             ((TAPS, N24), *((_turn_then(d, [("B", 2), ("NONE", 2)] * 5 + [("NONE", 2)]),
                              _turn_then(d, [("NONE", 22)])) for d in DIRS)),
             _acc_kill, _v_event("tally_onset", 3)),
    Mechanic("gem", "walk onto a gem: the tally gains a pixel within 2 frames of the "
             "engine's; control: it doesn't", tuple((keys((d, 24)), N24) for d in DIRS),
             _acc_gem, _v_event("tally_onset", 2)),
    Mechanic("hit", "a monster or its shot reaches you: a life is lost within 3 frames "
             "of the engine's; control: none",
             (*((keys((d, 24)), N24) for d in DIRS), *((N24, keys((d, 24))) for d in DIRS)),
             _acc_hit, _v_event("death_onset", 3)),
    Mechanic("GAME OVER", "the last life lost: the GAME OVER banner within 3 frames of the "
             "engine's; control: none",
             (*((keys((d, 32)), N32) for d in DIRS), *((N32, keys((d, 32))) for d in DIRS)),
             _acc_over, _v_event("over_onset", 3), length=32),
    Mechanic("come back: same room", "go through a doorway and straight back: the room "
             "you left is drawn as the engine draws it (90% of pixels)",
             tuple((keys((d, n), (OPPOSITE[d], 32 - n)), N32) for n in (8, 12, 16)
                   for d in DIRS), _acc_back, _v_back, length=32),
)
BY_NAME = {m.name: m for m in MECHANICS}


# --- building the set ---------------------------------------------------------------


def _prompt(game: Dungeon, bot: DungeonBot) -> tuple[np.ndarray, list[int]] | None:
    """8 frames of the bot, its keys changing once per tubelet as in the training clips,
    so the plan's first key starts a tubelet."""
    frames, ks, k = [game.render()], [], C.key()
    game.release_buttons()
    for t in range(PROMPT - 1):
        if C.decides(t, 2):
            k = int(bot.act(game))
        frames.append(game.step(k))
        ks.append(k)
    if game.done or game.dying:
        return None
    return np.stack(frames), ks


def _try(m: Mechanic, game: Dungeon, start: dict):
    for i, (plan, control) in enumerate(m.pairs):
        p = play(game.clone(), plan[:m.length])
        c = play(game.clone(), control[:m.length])
        if m.accept(start, p[1], c[1]) and core.visible(
                m, game.render(), Look.of(game), read, p[0], c[0]):
            return i, p, c
    return None


def build(look: str = "classic", per: int = 16, seed: int = 0, max_games: int = 20000,
          log=print) -> list[Scenario]:
    """Play starts until every mechanic has `per` scenarios (one per start, the scarcest
    mechanic first, so common ones don't crowd out rare ones)."""
    from games.arcade import random_hud

    rng = np.random.default_rng(seed)
    found: dict[str, list[Scenario]] = {m.name: [] for m in MECHANICS}
    for n in range(max_games):
        if all(len(v) >= per for v in found.values()):
            break
        game = Dungeon(seed=int(rng.integers(2**31)), look=look)
        bot = DungeonBot(np.random.default_rng(int(rng.integers(2**31))))
        random_hud(game, rng)
        game.tally = min(game.tally, 40)
        if len(found["GAME OVER"]) < per and rng.random() < 0.3:
            game.lives, game._frame = 1, None
        for _ in range(int(rng.integers(0, 300))):
            game.step(bot.act(game), render=False)
        for _ in range(8):  # several starts along one game
            for _ in range(int(rng.integers(8, 90))):
                game.step(bot.act(game), render=False)
            if game.done or game.dying:
                break
            got = _prompt(game, bot)
            if got is None:
                break
            prompt, pkeys = got
            start = state(game)
            for m in sorted(MECHANICS, key=lambda m: len(found[m.name])):
                if len(found[m.name]) >= per:
                    continue
                hit = _try(m, game, start)
                if hit is not None:
                    i, (pf, pt), (cf, ct) = hit
                    plan, control = m.pairs[i]
                    found[m.name].append(Scenario(
                        m.name, i, prompt, pkeys, plan[:m.length], control[:m.length], pf, cf,
                        Look.of(game), {"start": start, "plan": pt, "control": ct}))
                    break
        if n % 200 == 0:
            log(f"{n} games: " + ", ".join(f"{k} {len(v)}" for k, v in found.items()))
    return [s for m in MECHANICS for s in found[m.name][:per]]


# --- scoring hooks ------------------------------------------------------------------


def diagnostics(mp, ep, mc, ec) -> dict:
    """Over a whole set: the hero drawn where and as the engine draws it (within 2 px,
    the same facing), and slides or tally pixels in controls where the engine had none."""
    right = meant = 0
    for m, e in zip(mp.hero + mc.hero, ep.hero + ec.hero, strict=True):
        if e is not None:
            meant += 1
            right += m is not None and m[2] == e[2] and _near(m[:2], e[:2], 2)
    phantom = (bool(mc.slides) and not ec.slides) + \
        (mc.tally_onset is not None and ec.tally_onset is None)
    return {"hero_right": right, "hero_meant": meant, "phantom": phantom}


def summary(t: dict) -> str:
    return (f"Hero drawn where and as the engine draws it: "
            f"{t.get('hero_right', 0) / max(t.get('hero_meant', 0), 1):.1%} of frames. "
            f"Phantom slides or tally pixels in controls: {t.get('phantom', 0):.0f}.")


def self_test(scenarios: list[Scenario]) -> str:
    """The readers against the engine's own state, on the engine's frames."""
    rows = {"hero position and facing (shown, not sliding)": [0, 0],
            "hero found only when shown": [0, 0], "slide read = sliding": [0, 0],
            "tally": [0, 0], "lives": [0, 0], "shot onset = fired": [0, 0]}
    for s in scenarios:
        for side, frames in (("plan", s.plan), ("control", s.control)):
            t, tl = s.truth[side], Timeline.read(s.prompt[-1], frames, s.look)
            n = len(t["x"])
            for i in range(n):
                h = tl.hero[i]
                if t["visible"][i] and not t["slide"][i]:
                    rows["hero position and facing (shown, not sliding)"][1] += 1
                    rows["hero position and facing (shown, not sliding)"][0] += (
                        h is not None and (h[0], h[1], h[2]) == (t["x"][i], t["y"][i],
                                                                 t["facing"][i]))
                rows["hero found only when shown"][1] += 1
                rows["hero found only when shown"][0] += (h is not None) == t["visible"][i] \
                    or bool(t["slide"][i])
                # The picture moves on every frame the slide counter is, or was, running:
                # on its last frame the counter is already 0 but the room still moves.
                prev_slide = s.truth["start"]["slide"] if i == 0 else t["slide"][i - 1]
                moving = bool(t["slide"][i] or prev_slide)
                rows["slide read = sliding"][1] += 1
                rows["slide read = sliding"][0] += (tl.slide[i] != (0, 0)) == moving
                rows["tally"][1] += 1
                rows["tally"][0] += tl.tally[i] == min(t["tally"][i], 48)
                rows["lives"][1] += 1
                rows["lives"][0] += tl.lives[i] == t["lives"][i]
            fired = first(t["fired"])
            rows["shot onset = fired"][1] += 1
            rows["shot onset = fired"][0] += tl.shot_onset == fired or (
                fired is None and s.truth["start"]["shots"] > 0)
    return "\n".join(f"{k}: {a}/{b} ({a / max(b, 1):.1%})" for k, (a, b) in rows.items())


def load(path) -> list[Scenario]:
    return core.load(path)


if __name__ == "__main__":
    core.main(sys.modules[__name__])
