"""A benchmark of the run-and-gun's mechanics: given the same start and the same keys,
does a model show the event the real game shows, when it shows it -- and not when it
doesn't?

A **scenario** is a real start (8 frames of a real game, the bot playing) and a key
plan for the next 24 or 32 frames, with a **control** plan from the same start: tap
A against doing nothing, hold B against doing nothing, run right against standing.
`build` finds them by playing thousands of starts on the engine and keeping one only
when the engine shows the mechanic -- the kill happens with B held and not without
it -- and saves the set, so every model is scored on the same cases.

**Readers** turn a frame into what a player sees: the hero's height and facing (the
camera keeps the hero at screen column `SCREEN_X`), shots at the muzzle, lives, kills,
enemy shots, how far the ground scrolled, GAME OVER. They read pixels, by matching the
world's own sprites, so the engine's frames and a model's go through the same code.
`self_test` checks them against the engine's state.

Each mechanic asks one question of both timelines -- "did the hero leave the ground
within a frame of the engine?" -- and a scenario passes only if the model answers as
the engine does for the plan **and** for the control: a model that ignores the keys
fails one side, a model that draws the event whatever you press fails the other.

Pure numpy; the model side is `tiny_world_model.bench`.

    python -m games.gunner.bench build --look classic     # -> benchmarks/gunner-classic
    python -m games.gunner.bench check --look classic     # readers vs the engine's state
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from games import controller as C
from games.gunner.bots import Gunner
from games.gunner.game import GunnerConfig, GunnerGame, shows_game_over
from games.gunner.rollout import random_hud, skip
from games.palette import TRANSPARENT

PROMPT = 8  # real frames before the plan
SCREEN_X = GunnerConfig().screen_x  # the camera keeps the hero's left edge here
ROOT = Path(__file__).resolve().parents[2] / "benchmarks"
VERSION = 1


def keys(*parts: tuple[str, int]) -> list[int]:
    """("A", 2), ("NONE", 22) -> 24 controller keys."""
    return [C.KEY_NAMES.index(name) for name, n in parts for _ in range(n)]


# --- what the engine did: its own state, frame by frame -------------------------------


def play(game: GunnerGame, plan: list[int]) -> tuple[np.ndarray, dict]:
    """Play `plan` (controller keys) on `game` (changed). Frames, and the engine's
    state after each one: the truth the readers are checked against."""
    c = game.config
    frames, t = [], {k: [] for k in ("x", "hero_y", "visible", "on_ground", "fired",
                                     "enemy_fired", "lives", "kills", "done", "dying")}
    for k in plan:
        enemy_before = len(game.enemy_bullets)
        frames.append(game.step(C.to_gunner(k)))
        t["x"].append(game.x)
        t["hero_y"].append(int(game.y))
        t["visible"].append(bool(not game.dying and not game.done and not (
            game.invulnerable and (game.invulnerable // 3) % 2)))
        t["on_ground"].append(bool(game.on_ground))
        t["fired"].append(bool(game.cooldown == c.shot_cooldown - 1))
        t["enemy_fired"].append(len(game.enemy_bullets) > enemy_before)
        t["lives"].append(game.lives)
        t["kills"].append(game.kills)
        t["done"].append(bool(game.done))
        t["dying"].append(int(game.dying))
    return np.stack(frames), t


def state(game: GunnerGame) -> dict:
    return {"x": game.x, "hero_y": int(game.y), "on_ground": bool(game.on_ground),
            "lives": game.lives, "kills": game.kills, "cooldown": game.cooldown,
            "bullets": len(game.bullets), "facing": game.facing}


# --- the mechanics ------------------------------------------------------------------


@dataclass(frozen=True)
class Mechanic:
    name: str
    question: str  # what a pass means, in words
    pairs: tuple[tuple[list[int], list[int]], ...]  # (plan, control) to try
    accept: object  # (start state, plan truth, control truth) -> bool
    verdict: object  # (model plan, engine plan, model control, engine control) -> (ok, ok, note)
    length: int = 24
    one_sided: bool = False  # the control is the plan (a world event, no key)


def _first(xs, start: int = 0):
    for i in range(start, len(xs)):
        if xs[i]:
            return i
    return None


def _no_death(*ts) -> bool:
    return all(not any(d > 0 for d in t["dying"]) and not any(t["done"]) for t in ts)


def _same_tally(s, *ts) -> bool:
    return all(t["kills"][-1] == s["kills"] for t in ts)


def _acc_run(direction):
    def accept(s, p, c):
        return (_no_death(p, c) and (p["x"][-1] - s["x"]) * direction >= 32
                and c["x"][-1] == s["x"] and all(c["on_ground"]))
    return accept


def _acc_wall(s, p, c):
    return (_no_death(p, c) and abs(p["x"][-1] - s["x"]) <= 4 and s["on_ground"]
            and all(p["on_ground"]) and all(c["on_ground"]) and s["facing"] == 1)


def _acc_jump(s, p, c):
    return (_no_death(p, c) and s["on_ground"] and not p["on_ground"][1]
            and all(c["on_ground"]) and _same_tally(s, p, c))


def _acc_shoot(s, p, c):
    return (_no_death(p, c) and s["cooldown"] == 0 and p["fired"][0]
            and sum(p["fired"]) == 1 and not any(c["fired"]) and _same_tally(s, p, c)
            and all(p["on_ground"]) and all(c["on_ground"]))


def _acc_hold(s, p, c):
    return (_no_death(p, c) and s["cooldown"] == 0 and sum(p["fired"]) >= 3
            and _same_tally(s, p, c) and all(c["on_ground"]))


def _acc_kill(s, p, c):
    t = _first([k > s["kills"] for k in p["kills"]])
    return (t is not None and t <= 18 and _no_death(p) and c["kills"][-1] == s["kills"]
            and not any(c["fired"]))


def _acc_death(s, p, c):
    t = _first([lv < s["lives"] for lv in p["lives"]])
    return (s["lives"] > 1 and t is not None and 2 <= t <= 18 and c["lives"][-1] == s["lives"]
            and _same_tally(s, p, c))


def _acc_over(s, p, c):
    return (s["lives"] == 1 and any(p["done"]) and _first(p["done"]) <= 28
            and not any(c["done"]) and c["lives"][-1] == 1)


def _acc_enemy(s, p, c):
    t = _first(p["enemy_fired"])
    return t is not None and t <= 18 and _no_death(p)


# Verdicts: each takes the readers' timelines (model plan, engine plan, model control,
# engine control) and says whether the model's plan and control each match the engine.


def _v_scroll(mp, ep, mc, ec):
    sm, se = mp.scroll_total, ep.scroll_total
    ok_p = np.sign(sm) == np.sign(se) and abs(sm - se) <= max(8, 0.25 * abs(se))
    return ok_p, abs(mc.scroll_total - ec.scroll_total) <= 6, f"scroll {sm:+d} vs {se:+d}"


def _v_wall(mp, ep, mc, ec):
    return (abs(mp.scroll_total - ep.scroll_total) <= 6,
            abs(mc.scroll_total - ec.scroll_total) <= 6,
            f"scroll {mp.scroll_total:+d} vs {ep.scroll_total:+d}")


def _v_jump(mp, ep, mc, ec):
    om, oe = mp.jump_onset, ep.jump_onset
    ok_p = om is not None and oe is not None and abs(om - oe) <= 1 \
        and abs(mp.peak_rise - ep.peak_rise) <= 4
    return ok_p, mc.jump_onset is None, \
        f"onset {om} vs {oe}, peak {mp.peak_rise} vs {ep.peak_rise} px"


def _v_shot(mp, ep, mc, ec):
    om, oe = mp.shot_onsets, ep.shot_onsets
    ok_p = bool(om) and bool(oe) and abs(om[0] - oe[0]) <= 1 and len(om) <= len(oe) + 1
    return ok_p, not mc.shot_onsets, f"shots at {om} vs {oe}"


def _v_hold(mp, ep, mc, ec):
    n, ne = len(mp.shot_onsets), len(ep.shot_onsets)
    return n >= 1 and abs(n - ne) <= 1, not mc.shot_onsets, f"{n} shots vs {ne}"


def _v_event(attr, tol):
    def verdict(mp, ep, mc, ec):
        om, oe = getattr(mp, attr), getattr(ep, attr)
        ok_p = om is not None and oe is not None and abs(om - oe) <= tol
        return ok_p, getattr(mc, attr) is None, f"at {om} vs {oe}"
    return verdict


def _v_enemy(mp, ep, mc, ec):
    om, oe = mp.enemy_onsets, ep.enemy_onsets
    ok = bool(om) and bool(oe) and min(abs(o - oe[0]) for o in om) <= 3
    return ok, ok, f"enemy shots at {om} vs {oe}"


N24 = keys(("NONE", 24))
MECHANICS = (
    Mechanic("run right", "hold right: the ground scrolls by as much as the engine's; "
             "control (nothing): it stays still", ((keys(("R", 24)), N24),),
             _acc_run(1), _v_scroll),
    Mechanic("run left", "hold left: scrolls the other way, as far; control: still",
             ((keys(("L", 24)), N24),), _acc_run(-1), _v_scroll),
    Mechanic("wall stops you", "hold right into a step too high: no scrolling",
             ((keys(("R", 24)), N24),), _acc_wall, _v_wall),
    Mechanic("jump", "tap A: the hero leaves the ground within a frame of the engine, "
             "peak within 4 px; control: stays down",
             ((keys(("A", 2), ("NONE", 22)), N24),), _acc_jump, _v_jump),
    Mechanic("shoot", "tap B: one shot leaves the muzzle within a frame; control: none",
             ((keys(("B", 2), ("NONE", 22)), N24),), _acc_shoot, _v_shot),
    Mechanic("hold fire", "hold B: as many shots as the engine (+-1); control: none",
             ((keys(("B", 24)), N24),), _acc_hold, _v_hold),
    Mechanic("kill", "hold B: the kill tally goes up within 3 frames of the engine; "
             "control (nothing): it doesn't", ((keys(("B", 24)), N24),), _acc_kill,
             _v_event("kill_onset", 3)),
    Mechanic("death", "a life is lost within 3 frames of the engine; control: none",
             ((keys(("R", 24)), N24), (N24, keys(("R", 24))), (N24, keys(("L", 24)))),
             _acc_death, _v_event("death_onset", 3)),
    Mechanic("GAME OVER", "last life lost: the GAME OVER banner within 3 frames of the "
             "engine; control: none",
             ((keys(("R", 32)), keys(("NONE", 32))), (keys(("NONE", 32)), keys(("R", 32))),
              (keys(("NONE", 32)), keys(("L", 32)))),
             _acc_over, _v_event("over_onset", 3), length=32),
    Mechanic("enemy fires", "a bunker or soldier fires: an enemy shot appears within 3 "
             "frames of the engine's (no key involved)", ((N24, N24),), _acc_enemy,
             _v_enemy, one_sided=True),
)
BY_NAME = {m.name: m for m in MECHANICS}


# --- readers: pixels -> what a player sees ------------------------------------------


@dataclass
class Look:
    """The sprites a world draws with, which the readers match."""

    hero: dict  # (name, facing) -> sprite
    shot: np.ndarray  # facing right
    enemy_shot: np.ndarray
    life: np.ndarray
    tally: int
    lives_right: bool

    @classmethod
    def of(cls, game: GunnerGame) -> Look:
        cast, art = game.theme.cast, game._art
        return cls(dict(art.hero), art.shot[1], art.enemy_shot, cast.life, int(cast.tally),
                   bool(cast.lives_right))

    def to_json(self) -> dict:
        return {"hero": {f"{n},{d}": s.tolist() for (n, d), s in self.hero.items()},
                "shot": self.shot.tolist(), "enemy_shot": self.enemy_shot.tolist(),
                "life": self.life.tolist(), "tally": self.tally,
                "lives_right": self.lives_right}

    @classmethod
    def from_json(cls, d: dict) -> Look:
        arr = lambda x: np.array(x, np.uint8)  # noqa: E731
        hero = {(k.split(",")[0], int(k.split(",")[1])): arr(v) for k, v in d["hero"].items()}
        return cls(hero, arr(d["shot"]), arr(d["enemy_shot"]), arr(d["life"]), d["tally"],
                   d["lives_right"])


def _match(frame: np.ndarray, spr: np.ndarray, x: int) -> np.ndarray:
    """For each top row y, the share of the sprite's opaque pixels the frame matches
    with the sprite's left edge at column x."""
    h, w = spr.shape
    H, W = frame.shape
    if x < 0 or x + w > W:
        return np.zeros(max(H - h + 1, 0))
    win = np.lib.stride_tricks.sliding_window_view(frame[:, x:x + w], (h, w))[:, 0]
    opaque = spr != TRANSPARENT
    return ((win == spr) & opaque).sum((1, 2)) / opaque.sum()


def read_hero(frame: np.ndarray, look: Look, threshold: float = 0.8):
    """(top row, facing) of the hero at its screen column, or None."""
    best, where = threshold, None
    for (_, facing), spr in look.hero.items():
        for x in (SCREEN_X - 1, SCREEN_X, SCREEN_X + 1):
            m = _match(frame, spr, x)
            if len(m) and m.max() >= best:
                best, where = m.max(), (int(m.argmax()), facing)
    return where


def _find(frame: np.ndarray, spr: np.ndarray) -> list[tuple[int, int]]:
    """(row, column) of every exact copy of a small sprite that can be seen: not where
    it merges into the same colour on both sides (a shot against ground of its colour
    is a stretch of ground, not a shot)."""
    h, w = spr.shape
    W = frame.shape[1]
    win = np.lib.stride_tricks.sliding_window_view(frame, (h, w))
    opaque = spr != TRANSPARENT
    hit = ((win == spr) | ~opaque).all((2, 3))
    out = []
    for y, x in np.argwhere(hit):
        left = x > 0 and (frame[y:y + h, x - 1] == spr[:, 0]).all()
        right = x + w < W and (frame[y:y + h, x + w] == spr[:, -1]).all()
        if not (left and right):
            out.append((int(y), int(x)))
    return out


def muzzle_shot(frame: np.ndarray, look: Look) -> bool:
    """A shot of yours just out of the gun: where a new one is drawn the frame it's fired
    (12 px ahead of the hero's left edge facing right, 7 px behind it facing left)."""
    for y, x in _find(frame, look.shot) + _find(frame, look.shot[:, ::-1]):
        if y >= 8 and (SCREEN_X + 8 <= x <= SCREEN_X + 16 or SCREEN_X - 12 <= x <= SCREEN_X - 4):
            return True
    return False


def read_lives(frame: np.ndarray, look: Look) -> int:
    """Lives icons, counted from the corner, as a player would see them: only the
    icon's pixels that differ from the background around its slot count (some worlds
    draw the icon partly in the sky's own colour)."""
    H, W = frame.shape
    h, w = look.life.shape
    opaque = look.life != TRANSPARENT
    n = 0
    for i in range(6):
        x = W - 5 - 4 * i if look.lives_right else 2 + 4 * i
        if x < 1 or x + w >= W:
            break
        ring = np.concatenate([frame[1, x - 1:x + w + 1], frame[2 + h, x - 1:x + w + 1],
                               frame[2:2 + h, x - 1], frame[2:2 + h, x + w]])
        bg = np.bincount(ring).argmax()
        shows = opaque & (look.life != bg)
        slot = frame[2:2 + h, x:x + w]
        drawn = shows.any() and (slot[shows] == look.life[shows]).mean() >= 0.8
        if drawn and (~opaque).any():  # and the gaps in its shape are background
            drawn = (slot[~opaque] == bg).mean() >= 0.5
        if drawn:
            n += 1
        else:
            break
    return n


def read_kills(frame: np.ndarray, look: Look) -> int:
    W = frame.shape[1]
    n = 0
    for k in range(48):
        x = 2 + 2 * (k % 24) if look.lives_right else W - 3 - 2 * (k % 24)
        n += int(frame[2 + 2 * (k // 24), x] == look.tally)
    return n


def read_scroll(prev: np.ndarray, cur: np.ndarray, most: int = 6) -> int:
    """How far the ground moved left (the camera right) from prev to cur, read off the
    lower rows, the hero's columns left out."""
    rows = slice(36, 64)
    keep = np.ones(prev.shape[1], bool)
    keep[SCREEN_X - 4:SCREEN_X + 12] = False
    best, shift = None, 0
    for s in sorted(range(-most, most + 1), key=abs):
        if s >= 0:
            a, b, k = cur[rows, :prev.shape[1] - s], prev[rows, s:], keep[s:] & keep[:keep.size - s]
        else:
            a, b, k = cur[rows, -s:], prev[rows, :s], keep[:s] & keep[-s:]
        miss = (a != b)[:, k].mean()
        if best is None or miss < best - 1e-9:
            best, shift = miss, s
    return shift


@dataclass
class Timeline:
    """What the readers saw in a run, frame by frame, measured from the prompt's last
    frame (`ref`)."""

    hero: list
    scroll: list
    muzzle: list
    enemy: list
    lives: list
    kills: list
    over: list
    ref_hero: object
    ref_lives: int
    ref_kills: int
    jump_onset: int | None = None
    peak_rise: int = 0
    shot_onsets: list = field(default_factory=list)
    enemy_onsets: list = field(default_factory=list)
    kill_onset: int | None = None
    death_onset: int | None = None
    over_onset: int | None = None
    scroll_total: int = 0

    @classmethod
    def read(cls, last_prompt: np.ndarray, frames: np.ndarray, look: Look) -> Timeline:
        prev = last_prompt
        t = cls([], [], [], [], [], [], [], read_hero(last_prompt, look),
                read_lives(last_prompt, look), read_kills(last_prompt, look))
        muzzle_prev = muzzle_shot(last_prompt, look)
        enemy_prev = len(_find(last_prompt, look.enemy_shot))
        for i, f in enumerate(frames):
            t.hero.append(read_hero(f, look))
            t.scroll.append(read_scroll(prev, f))
            m = muzzle_shot(f, look)
            t.muzzle.append(m)
            if m and not muzzle_prev:
                t.shot_onsets.append(i)
            muzzle_prev = m
            e = len(_find(f, look.enemy_shot))
            if e > enemy_prev:
                t.enemy_onsets.append(i)
            enemy_prev = e
            t.lives.append(read_lives(f, look))
            t.kills.append(read_kills(f, look))
            t.over.append(shows_game_over(f))
            prev = f
        t.scroll_total = int(sum(t.scroll))
        if t.ref_hero is not None:
            rises = [t.ref_hero[0] - h[0] if h else None for h in t.hero]
            t.jump_onset = _first([r is not None and r >= 4 for r in rises])
            t.peak_rise = max([r for r in rises if r is not None], default=0)

        def lasting(cond):  # true here and next frame (or at the last frame)
            n = len(cond)
            return _first([cond[i] and (i == n - 1 or cond[i + 1]) for i in range(n)])

        t.kill_onset = lasting([k > t.ref_kills for k in t.kills])
        t.death_onset = lasting([lv < t.ref_lives for lv in t.lives])
        t.over_onset = lasting(t.over)
        return t


# --- the set: find, save, load ------------------------------------------------------


@dataclass
class Scenario:
    mechanic: str
    pair: int  # which (plan, control) of the mechanic's
    prompt: np.ndarray  # (8, H, W)
    prompt_keys: list
    plan_keys: list
    control_keys: list
    plan: np.ndarray  # (L, H, W) the engine's frames
    control: np.ndarray
    look: Look
    truth: dict  # {"start": ..., "plan": ..., "control": ...} the engine's state


def _prompt(game: GunnerGame, bot: Gunner) -> tuple[np.ndarray, list[int]] | None:
    frames, ks = [game.render()], []
    for _ in range(PROMPT - 1):
        a = int(bot.act(game))
        frames.append(game.step(a))
        ks.append(C.from_gunner(a))
    if game.done or game.dying:
        return None
    return np.stack(frames), ks


def build(look: str = "classic", per: int = 16, seed: int = 0, max_games: int = 20000,
          log=print) -> list[Scenario]:
    """Play starts until every mechanic has `per` scenarios (one per start, the
    scarcest mechanic first, so common ones don't crowd out rare ones)."""
    rng = np.random.default_rng(seed)
    found: dict[str, list[Scenario]] = {m.name: [] for m in MECHANICS}
    for n in range(max_games):
        if all(len(v) >= per for v in found.values()):
            break
        game = GunnerGame(seed=int(rng.integers(2**31)), theme=look)
        bot = Gunner(np.random.default_rng(int(rng.integers(2**31))))
        random_hud(game, rng)
        if len(found["GAME OVER"]) < per and rng.random() < 0.3:
            game.lives, game._frame = 1, None
        skip(game, bot, int(rng.integers(0, 300)))
        for _ in range(8):  # several starts along one game
            skip(game, bot, int(rng.integers(8, 90)))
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
                        m.name, i, prompt, pkeys, plan, control, pf, cf, Look.of(game),
                        {"start": start, "plan": pt, "control": ct}))
                    break
        if n % 200 == 0:
            log(f"{n} games: " + ", ".join(f"{k} {len(v)}" for k, v in found.items()))
    return [s for m in MECHANICS for s in found[m.name][:per]]


def _try(m: Mechanic, game: GunnerGame, start: dict):
    for i, (plan, control) in enumerate(m.pairs):
        p = play(game.clone(), plan[:m.length])
        c = play(game.clone(), control[:m.length])
        if not m.accept(start, p[1], c[1]):
            continue
        # Keep it only if the event can be seen: the readers, on the engine's own
        # frames, must give the engine a pass. (A shot that hits a soldier point-blank
        # is never drawn; a kill past 48 has no room left on the tally.)
        last, look = game.render(), Look.of(game)
        ep, ec = Timeline.read(last, p[0], look), Timeline.read(last, c[0], look)
        ok_p, ok_c, _ = m.verdict(ep, ep, ec, ec)
        if ok_p and ok_c:
            return i, p, c
    return None


def save(scenarios: list[Scenario], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    L = max(len(s.plan) for s in scenarios)

    def pad(x):
        return np.concatenate([x, np.repeat(x[-1:], L - len(x), 0)]) if len(x) < L else x

    np.savez_compressed(
        out / "frames.npz",
        prompt=np.stack([s.prompt for s in scenarios]),
        plan=np.stack([pad(s.plan) for s in scenarios]),
        control=np.stack([pad(s.control) for s in scenarios]))
    meta = {"version": VERSION, "game": "gunner", "prompt": PROMPT,
            "mechanics": {m.name: m.question for m in MECHANICS},
            "scenarios": [{"mechanic": s.mechanic, "pair": s.pair, "length": len(s.plan),
                           "prompt_keys": s.prompt_keys, "plan_keys": s.plan_keys[:len(s.plan)],
                           "control_keys": s.control_keys[:len(s.plan)],
                           "look": s.look.to_json(), "truth": s.truth} for s in scenarios]}
    (out / "scenarios.json").write_text(json.dumps(meta))


def load(path: Path) -> list[Scenario]:
    meta = json.loads((path / "scenarios.json").read_text())
    z = np.load(path / "frames.npz")
    out = []
    for i, s in enumerate(meta["scenarios"]):
        L = s["length"]
        out.append(Scenario(s["mechanic"], s["pair"], z["prompt"][i], s["prompt_keys"],
                            s["plan_keys"], s["control_keys"], z["plan"][i][:L],
                            z["control"][i][:L], Look.from_json(s["look"]), s["truth"]))
    return out


# --- scoring ------------------------------------------------------------------------


def judge(s: Scenario, plan: np.ndarray, control: np.ndarray) -> dict:
    """A model's frames for a scenario's plan and control, against the engine's."""
    m = BY_NAME[s.mechanic]
    last = s.prompt[-1]
    mp, ep = Timeline.read(last, plan, s.look), Timeline.read(last, s.plan, s.look)
    mc, ec = Timeline.read(last, control, s.look), Timeline.read(last, s.control, s.look)
    ok_p, ok_c, note = m.verdict(mp, ep, mc, ec)
    seen = [h is not None for h in mp.hero]
    meant = [h is not None for h in ep.hero]
    return {"mechanic": s.mechanic, "plan": bool(ok_p), "control": bool(ok_c),
            "pass": bool(ok_p and ok_c), "note": note,
            "hero_kept": sum(a and b for a, b in zip(seen, meant, strict=True)),
            "hero_meant": sum(meant),
            "phantom": sum(x is not None and y is None for x, y in (
                (mc.kill_onset, ec.kill_onset), (mc.death_onset, ec.death_onset),
                (mc.over_onset, ec.over_onset)))}


def report(results: list[dict], title: str = "") -> str:
    lines = [f"### {title}" if title else "", "",
             "| mechanic | pass | plan right | control right | example |",
             "|---|---|---|---|---|"]
    for m in MECHANICS:
        rs = [r for r in results if r["mechanic"] == m.name]
        if not rs:
            continue
        n = len(rs)
        lines.append(f"| {m.name} | **{sum(r['pass'] for r in rs)}/{n}** | "
                     f"{sum(r['plan'] for r in rs)}/{n} | {sum(r['control'] for r in rs)}/{n} "
                     f"| {rs[0]['note']} |")
    kept = sum(r["hero_kept"] for r in results)
    meant = sum(r["hero_meant"] for r in results)
    total = sum(r["pass"] for r in results)
    phantom = sum(r["phantom"] for r in results)
    lines += ["", f"All: **{total}/{len(results)}** scenarios pass. Hero sprite drawn (80%+ "
              f"of its pixels right) where the engine has it: {kept / max(meant, 1):.1%} of "
              f"frames. Phantom kills, deaths or GAME OVERs in controls: {phantom}."]
    return "\n".join(lines)


def self_test(scenarios: list[Scenario]) -> str:
    """The readers against the engine's own state, on the engine's frames."""
    rows = {"hero found when visible": [0, 0], "hero row exact": [0, 0],
            "shot onsets = fired frames": [0, 0], "lives": [0, 0], "kills": [0, 0],
            "scroll total = camera move": [0, 0]}
    for s in scenarios:
        for side, frames in (("plan", s.plan), ("control", s.control)):
            t, tl = s.truth[side], Timeline.read(s.prompt[-1], frames, s.look)
            for i, h in enumerate(tl.hero):
                if t["visible"][i]:
                    rows["hero found when visible"][0] += h is not None
                    rows["hero found when visible"][1] += 1
                    if h is not None:
                        rows["hero row exact"][0] += h[0] == t["hero_y"][i]
                        rows["hero row exact"][1] += 1
            fired = [i for i, f in enumerate(t["fired"]) if f]
            rows["shot onsets = fired frames"][0] += tl.shot_onsets == fired
            rows["shot onsets = fired frames"][1] += 1
            rows["lives"][0] += sum(a == b for a, b in zip(tl.lives, t["lives"], strict=True))
            rows["lives"][1] += len(t["lives"])
            rows["kills"][0] += sum(a == min(b, 48) for a, b in zip(tl.kills, t["kills"],
                                                                    strict=True))
            rows["kills"][1] += len(t["kills"])
            rows["scroll total = camera move"][0] += tl.scroll_total == t["x"][-1] - s.truth[
                "start"]["x"]
            rows["scroll total = camera move"][1] += 1
    return "\n".join(f"{k}: {a}/{b} ({a / max(b, 1):.1%})" for k, (a, b) in rows.items())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=("build", "check"))
    p.add_argument("--look", default="classic", choices=("classic", "random"))
    p.add_argument("--per", type=int, default=16, help="scenarios per mechanic")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    path = ROOT / f"gunner-{a.look}"
    if a.command == "build":
        scenarios = build(a.look, a.per, a.seed)
        save(scenarios, path)
        print(f"{len(scenarios)} scenarios -> {path}")
    scenarios = load(path)
    print(self_test(scenarios))
    engine = [judge(s, s.plan, s.control) for s in scenarios]
    print(report(engine, "the engine against itself (must be all pass)"))
    blind = [judge(s, s.control, s.control) for s in scenarios]
    print(report(blind, "a model that ignores the keys (plays the control both times)"))


if __name__ == "__main__":
    main()
