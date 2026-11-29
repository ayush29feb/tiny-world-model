"""The explorer's mechanics benchmark: given the same start and the same keys, does a
model walk, turn, collect and remember the way the real game does? (The shared part
-- scenarios, plan vs control, saving, scoring -- is games/bench.py.)

    python -m games.explore.bench build --look classic   # -> benchmarks/explore-classic
    python -m games.explore.bench check --look random

Mechanics (16 scenarios each): walking each way (the view scrolls as far as the
engine's, facing that way), bumping into water/trees/rock (turn only, no scroll), a
2-frame tap carrying a whole tile (the step in progress is hidden state), a key
pressed mid-step being ignored, collecting gold and diamonds (the tally under the
minimap gains a pixel on the engine's frame), fog lifting on the minimap as you walk
into it, coming back to where you started (the view is what was there), and the A
and B buttons doing nothing (models of several games only).

**Readers:** the explorer is always drawn on the view's middle tile, so its facing is
read by matching the world's four explorer sprites there; the view's scroll by the
shift that best lines a frame up with the one before; treasure off the tally rows;
fog off the minimap. Every number comes from pixels, so engine and model frames go
through the same code; `self_test` checks them against the engine's state.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from games import bench as core
from games import controller as C
from games.bench import PROMPT, Mechanic, Scenario, first, keys
from games.explore.bots import Explorer
from games.explore.game import STEP, Action, ExploreConfig, ExploreGame, Loot
from games.explore.rollout import walk
from games.palette import TRANSPARENT

NAME = "explore"
OWN_ACTIONS = len(Action)  # NOOP, UP, DOWN, LEFT, RIGHT
to_own = C.to_explore  # controller key -> this game's action

_C = ExploreConfig()
TILE = _C.tile
VIEW = _C.view * _C.tile  # 64: columns [0, 64) are the view, the panel the rest
ME = VIEW // 2  # the explorer's tile starts here, both ways
MAP_LEFT = VIEW + 1  # the minimap's first column
MAP_W = 31  # minimap tiles across (odd, so you're in the middle)
MAP_H = 57
TALLY_TOP = _C.height - _C.tally_rows
DIRS = {"U": Action.UP, "D": Action.DOWN, "L": Action.LEFT, "R": Action.RIGHT}
NAMES = {Action.UP: "up", Action.DOWN: "down", Action.LEFT: "left", Action.RIGHT: "right"}
OPPOSITE = {"U": "D", "D": "U", "L": "R", "R": "L"}
ACROSS = {"U": "L", "D": "R", "L": "D", "R": "U"}  # a direction at right angles


# --- what the engine did ------------------------------------------------------------


def play(game: ExploreGame, plan: list[int]) -> tuple[np.ndarray, dict]:
    """Play `plan` (controller keys) on `game` (changed): frames, and the engine's
    state after each one."""
    frames, t = [], {k: [] for k in ("px", "py", "x", "y", "facing", "moving", "gold",
                                     "diamonds", "explored")}
    for k in plan:
        frames.append(game.step(C.to_explore(k)))
        px, py = game.position
        t["px"].append(int(px))
        t["py"].append(int(py))
        t["x"].append(game.x)
        t["y"].append(game.y)
        t["facing"].append(NAMES[game.facing])
        t["moving"].append(game.moving is not None)
        t["gold"].append(game.gold)
        t["diamonds"].append(game.diamonds)
        t["explored"].append(len(game.explored))
    return np.stack(frames), t


def state(game: ExploreGame) -> dict:
    px, py = game.position
    return {"px": int(px), "py": int(py), "x": game.x, "y": game.y,
            "facing": NAMES[game.facing], "moving": game.moving is not None,
            "step_frames": game.config.step_frames, "gold": game.gold,
            "diamonds": game.diamonds, "explored": len(game.explored),
            "blocked": {d: bool(game.blocked(game.x + STEP[a][0], game.y + STEP[a][1]))
                        for d, a in DIRS.items()}}


# --- readers ------------------------------------------------------------------------


@dataclass
class Look:
    """The sprites and colours a map draws with, which the readers match."""

    explorer: dict  # facing name -> 8 x 8 sprite
    gold: int  # tally colours
    diamond: int
    fog: int

    @classmethod
    def of(cls, game: ExploreGame) -> Look:
        th = game.theme
        return cls(dict(th.explorer), int(th.loot_color[Loot.GOLD]),
                   int(th.loot_color[Loot.DIAMOND]), int(th.fog))

    def to_json(self) -> dict:
        return {"explorer": {k: v.tolist() for k, v in self.explorer.items()},
                "gold": self.gold, "diamond": self.diamond, "fog": self.fog}

    @classmethod
    def from_json(cls, d: dict) -> Look:
        return cls({k: np.array(v, np.uint8) for k, v in d["explorer"].items()}, d["gold"],
                   d["diamond"], d["fog"])


def read_facing(frame: np.ndarray, look: Look, threshold: float = 0.8) -> str | None:
    """Which way the explorer on the middle tile faces, or None if no explorer sprite
    is drawn there."""
    tile = frame[ME:ME + TILE, ME:ME + TILE]
    best, facing = threshold, None
    for name, spr in look.explorer.items():
        opaque = spr != TRANSPARENT
        score = (tile[opaque] == spr[opaque]).mean()
        if score >= best:
            best, facing = score, name
    return facing


_SHIFTS = [(0, 0)] + [s for d in (1, 2, 3, 4) for s in ((d, 0), (-d, 0), (0, d), (0, -d))]


def read_scroll(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """How far the view moved from frame a to b, in world pixels: the (dx, dy) with
    b[y, x] == a[y + dy, x + dx] for the most pixels, the explorer's tile left out."""
    m = 4
    va, vb = a[:, :VIEW], b[:, :VIEW]
    keep = np.ones((VIEW - 2 * m, VIEW - 2 * m), bool)
    keep[ME - m:ME + TILE - m, ME - m:ME + TILE - m] = False
    best, err = (0, 0), None
    for dx, dy in _SHIFTS:
        diff = vb[m:-m, m:-m] != va[m + dy:VIEW - m + dy, m + dx:VIEW - m + dx]
        e = diff[keep].mean()
        if err is None or e < err - 1e-9:
            best, err = (dx, dy), e
    return best


def read_tally(frame: np.ndarray, look: Look) -> tuple[int, int]:
    """(gold, diamonds) on the tally under the minimap."""
    rows = frame[TALLY_TOP:, MAP_LEFT:MAP_LEFT + MAP_W]
    return int((rows == look.gold).sum()), int((rows == look.diamond).sum())


def read_fog(frame: np.ndarray, look: Look) -> int:
    """Minimap tiles still fogged."""
    return int((frame[:MAP_H, MAP_LEFT:MAP_LEFT + MAP_W] == look.fog).sum())


def view_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Share of view pixels two frames agree on, the explorer's tile left out."""
    keep = np.ones((VIEW, VIEW), bool)
    keep[ME:ME + TILE, ME:ME + TILE] = False
    return float((a[:, :VIEW] == b[:, :VIEW])[keep].mean())


@dataclass
class Timeline:
    facing: list
    scroll: list
    gold: list
    diamonds: list
    fog: list
    ref_facing: str | None
    ref_gold: int
    ref_diamonds: int
    ref_fog: int
    last: np.ndarray  # the final frame
    scroll_total: tuple = (0, 0)
    farthest: int = 0  # the farthest the view got from where it started, in px
    gold_onset: int | None = None
    diamond_onset: int | None = None
    fog_change: int = 0

    @classmethod
    def read(cls, last_prompt: np.ndarray, frames: np.ndarray, look: Look) -> Timeline:
        g0, d0 = read_tally(last_prompt, look)
        t = cls([], [], [], [], [], read_facing(last_prompt, look), g0, d0,
                read_fog(last_prompt, look), frames[-1])
        prev, x, y = last_prompt, 0, 0
        for f in frames:
            t.facing.append(read_facing(f, look))
            s = read_scroll(prev, f)
            t.scroll.append(s)
            x, y = x + s[0], y + s[1]
            t.farthest = max(t.farthest, abs(x) + abs(y))
            g, d = read_tally(f, look)
            t.gold.append(g)
            t.diamonds.append(d)
            t.fog.append(read_fog(f, look))
            prev = f
        t.scroll_total = (x, y)
        n = len(frames)

        def lasting(cond):  # true here and on the next frame (or the last frame)
            return first([cond[i] and (i == n - 1 or cond[i + 1]) for i in range(n)])

        t.gold_onset = lasting([g > t.ref_gold for g in t.gold])
        t.diamond_onset = lasting([d > t.ref_diamonds for d in t.diamonds])
        t.fog_change = t.fog[-1] - t.ref_fog
        return t

    @property
    def facing_end(self):
        return self.facing[-1]


def read(last_prompt: np.ndarray, frames: np.ndarray, look: Look) -> Timeline:
    return Timeline.read(last_prompt, frames, look)


# --- the mechanics ------------------------------------------------------------------


def _moved(t, start) -> tuple[int, int]:
    return t["x"][-1] - start["x"], t["y"][-1] - start["y"]


def _nothing_taken(start, *ts) -> bool:
    return all(t["gold"][-1] == start["gold"] and t["diamonds"][-1] == start["diamonds"]
               for t in ts)


def _still(start, t) -> bool:
    return _moved(t, start) == (0, 0) and not any(t["moving"])


def _acc_walk(d):
    dx, dy = STEP[DIRS[d]]

    def accept(s, p, c):
        mx, my = _moved(p, s)
        return (not s["moving"] and mx * dx + my * dy >= 2 and (mx, my) != (0, 0)
                and _still(s, c) and _nothing_taken(s, p, c))
    return accept


def _acc_bump(s, p, c):
    face = p["facing"][-1]
    return (not s["moving"] and _still(s, p) and face != s["facing"] and _still(s, c)
            and c["facing"][-1] == s["facing"])


def _acc_tap(s, p, c):
    mx, my = _moved(p, s)
    return (not s["moving"] and abs(mx) + abs(my) == 1 and _still(s, c)
            and _nothing_taken(s, p, c))


def _acc_ignored(s, p, c):
    mx, my = _moved(p, s)
    return (not s["moving"] and abs(mx) + abs(my) == 1 and p["px"] == c["px"]
            and p["py"] == c["py"] and p["facing"] == c["facing"] and _nothing_taken(s, p, c))


def _acc_take(kind, most=20):
    def accept(s, p, c):
        t = first([v > s[kind] for v in p[kind]])
        other = "gold" if kind == "diamonds" else "diamonds"
        return (t is not None and t <= most and p[other][-1] == s[other] and _still(s, c)
                and _nothing_taken(s, c))
    return accept


def _acc_fog(s, p, c):
    return (not s["moving"] and p["explored"][-1] - s["explored"] >= 18 and _still(s, c)
            and _nothing_taken(s, p, c))


def _acc_back(s, p, c):
    far = max(abs(x - s["x"]) + abs(y - s["y"]) for x, y in zip(p["x"], p["y"], strict=True))
    return (not s["moving"] and far >= 2 and _moved(p, s) == (0, 0) and not p["moving"][-1]
            and _still(s, c) and _nothing_taken(s, p, c))


def _acc_buttons(s, p, c):
    return not s["moving"] and p == c


def _close(a, b, tol):
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def _v_walk(mp, ep, mc, ec):
    (mx, my), (ex, ey) = mp.scroll_total, ep.scroll_total
    tol = max(4, 0.25 * (abs(ex) + abs(ey)))
    ok_p = (np.sign(mx) == np.sign(ex) and np.sign(my) == np.sign(ey)
            and _close((mx, my), (ex, ey), tol) and mp.facing_end == ep.facing_end)
    ok_c = _close(mc.scroll_total, ec.scroll_total, 2) and mc.facing_end == ec.facing_end
    return ok_p, ok_c, f"scroll {mp.scroll_total} vs {ep.scroll_total}, facing " \
        f"{mp.facing_end} vs {ep.facing_end}"


def _v_turn_only(mp, ep, mc, ec):
    ok_p = mp.facing_end == ep.facing_end and _close(mp.scroll_total, ep.scroll_total, 2)
    ok_c = mc.facing_end == ec.facing_end and _close(mc.scroll_total, ec.scroll_total, 2)
    return ok_p, ok_c, f"facing {mp.facing_end} vs {ep.facing_end}, scroll {mp.scroll_total}"


def _v_exact(mp, ep, mc, ec):
    ok_p = _close(mp.scroll_total, ep.scroll_total, 2) and mp.facing_end == ep.facing_end
    ok_c = _close(mc.scroll_total, ec.scroll_total, 2) and mc.facing_end == ec.facing_end
    return ok_p, ok_c, f"scroll {mp.scroll_total} vs {ep.scroll_total}"


def _v_take(attr):
    def verdict(mp, ep, mc, ec):
        om, oe = getattr(mp, attr), getattr(ep, attr)
        ok_p = om is not None and oe is not None and abs(om - oe) <= 2
        return ok_p, getattr(mc, attr) is None, f"at {om} vs {oe}"
    return verdict


def _v_fog(mp, ep, mc, ec):
    m, e = mp.fog_change, ep.fog_change
    ok_p = m < 0 and abs(m - e) <= max(4, 0.35 * abs(e))
    return ok_p, abs(mc.fog_change - ec.fog_change) <= 3, f"fog {m:+d} vs {e:+d} tiles"


def _v_back(mp, ep, mc, ec):
    agree = view_agreement(mp.last, ep.last)
    ok_p = agree >= 0.9 and mp.farthest >= ep.farthest // 2
    ok_c = view_agreement(mc.last, ec.last) >= 0.9
    return ok_p, ok_c, f"view back {agree:.0%} as it was, went {mp.farthest} of {ep.farthest} px"


def _each_way(make):
    return tuple(make(d) for d in DIRS)


def _back_pairs(s):
    sf = s["step_frames"]
    k = max(2, min(4, 32 // (2 * sf)))
    return tuple((keys((d, k * sf), (OPPOSITE[d], k * sf), ("NONE", 32 - 2 * k * sf))
                  if 2 * k * sf <= 32 else keys(("NONE", 32)), keys(("NONE", 32)))
                 for d in DIRS)


N24 = keys(("NONE", 24))
MECHANICS = (
    *(Mechanic(f"walk {NAMES[a]}", f"hold {NAMES[a]}: the view scrolls as far as the "
               "engine's (25%) and the explorer faces that way; control: still",
               ((keys((d, 24)), N24),), _acc_walk(d), _v_walk) for d, a in DIRS.items()),
    Mechanic("bump: turn only", "press toward water, a tree or rock: the explorer turns "
             "to face it and the view doesn't move", _each_way(lambda d: (keys((d, 24)), N24)),
             _acc_bump, _v_turn_only),
    Mechanic("tap: a whole tile", "a 2-frame tap carries the step through: exactly one "
             "tile of scroll (+-2 px), however long the step takes",
             _each_way(lambda d: (keys((d, 2), ("NONE", 22)), N24)), _acc_tap, _v_exact),
    Mechanic("keys ignored mid-step", "a second direction pressed during a step changes "
             "nothing: one tile the first way, facing it",
             _each_way(lambda d: (keys((d, 2), (ACROSS[d], 2), ("NONE", 20)),
                                  keys((d, 2), ("NONE", 22)))), _acc_ignored, _v_exact),
    Mechanic("gold", "walk onto gold: the tally gains a gold pixel within 2 frames of "
             "the engine's; control: it doesn't", _each_way(lambda d: (keys((d, 24)), N24)),
             _acc_take("gold"), _v_take("gold_onset")),
    Mechanic("diamond", "walk onto a diamond: the tally gains a diamond pixel within 2 "
             "frames; control: it doesn't", _each_way(lambda d: (keys((d, 24)), N24)),
             _acc_take("diamonds"), _v_take("diamond_onset")),
    Mechanic("fog lifts", "walk into unexplored ground: the minimap's fog shrinks as much "
             "as the engine's (35%); control: it doesn't",
             _each_way(lambda d: (keys((d, 24)), N24)), _acc_fog, _v_fog),
    Mechanic("come back: same world", "walk 2-4 tiles away and back: the view is 90%+ "
             "what the engine shows (what was there before)", _back_pairs, _acc_back,
             _v_back, length=32),
    Mechanic("A/B do nothing", "press A then B: nothing moves or turns (models of "
             "several games only)", ((keys(("A", 12), ("B", 12)), N24),), _acc_buttons,
             _v_exact, controller_only=True),
)


# --- building the set ---------------------------------------------------------------


def _prompt(game: ExploreGame, bot: Explorer) -> tuple[np.ndarray, list[int]]:
    frames, ks = [game.render()], []
    for _ in range(PROMPT - 1):
        a = int(bot.act(game))
        frames.append(game.step(a))
        ks.append(C.from_explore(a))
    return np.stack(frames), ks


def _try(m: Mechanic, game: ExploreGame, start: dict):
    pairs = m.pairs(start) if callable(m.pairs) else m.pairs
    for i, (plan, control) in enumerate(pairs):
        p = play(game.clone(), plan[:m.length])
        c = play(game.clone(), control[:m.length])
        if m.accept(start, p[1], c[1]) and core.visible(
                m, game.render(), Look.of(game), read, p[0], c[0]):
            return plan[:m.length], control[:m.length], p, c, i
    return None


def build(look: str = "classic", per: int = 16, seed: int = 0, max_games: int = 20000,
          log=print) -> list[Scenario]:
    """Play starts until every mechanic has `per` scenarios (one per start, the
    scarcest mechanic first)."""
    rng = np.random.default_rng(seed)
    found: dict[str, list[Scenario]] = {m.name: [] for m in MECHANICS}
    for n in range(max_games):
        if all(len(v) >= per for v in found.values()):
            break
        game = ExploreGame(seed=int(rng.integers(2**31)), theme=look)
        walk(game, rng, int(rng.integers(0, 601)))
        bot = Explorer(np.random.default_rng(int(rng.integers(2**31))))
        for _ in range(8):  # several starts along one map
            for _ in range(int(rng.integers(0, 40))):
                game.step(bot.act(game))
            prompt, pkeys = _prompt(game, bot)
            if game.moving is not None:  # start standing, so the plan's keys count
                continue
            start = state(game)
            for m in sorted(MECHANICS, key=lambda m: len(found[m.name])):
                if len(found[m.name]) >= per:
                    continue
                hit = _try(m, game, start)
                if hit is not None:
                    plan, control, (pf, pt), (cf, ct), i = hit
                    found[m.name].append(Scenario(
                        m.name, i, prompt, pkeys, plan, control, pf, cf, Look.of(game),
                        {"start": start, "plan": pt, "control": ct}))
                    break
        if n % 100 == 0:
            log(f"{n} maps: " + ", ".join(f"{k} {len(v)}" for k, v in found.items()))
    return [s for m in MECHANICS for s in found[m.name][:per]]


# --- scoring hooks ------------------------------------------------------------------


def diagnostics(mp, ep, mc, ec) -> dict:
    """Over a whole set: the explorer drawn facing the engine's way, and treasure
    collected in controls where the engine collected none."""
    right = sum(a == b for a, b in zip(mp.facing + mc.facing, ep.facing + ec.facing,
                                       strict=True) if b is not None)
    return {"facing_right": right,
            "facing_meant": sum(b is not None for b in ep.facing + ec.facing),
            "phantom": sum(x is not None and y is None for x, y in (
                (mc.gold_onset, ec.gold_onset), (mc.diamond_onset, ec.diamond_onset)))}


def summary(t: dict) -> str:
    return (f"Explorer drawn facing the engine's way: "
            f"{t.get('facing_right', 0) / max(t.get('facing_meant', 0), 1):.1%} of frames. "
            f"Phantom treasure in controls: {t.get('phantom', 0):.0f}.")


def self_test(scenarios: list[Scenario]) -> str:
    """The readers against the engine's own state, on the engine's frames."""
    rows = {"facing": [0, 0], "scroll total = position change": [0, 0],
            "gold tally": [0, 0], "diamond tally": [0, 0]}
    cap = MAP_W * _C.tally_rows
    for s in scenarios:
        for side, frames in (("plan", s.plan), ("control", s.control)):
            t, tl = s.truth[side], Timeline.read(s.prompt[-1], frames, s.look)
            rows["facing"][0] += sum(a == b for a, b in zip(tl.facing, t["facing"], strict=True))
            rows["facing"][1] += len(t["facing"])
            moved = (t["px"][-1] - s.truth["start"]["px"], t["py"][-1] - s.truth["start"]["py"])
            rows["scroll total = position change"][0] += tl.scroll_total == moved
            rows["scroll total = position change"][1] += 1
            both = min(cap, t["gold"][-1] + t["diamonds"][-1]) == t["gold"][-1] + t["diamonds"][-1]
            if both:  # the tally isn't full
                rows["gold tally"][0] += sum(a == b for a, b in zip(tl.gold, t["gold"],
                                                                    strict=True))
                rows["gold tally"][1] += len(t["gold"])
                rows["diamond tally"][0] += sum(a == b for a, b in zip(
                    tl.diamonds, t["diamonds"], strict=True))
                rows["diamond tally"][1] += len(t["diamonds"])
    return "\n".join(f"{k}: {a}/{b} ({a / max(b, 1):.1%})" for k, (a, b) in rows.items())


def load(path) -> list[Scenario]:
    return core.load(path)


if __name__ == "__main__":
    core.main(sys.modules[__name__])
