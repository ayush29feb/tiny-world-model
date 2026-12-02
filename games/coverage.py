"""What the training clips actually show: for each game in the mix, how many clips
contain each event (a shot fired, a kill, a life lost, treasure taken, ...).

    python -m games.coverage                      # every game in the mix, 600 clips each
    python -m games.coverage --games gunner --clips 2000 --json out.json
    python -m games.coverage --games dungeon --look classic --clips 3000

The clips are `games.mixed.game_clips`' own stream, unchanged (same seed, same
clips); the only addition is a watcher on the recorded game's `step` that compares
the game's state before and after each of the 32 recorded steps. Events are read
generically off that state, so a new game is covered without code here: a list or
set that grows (`bullets`, `soldiers`, `collected`, `visited`) is an event named
after it, and so are the counters and flags every arcade game has (`lives` down,
`tally` up, `dying`, `done`, `invulnerable`). `NAMES` gives the ones seen so far
readable names; others print under their attribute's name. A few mechanics are not a
counter, so they are read from positions and keys (`_dungeon`: walking each way, a wall
stopping you, strafing, which doorway, coming back), as the mechanics benchmarks name them.

Bots that look ahead clone the game; the watcher logs only the recorded game itself.
Pure numpy, like the rest of games/.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections import Counter
from multiprocessing import get_context

import numpy as np

from games import controller as C
from games import mixed as M

# Raw event -> readable name. Raw names: "<collection>+" when a list/set/dict grows,
# "<counter>+/-" when a counter moves, and the derived ones in `_events`.
NAMES = {
    "bullets+": "you fire", "shots+": "you fire",
    "enemy_bullets+": "enemy fires", "enemy_shots+": "enemy fires",
    "soldiers+": "soldier appears", "planes+": "plane appears",
    "monsters+": "monster appears", "sent+": "soldier sent",
    "kills+": "kill", "killed+": "kill", "wrecked+": "turret wrecked",
    "turret_hits+": "bunker hit", "blasts+": "explosion",
    "lives-": "life lost", "dying": "death (blast starts)", "done": "GAME OVER",
    "blinking": "respawn blinking", "tally+": "points scored",
    "explored+": "new ground revealed", "gold+": "gold collected",
    "diamond+": "diamond collected", "taken+": "gem taken",
    "gone+": "item taken or destroyed", "visited+": "new room entered",
    "room~": "room change", "waved+": "wave arrives", "passed+": "pillar passed",
    "best+": "new furthest lane", "row+": "hop forward", "row-": "hop back",
    "col~": "hop sideways", "jump": "jump (leaves ground going up)",
    "fall": "falls off an edge", "flap": "flap", "moved": "takes a step",
    "facing~": "turns", "B": "B pressed", "A": "A pressed",
    "B no shot": "B pressed, nothing fired",  # a press: the frame it goes down
    "A held": "A held", "back": "back into the room just left",
    "back in clip": "come back: out a doorway and back, in the clip",
    "monster awake": "monster awake in the room", "sliding": "room sliding in",
}
SHOT_LISTS = ("bullets", "shots")  # the player's own shots, where a game has them
SKIP = {"tick", "seed", "x", "y", "vx", "vy", "fx", "cam", "travel", "progress",
        "cooldown", "hop_t", "turn_wait", "awake_in", "slide", "slide_dir",
        "flapped", "last_key", "heading", "base", "on_ground", "running", "invulnerable",
        "dying", "done", "facing", "rx", "ry", "row", "col", "found", "lives",
        "tally", "kills", "passed", "best", "safe", "safe_spot", "slide_from", "collected",
        "from_x", "from_y"}
DIRS = {C.UP: "up", C.DOWN: "down", C.LEFT: "left", C.RIGHT: "right"}
STEPS = {C.UP: (0, -1), C.DOWN: (0, 1), C.LEFT: (-1, 0), C.RIGHT: (1, 0)}


def snapshot(g) -> dict:
    """The game's state as numbers: plain attributes as they are, collections by size."""
    s = {}
    for k, v in vars(g).items():
        if k.startswith("_") or callable(v):
            continue
        if isinstance(v, (list, set, dict, tuple)):
            s[k] = len(v)
        elif isinstance(v, (bool, int, float, np.integer, np.floating, np.bool_)):
            s[k] = float(v)
        elif hasattr(v, "value"):  # an enum, e.g. the explorer's facing
            s[k] = float(v.value)
    if hasattr(g, "turret_hits"):
        s["turret_hits"] = float(sum(g.turret_hits.values()))
    if hasattr(g, "found"):
        kinds = Counter(int(x) for x in g.found)
        s["gold"], s["diamond"] = kinds.get(1, 0), kinds.get(2, 0)
    if hasattr(g, "slide_from"):  # the dungeon: the room left at the last doorway
        s["from_x"], s["from_y"] = map(float, g.slide_from)
    return s


def _dungeon(a: dict, b: dict, key: int) -> set[str]:
    """The dungeon benchmark's mechanics in one step (games/dungeon_bench.py): walking
    each way, a wall or block stopping you, strafing (A held: moved, facing kept), which
    doorway, and stepping back into the room just left."""
    ev = set()
    d, btn_a, _ = C.parts(key)
    if btn_a:
        ev.add("A held")
    if b["slide"]:
        ev.add("sliding")
    if b["monsters"] and not b["awake_in"]:
        ev.add("monster awake")
    if (a["rx"], a["ry"]) != (b["rx"], b["ry"]):
        ev.add(f"doorway {DIRS[int(b['slide_dir'])]}")
        if (b["rx"], b["ry"]) == (a["from_x"], a["from_y"]):
            ev.add("back")
    elif d != C.NONE and not (a["slide"] or a["dying"] or a["done"]) \
            and b["lives"] == a["lives"]:  # a hit ends the step before or after the move
        dx, dy = STEPS[d]
        if (b["x"] - a["x"]) * dx + (b["y"] - a["y"]) * dy > 0:
            ev.add(f"walk {DIRS[d]}")
            if btn_a and d != b["facing"]:
                ev.add("strafe")
        else:
            ev.add("wall stops you")
    return ev


def _events(a: dict, b: dict, key: int, last: int = 0) -> set[str]:
    """What happened in one step, from the state before (a) and after (b), with
    controller key `key` held after `last`. Buttons act on the press, so "A" and "B"
    are presses: the frame the button goes down."""
    ev = set()
    for k, v in b.items():
        if k in SKIP or k not in a:
            continue
        if v > a[k]:
            ev.add(f"{k}+")
    up = lambda k: k in a and b[k] > a[k]  # noqa: E731
    down = lambda k: k in a and b[k] < a[k]  # noqa: E731
    changed = lambda k: k in a and b[k] != a[k]  # noqa: E731
    if down("lives"):
        ev.add("lives-")
    for k in ("tally", "kills", "passed", "best"):
        if up(k):
            ev.add(f"{k}+")
    if a.get("dying", 0) == 0 and b.get("dying", 0) > 0:
        ev.add("dying")
    if not a.get("done", 0) and b.get("done", 0):
        ev.add("done")
    if b.get("invulnerable", 0) > 0:
        ev.add("blinking")
    if changed("facing"):
        ev.add("facing~")
    if "rx" in a and (changed("rx") or changed("ry")):
        ev.add("room~")
    if "row" in a:
        if up("row"):
            ev.add("row+")
        if down("row"):
            ev.add("row-")
        if changed("col"):
            ev.add("col~")
    if a.get("on_ground") and not b.get("on_ground", 1):
        ev.add("jump" if b.get("vy", 0) < 0 else "fall")
    if b.get("flapped"):
        ev.add("flap")
    if "progress" in a and (changed("x") or changed("y")):
        ev.add("moved")
    if "from_x" in a:
        ev |= _dungeon(a, b, key)
    _, btn_a, btn_b = C.parts(key)
    _, was_a, was_b = C.parts(last)
    if btn_a and not was_a:
        ev.add("A")
    if btn_b and not was_b:
        ev.add("B")
        shots = [k for k in SHOT_LISTS if k in a]
        if shots and not any(up(k) for k in shots) and not a.get("dying", 0) \
                and not a.get("done", 0):
            ev.add("B no shot")
    return ev


class _Watch:
    """Installed on the recorded game after its warmup: logs each step's events."""

    def __init__(self) -> None:
        self.game = None
        self.log: list[set[str]] = []

    def install(self, game) -> None:
        self.game, self.log = game, []
        self.key = self.last = C.key()  # recording lets go of the lead-in's buttons
        cls_step = type(game).step
        watch = self

        def step(self, action, *args, **kwargs):
            if self is not watch.game:  # a bot's clone looking ahead
                return cls_step(self, action, *args, **kwargs)
            before = snapshot(self)
            out = cls_step(self, action, *args, **kwargs)
            watch.log.append(_events(before, snapshot(self), watch.key, watch.last))
            return out

        game.step = step.__get__(game)


def _clip_events(log: list[set[str]]) -> list[set[str]]:
    """Events that need the clip before them: "back in clip" is a step back into the
    room just left when the doorway out of it was also in the clip, so the model saw
    the room it should draw again (the benchmark's "come back")."""
    out = False
    for s in log:
        if "back" in s and out:
            s.add("back in clip")
        out = out or "room~" in s
    return log


def game_events(name: str, seed: int = 0, clips: int = 600, clip_len: int = 32,
                random_keys: float = 0.5, look: str = "random",
                ) -> list[tuple[M.Clip, list[set[str]]]]:
    """`clips` clips of `name` exactly as the training stream makes them (in `look`),
    each with one set of events per recorded step."""
    watch = _Watch()
    entry = M.REGISTRY[name]

    def warmup(game, bot, rng):
        entry.warmup(game, bot, rng)
        watch.install(game)

    def to_game(k):
        watch.last, watch.key = watch.key, k
        return entry.to_game(k)

    patched = dataclasses.replace(entry, warmup=warmup, to_game=to_game)
    old = M.REGISTRY[name]
    M.REGISTRY[name] = patched
    try:
        stream = M.game_clips(name, seed, clip_len, random_keys, look=look)
        out = []
        for _ in range(clips):
            clip = next(stream)
            assert len(watch.log) == clip_len, (name, len(watch.log))
            out.append((clip, _clip_events(watch.log)))
        return out
    finally:
        M.REGISTRY[name] = old


def summarise(name: str, clips: list[tuple[M.Clip, list[set[str]]]]) -> list[dict]:
    """Per event: share of clips with it (all / bot / random keys), and how often."""
    n = len(clips)
    bot = [c for c in clips if not c[0].random]
    rnd = [c for c in clips if c[0].random]
    names = sorted({e for _, log in clips for s in log for e in s})
    rows = []
    for e in names:
        has = lambda cs, e=e: sum(any(e in s for s in log) for _, log in cs)  # noqa: E731
        steps = sum(e in s for _, log in clips for s in log)
        rows.append({
            "game": name, "event": NAMES.get(e, e), "raw": e,
            "clips": has(clips) / n,
            "bot": has(bot) / max(len(bot), 1), "random": has(rnd) / max(len(rnd), 1),
            "per_clip": steps / n,
        })
    rows.sort(key=lambda r: -r["clips"])
    return rows


def _run(args):
    name, seed, clips, look = args
    return summarise(name, game_events(name, seed, clips, look=look))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--games", default="all", help='"all" or e.g. "explore+gunner"')
    p.add_argument("--clips", type=int, default=600, help="clips per game")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--look", default="random",
                   help='every world in this look, e.g. "classic" (default: the mix\'s random)')
    p.add_argument("--json", help="also write every row here")
    a = p.parse_args()
    names = M.parse(a.games)
    with get_context("spawn").Pool(min(len(names), 8)) as pool:
        tables = pool.map(_run, [(n, a.seed, a.clips, a.look) for n in names])
    for name, rows in zip(names, tables, strict=True):
        print(f"\n## {name}, {a.look} look ({a.clips} clips: half bot, half random keys)\n")
        print("| event | clips with it | bot clips | random-key clips | per clip |")
        print("|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['event']} | {r['clips']:.1%} | {r['bot']:.1%} | {r['random']:.1%} "
                  f"| {r['per_clip']:.2f} |")
    if a.json:
        with open(a.json, "w") as f:
            json.dump([r for rows in tables for r in rows], f, indent=1)


if __name__ == "__main__":
    main()
