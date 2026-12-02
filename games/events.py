"""What happened in a step of a game, read off its state: the events behind
`games.coverage` (what share of clips shows each) and `games.mixed`'s `keep` (keeping
more of the clips that show rare ones).

`snapshot(game)` turns a game's state into numbers; `step_events(before, after, key,
last)` names what changed in one step. Events are read generically off that state, so
a new game is covered without code here: a list or set that grows (`bullets`,
`soldiers`, `collected`, `visited`) is an event named after it, and so are the counters
and flags every arcade game has (`lives` down, `tally` up, `dying`, `done`,
`invulnerable`). `NAMES` gives the ones seen so far readable names; others go by their
raw name. A few mechanics are not a counter, so they are read from positions and keys
(`dungeon`: walking each way, a wall stopping you, strafing, which doorway, coming
back), as the mechanics benchmarks name them; `clip_events` adds the ones that need the
steps before them. Pure numpy.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from games import controller as C

# Raw event -> readable name. Raw names: "<collection>+" when a list/set/dict grows,
# "<counter>+/-" when a counter moves, and the derived ones in `step_events`.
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
    "back in clip": "come back", "strafe held": "strafe held",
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
STRAFE_HELD = 8  # strafing steps in a row that make a "strafe held"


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


def dungeon(a: dict, b: dict, key: int) -> set[str]:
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


def step_events(a: dict, b: dict, key: int, last: int = 0) -> set[str]:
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
        ev |= dungeon(a, b, key)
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


def clip_events(log: list[set[str]]) -> list[set[str]]:
    """Events that need the clip before them, added to the step where they happen:
    "back in clip", a step back into the room just left when the doorway out of it was
    also in the clip, so the model saw the room it should draw again (the benchmark's
    "come back"); "strafe held", the `STRAFE_HELD`th strafing step in a row (the
    benchmark holds A for 24-32 frames; taps never make one)."""
    out, run = False, 0
    for s in log:
        if "back" in s and out:
            s.add("back in clip")
        out = out or "room~" in s
        run = run + 1 if "strafe" in s else 0
        if run == STRAFE_HELD:
            s.add("strafe held")
    return log


def named(log) -> set[str]:
    """Every event of a clip's log, by its raw and its readable name."""
    raw = {e for s in log for e in s}
    return raw | {NAMES[e] for e in raw if e in NAMES}
