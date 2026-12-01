"""What every game's mechanics benchmark shares: did the event happen as planned?

A **scenario** is a real start (8 frames of a real game, its bot playing), a key plan
for the next frames and a **control** plan from the same start (tap A vs nothing,
walk vs stand). A game's `build` plays thousands of starts on its engine and keeps one
only when the engine shows the mechanic with the plan and not the control, and the
game's readers can see it (`visible`). The set is saved under `benchmarks/<game>-<look>`
so every model is scored on the same cases.

**Readers** (each game's `read`) turn frames -- the engine's or a model's, the same
code -- into a timeline of what a player sees. Each mechanic's `verdict` asks one
question of the model's timelines against the engine's, and a scenario passes only if
the model answers like the engine for the plan **and** the control: ignoring the keys
fails the plan, drawing the event whatever you press fails the control.

A game's bench module (games/gunner/bench.py, games/explore/bench.py) provides:
`NAME`, `MECHANICS`, `Look` (`of(game)`, `to_json`, `from_json`), `read(last_prompt,
frames, look) -> timeline`, `diagnostics(mp, ep, mc, ec) -> dict` (counts summed over a
set), `summary(totals) -> str`, `self_test(scenarios) -> str` and `build(look, per,
seed)`. The model side is `tiny_world_model.bench`.
"""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from games import controller as C

PROMPT = 8  # real frames before the plan: 4 tubelet-frames
ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
VERSION = 1


def keys(*parts: tuple[str, int]) -> list[int]:
    """("A", 2), ("NONE", 22) -> 24 controller keys."""
    return [C.KEY_NAMES.index(name) for name, n in parts for _ in range(n)]


def first(xs, start: int = 0):
    """The first index from `start` where xs is true, or None."""
    for i in range(start, len(xs)):
        if xs[i]:
            return i
    return None


@dataclass(frozen=True)
class Mechanic:
    name: str
    question: str  # what a pass means, in words
    pairs: tuple  # ((plan keys, control keys), ...) to try, controller keys
    accept: object  # (start state, plan truth, control truth) -> bool, on the engine
    verdict: object  # (model plan, engine plan, model control, engine control) timelines
    #                  -> (plan ok, control ok, note)
    length: int = 24
    one_sided: bool = False  # a world event: the control is the plan, no key involved
    controller_only: bool = False  # about buttons a game's own keys don't have


@dataclass
class Scenario:
    mechanic: str
    pair: int  # which of the mechanic's (plan, control) pairs
    prompt: np.ndarray  # (PROMPT, H, W) uint8
    prompt_keys: list  # PROMPT - 1 controller keys
    plan_keys: list
    control_keys: list
    plan: np.ndarray  # (L, H, W) the engine's frames
    control: np.ndarray
    look: object  # the game's Look: the sprites its readers match
    truth: dict  # {"start": ..., "plan": ..., "control": ...} the engine's state


def visible(m: Mechanic, last: np.ndarray, look, read, plan_frames, control_frames) -> bool:
    """Whether the readers can see the mechanic in the engine's own frames: the engine
    must pass its own scenario, or it isn't kept."""
    ep, ec = read(last, plan_frames, look), read(last, control_frames, look)
    ok_p, ok_c, _ = m.verdict(ep, ep, ec, ec)
    return bool(ok_p and ok_c)


def save(scenarios: list[Scenario], out: Path, game) -> None:
    out.mkdir(parents=True, exist_ok=True)
    L = max(len(s.plan) for s in scenarios)

    def pad(x):
        return np.concatenate([x, np.repeat(x[-1:], L - len(x), 0)]) if len(x) < L else x

    np.savez_compressed(
        out / "frames.npz",
        prompt=np.stack([s.prompt for s in scenarios]),
        plan=np.stack([pad(s.plan) for s in scenarios]),
        control=np.stack([pad(s.control) for s in scenarios]))
    meta = {"version": VERSION, "game": game.NAME, "prompt": PROMPT,
            "mechanics": {m.name: m.question for m in game.MECHANICS},
            "scenarios": [{"mechanic": s.mechanic, "pair": s.pair, "length": len(s.plan),
                           "prompt_keys": s.prompt_keys, "plan_keys": s.plan_keys,
                           "control_keys": s.control_keys, "look": s.look.to_json(),
                           "truth": s.truth} for s in scenarios]}
    (out / "scenarios.json").write_text(json.dumps(meta))


def game_of(path: Path):
    """The bench module of the game a saved set is from: games/<game>/bench.py for a
    game with its own package, games/<game>_bench.py for a one-file game (dungeon)."""
    meta = json.loads((Path(path) / "scenarios.json").read_text())
    try:
        return importlib.import_module(f"games.{meta['game']}.bench")
    except ModuleNotFoundError:
        return importlib.import_module(f"games.{meta['game']}_bench")


def load(path: Path) -> list[Scenario]:
    path = Path(path)
    game = game_of(path)
    meta = json.loads((path / "scenarios.json").read_text())
    z = np.load(path / "frames.npz")
    out = []
    for i, s in enumerate(meta["scenarios"]):
        L = s["length"]
        out.append(Scenario(s["mechanic"], s["pair"], z["prompt"][i], s["prompt_keys"],
                            s["plan_keys"], s["control_keys"], z["plan"][i][:L],
                            z["control"][i][:L], game.Look.from_json(s["look"]), s["truth"]))
    return out


def judge(game, s: Scenario, plan: np.ndarray, control: np.ndarray) -> dict:
    """A model's frames for a scenario's plan and control, against the engine's."""
    m = {m.name: m for m in game.MECHANICS}[s.mechanic]
    last = s.prompt[-1]
    mp, ep = game.read(last, plan, s.look), game.read(last, s.plan, s.look)
    mc, ec = game.read(last, control, s.look), game.read(last, s.control, s.look)
    ok_p, ok_c, note = m.verdict(mp, ep, mc, ec)
    return {"mechanic": s.mechanic, "plan": bool(ok_p), "control": bool(ok_c),
            "pass": bool(ok_p and ok_c), "note": note} | game.diagnostics(mp, ep, mc, ec)


def report(game, results: list[dict], title: str = "") -> str:
    lines = [f"### {title}" if title else "", "",
             "| mechanic | pass | plan right | control right | example |",
             "|---|---|---|---|---|"]
    for m in game.MECHANICS:
        rs = [r for r in results if r["mechanic"] == m.name]
        if not rs:
            continue
        n = len(rs)
        lines.append(f"| {m.name} | **{sum(r['pass'] for r in rs)}/{n}** | "
                     f"{sum(r['plan'] for r in rs)}/{n} | {sum(r['control'] for r in rs)}/{n} "
                     f"| {rs[0]['note']} |")
    totals: dict[str, float] = {}
    for r in results:
        for k, v in r.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "index":
                totals[k] = totals.get(k, 0) + v
    total = sum(r["pass"] for r in results)
    lines += ["", f"All: **{total}/{len(results)}** scenarios pass. " + game.summary(totals)]
    return "\n".join(lines)


def check(game, scenarios: list[Scenario]) -> str:
    """The checks a set must pass before it scores anything: the readers against the
    engine's state, the engine against itself (all pass) and a model that ignores the
    keys (plays the control for the plan too: fails every mechanic a key drives)."""
    engine = [judge(game, s, s.plan, s.control) for s in scenarios]
    blind = [judge(game, s, s.control, s.control) for s in scenarios]
    return "\n".join([game.self_test(scenarios),
                      report(game, engine, "the engine against itself (must be all pass)"),
                      report(game, blind, "a model that ignores the keys (plays the control "
                                          "both times)")])


def main(game) -> None:
    """`python -m games.<game>.bench build|check --look classic|random`."""
    p = argparse.ArgumentParser(description=game.__doc__.split("\n\n")[0])
    p.add_argument("command", choices=("build", "check"))
    p.add_argument("--look", default="classic",
                   help="classic or random; the run-and-gun also takes one biome (jungle)")
    p.add_argument("--per", type=int, default=16, help="scenarios per mechanic")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    path = ROOT / f"{game.NAME}-{a.look}"
    if a.command == "build":
        scenarios = game.build(a.look, a.per, a.seed)
        save(scenarios, path, game)
        print(f"{len(scenarios)} scenarios -> {path}")
    print(check(game, load(path)))
