"""Make the images on docs/games/index.html.

    python docs/games/make.py                     # every game: a clip and random worlds
    python docs/games/make.py --bench GUNNER_CKPT EXPLORE_CKPT   # + benchmark examples
    python docs/games/make.py --curves            # scores over training, for the charts

Game clips are the real engines in their classic look, played by their bots, entered
the way training clips are (the registry's warmup). Benchmark examples are one
scenario each from benchmarks/, drawn 2 x 2: the real game and the model, the plan
and the control, from the same 8 real frames.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from games.palette import to_rgb
from games.registry import GAMES

OUT = Path(__file__).resolve().parent / "img"
ORDER = ("dino", "explore", "gunner", "skyraid", "glide", "crossing", "ascent", "cavern",
         "dungeon")


def rgb(frame: np.ndarray) -> np.ndarray:
    if frame.dtype == bool:  # dino: ink on paper
        return np.where(frame[..., None], 83, 247).astype(np.uint8).repeat(3, -1)
    return to_rgb(frame)


def save_gif(frames: list[np.ndarray], path: Path, ms: int = 33) -> None:
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=ms, loop=0,
                optimize=True)


def start(name: str, seed: int, look: str):
    e = GAMES[name]
    rng = np.random.default_rng(seed)
    game = e.make(int(rng.integers(2**31)), look)
    bot = e.bot(np.random.default_rng(int(rng.integers(2**31)))) if e.bot else None
    e.warmup(game, bot, rng)
    return e, game, bot


def clip(name: str, frames: int = 120, seed: int = 1, scale: int = 3) -> None:
    for s in range(seed, seed + 50):  # a start that isn't already over
        e, game, bot = start(name, s, "classic")
        if not getattr(game, "done", False):
            break
    if name == "dino":  # no bot in the registry: the scripted player, 300 frames in
        from games.dino.rollout import scripted_action
        for _ in range(300):
            game.step(scripted_action(game))
        act = lambda: game.step(scripted_action(game))  # noqa: E731
    else:
        act = lambda: game.step(e.to_game(e.bot_key(bot, game)))  # noqa: E731
    out = [rgb(act()).repeat(scale, 0).repeat(scale, 1) for _ in range(frames)]
    save_gif(out, OUT / f"{name}.gif")


def worlds(name: str, n: int = 4, scale: int = 2) -> None:
    """Still frames of `n` random worlds, side by side."""
    pics, s = [], 100
    while len(pics) < 2 * n:
        e, game, bot = start(name, s, "random")
        s += 1
        for _ in range(20):
            game.step(e.to_game(e.bot_key(bot, game)))
        if getattr(game, "done", False) or getattr(game, "dying", 0):
            continue  # show the world being played, not its GAME OVER
        pics.append(rgb(game.render()).repeat(scale, 0).repeat(scale, 1))
        pics.append(np.full((pics[-1].shape[0], 6, 3), 255, np.uint8))
    Image.fromarray(np.concatenate(pics[:-1], axis=1)).save(OUT / f"{name}-worlds.png",
                                                            optimize=True)


def grid_gif(scenario, model_plan, model_control, plan_label: str, control_label: str,
             path: Path, scale: int = 3) -> None:
    """2 x 2: real game | model, plan over control, after the same real prompt."""
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()
    h, w = scenario.prompt.shape[1:]
    H, W, pad, head = h * scale, w * scale, 8, 20
    frames = []
    seq = [(f, f, f, f, True) for f in scenario.prompt] + [
        (a, b, c, d, False) for a, b, c, d in zip(scenario.plan, model_plan, scenario.control,
                                                  model_control, strict=True)]
    seq += [seq[-1]] * 20
    for ep, mp, ec, mc, real in seq:
        canvas = Image.new("RGB", (2 * W + 3 * pad, 2 * (H + head) + 3 * pad), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        for r, (left, right, label) in enumerate(((ep, mp, plan_label), (ec, mc, control_label))):
            y = pad + r * (H + head + pad)
            for c, (frame, who) in enumerate(((left, "real game"), (right, "model"))):
                x = pad + c * (W + pad)
                note = "real prompt" if real else f"{who} · {label}"
                d.text((x, y + 2), note, fill=(40, 40, 40), font=font)
                canvas.paste(Image.fromarray(rgb(frame).repeat(scale, 0).repeat(scale, 1)),
                             (x, y + head))
        frames.append(np.asarray(canvas))
    save_gif(frames, path, ms=66)


def bench_examples(gunner_ckpt: str, explore_ckpt: str) -> None:
    from games import bench as core
    from games.explore import bench as E
    from games.gunner import bench as G
    from tiny_world_model import bench as TB
    from tiny_world_model import play as P
    from tiny_world_model.train import default_device

    device = default_device()
    picks = (
        (gunner_ckpt, G, "gunner-classic", "jump", "tap A", "nothing", "bench-gunner-jump"),
        (gunner_ckpt, G, "gunner-classic", "run right", "hold right", "nothing",
         "bench-gunner-run"),
        (explore_ckpt, E, "explore-classic", "bump: turn only", "press into a tree",
         "nothing", "bench-explore-bump"),
        (explore_ckpt, E, "explore-classic", "gold", "walk onto gold", "nothing",
         "bench-explore-gold"),
    )
    for ckpt, game, set_name, mechanic, plan, control, out in picks:
        model = P.load(ckpt, device)
        s = next(s for s in core.load(core.ROOT / set_name) if s.mechanic == mechanic)
        _, frames = TB.run(model, [s], game, log=lambda *_: None)
        grid_gif(s, frames[(0, "plan")], frames[(0, "control")], plan, control,
                 OUT / f"{out}.gif")


RUNS = {  # run folder under artifacts/bench-curves -> its name on the page
    "explore-dit256x12-causal-x": "explorer model",
    "mixed-dit256x12-causal": "two-game model",
}


CURVES_IN = Path("artifacts/bench-curves")
CURVES_OUT = Path(__file__).resolve().parents[1] / "assets" / "bench_curves.js"


def curves(root: Path = CURVES_IN, out: Path = CURVES_OUT) -> None:
    """Every scored checkpoint (artifacts/bench-curves/<run>/step<N>-<set>.json, one
    verdict per scenario) -> docs/assets/bench_curves.js for the charts: per set and
    model, the share of scenarios passed, of plans right and of controls right, and
    passes per mechanic, each as [step, value] points."""
    import json
    import re

    data: dict = {}
    for run, name in RUNS.items():
        for f in sorted((root / run).glob("step*-*.json")):
            step, bench_set = re.match(r"step(\d+)-(.+)\.json", f.name).groups()
            step, rs = int(step), json.loads(f.read_text())
            d = data.setdefault(bench_set, {}).setdefault(
                name, {"total": [], "plan": [], "control": [], "mechanics": {}})
            n = len(rs)
            d["total"].append([step, round(sum(r["pass"] for r in rs) / n, 4)])
            d["plan"].append([step, round(sum(r["plan"] for r in rs) / n, 4)])
            d["control"].append([step, round(sum(r["control"] for r in rs) / n, 4)])
            for m in dict.fromkeys(r["mechanic"] for r in rs):
                d["mechanics"].setdefault(m, []).append(
                    [step, sum(r["pass"] for r in rs if r["mechanic"] == m)])
    for sets in data.values():
        for d in sets.values():
            for k in ("total", "plan", "control"):
                d[k].sort()
            for v in d["mechanics"].values():
                v.sort()
    out.write_text("// Benchmark scores of every saved checkpoint, made by docs/games/make.py "
                   "--curves\n// from artifacts/bench-curves (tiny_world_model.bench on each)."
                   "\nwindow.BENCH_CURVES = " + json.dumps(data) + ";\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--bench", nargs=2, metavar=("GUNNER_CKPT", "EXPLORE_CKPT"))
    p.add_argument("--curves", action="store_true",
                   help="only rebuild docs/assets/bench_curves.js from artifacts/bench-curves")
    a = p.parse_args()
    if a.curves:
        curves()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ORDER:
        clip(name, scale=2 if name == "dino" else 3)
        if "random" in GAMES[name].looks:
            worlds(name)
        print(name)
    if a.bench:
        bench_examples(*a.bench)


if __name__ == "__main__":
    main()
