"""Score a model on a game's mechanics benchmark (see games/gunner/bench.py).

    python -m tiny_world_model.bench CKPT                       # benchmarks/gunner-classic
    python -m tiny_world_model.bench CKPT --set gunner-random --gif out.gif

Each scenario's prompt goes to the model with the scenario's keys, once with the
plan and once with the control, by `Stream` (the window's sampler), many scenarios in
a batch. The frames go through the same readers as the engine's and each mechanic
says pass or fail. Works for a run-and-gun model (12 actions) and for a model of
several games (20 controller keys).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from games import controller as C
from games.gunner import bench as B
from tiny_world_model import play as P
from tiny_world_model.flow import Stream
from tiny_world_model.train import default_device


def key_map(model) -> object:
    """Controller keys -> the model's own action tokens."""
    n = model.config.actions
    if n == C.NUM_KEYS:
        return lambda k: k
    if n == 12:  # the run-and-gun's own actions
        return C.to_gunner
    raise SystemExit(f"a model with {n} actions doesn't play the run-and-gun")


@torch.no_grad()
def roll(model, prompts: np.ndarray, prompt_keys: np.ndarray, plans: np.ndarray,
         steps: int, seed: int) -> np.ndarray:
    """(B, 8, H, W) prompts, (B, 7) and (B, L) model keys -> (B, L, H, W) frames."""
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    stream = Stream(model, torch.from_numpy(prompts), torch.from_numpy(prompt_keys),
                    steps=steps, generator=gen)
    pt = model.config.patching.patch_t
    out = [stream.step(torch.from_numpy(plans[:, i:i + pt])).cpu().numpy()
           for i in range(0, plans.shape[1], pt)]
    return np.concatenate(out, axis=1).astype(np.uint8)


def run(model, scenarios: list[B.Scenario], steps: int = 4, batch: int = 32,
        seed: int = 0, log=print) -> tuple[list[dict], dict]:
    """The model's plan and control frames for every scenario, and the verdicts."""
    to_model = key_map(model)
    jobs = []  # (scenario index, side, keys)
    for i, s in enumerate(scenarios):
        jobs.append((i, "plan", s.plan_keys))
        if not B.BY_NAME[s.mechanic].one_sided:
            jobs.append((i, "control", s.control_keys))
    frames: dict[tuple[int, str], np.ndarray] = {}
    for length in sorted({len(k) for _, _, k in jobs}):
        group = [j for j in jobs if len(j[2]) == length]
        for b in range(0, len(group), batch):
            part = group[b:b + batch]
            prompts = np.stack([scenarios[i].prompt for i, _, _ in part])
            pk = np.array([[to_model(k) for k in scenarios[i].prompt_keys] for i, _, _ in part])
            plans = np.array([[to_model(k) for k in ks] for _, _, ks in part])
            out = roll(model, prompts, pk, plans, steps, seed + b)
            for (i, side, _), f in zip(part, out, strict=True):
                frames[(i, side)] = f
            log(f"  {length} frames: {min(b + batch, len(group))}/{len(group)} runs")
    results = []
    for i, s in enumerate(scenarios):
        plan = frames[(i, "plan")]
        control = frames.get((i, "control"), plan)
        results.append(B.judge(s, plan, control) | {"index": i})
    return results, frames


def failure_gif(scenarios, results, frames, path: Path, per: int = 2) -> None:
    """Engine (left) and model (right) for the first failures of each mechanic: the
    plan, then the control."""
    pics = []
    for m in B.MECHANICS:
        bad = [r for r in results if r["mechanic"] == m.name and not r["pass"]][:per]
        for r in bad:
            s = scenarios[r["index"]]
            for side, engine in (("plan", s.plan), ("control", s.control)):
                model = frames.get((r["index"], side))
                if model is None:
                    continue
                for e, f in zip(np.concatenate([s.prompt, engine]),
                                np.concatenate([s.prompt, model]), strict=True):
                    row = np.concatenate([P._explore_rgb(e), np.full((64, 2, 3), 255, np.uint8),
                                          P._explore_rgb(f)], axis=1)
                    pics.append(Image.fromarray(row.repeat(3, 0).repeat(3, 1)))
    if pics:
        pics[0].save(path, save_all=True, append_images=pics[1:], duration=66, loop=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("checkpoint")
    p.add_argument("--set", default="gunner-classic", help="a folder under benchmarks/")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default=default_device())
    p.add_argument("--json", help="write every scenario's verdict here")
    p.add_argument("--gif", help="engine vs model for failures")
    a = p.parse_args()
    scenarios = B.load(B.ROOT / a.set)
    model = P.load(a.checkpoint, a.device)
    results, frames = run(model, scenarios, a.steps, a.batch)
    print(B.report(results, f"{Path(a.checkpoint).name} on {a.set}"))
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))
    if a.gif:
        failure_gif(scenarios, results, frames, Path(a.gif))


if __name__ == "__main__":
    main()
