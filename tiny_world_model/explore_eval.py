"""Does an explorer model follow its keys? Scored against the engine, frame by frame.

    python -m tiny_world_model.explore_eval CHECKPOINT [--prompts 24] [--frames 32]

The explorer's world is deterministic: from a prompt's game state, any keys give one
true future. So each prompt is rolled out twice with the same keys (random held keys,
as in training): once by the model (flow.Stream) and once by the engine. Measured on
every generated frame:

- **scroll:** the view moves 2 px a frame while walking and not at all otherwise.
  The shift is read off the frames (the offset that best lines up consecutive views),
  so it checks the model moved the world the way the keys say, including staying put
  against a wall.
- **facing:** the explorer sprite in the middle matches the engine's exactly.
- **view pixels**, split by whether the ground was on screen during the prompt
  (`seen`: the model can know it) or has scrolled in since (`new`: it can't, unless
  the minimap remembers it -- this is where invented terrain shows).
- **minimap pixels**, which should only grow by what the walk reveals.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from games.explore.bots import Explorer
from games.explore.game import ExploreConfig, ExploreGame
from games.explore.rollout import random_keys, walk
from tiny_world_model.flow import Stream

C = ExploreConfig()
VIEW = C.view * C.tile  # 64: the view is columns [0, 64); the panel is the rest
ME = slice(VIEW // 2, VIEW // 2 + C.tile)  # the explorer's tile, rows and columns
SHIFTS = [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)]  # one frame of walking, or none


def scroll(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """How far the view moved from frame `a` to `b`: the (dx, dy) in world pixels with
    b[y, x] == a[y + dy, x + dx] for the most pixels, the explorer's tile left out."""
    va, vb = a[:, :VIEW], b[:, :VIEW]
    keep = np.ones((VIEW - 4, VIEW - 4), bool)
    keep[ME.start - 2 : ME.stop - 2, ME.start - 2 : ME.stop - 2] = False
    best, err = (0, 0), None
    for dx, dy in SHIFTS:
        diff = vb[2:-2, 2:-2] != va[2 + dy : VIEW - 2 + dy, 2 + dx : VIEW - 2 + dx]
        e = diff[keep].mean()
        if err is None or e < err:
            best, err = (dx, dy), e
    return best


def prompt_state(rng: np.random.Generator, frames: int = 8, theme: str = "classic"):
    """A real start, made like the training clips: a new map, a random amount explored,
    then `frames` frames of the Explorer. Classic by default: the scores here (2 px of
    scroll a frame, the explorer's own sprite) are for the classic look and pace.
    Returns the game (at the last prompt frame), the prompt frames and the keys
    between them."""
    game = ExploreGame(seed=int(rng.integers(2**31)), theme=theme)
    walk(game, rng, int(rng.integers(0, 601)))
    player = Explorer(np.random.default_rng(int(rng.integers(2**31))))
    shown, keys = [game.render()], []
    for _ in range(frames - 1):
        key = int(player.act(game))
        shown.append(game.step(key))
        keys.append(key)
    return game, np.stack(shown), np.array(keys, np.int64)


def evaluate(model, prompts: int = 24, frames: int = 32, steps: int = 4, seed: int = 0,
             gif: Path | None = None) -> dict:
    """Roll out `prompts` prompts for `frames` frames each; returns the scores."""
    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device
    rows = {"scroll": [], "facing": [], "seen": [], "new": [], "minimap": []}
    pairs = []
    for p in range(prompts):
        game, shown, keys = prompt_state(rng)
        future = random_keys(rng, frames, mean_hold=8.0)
        engine = game.clone()
        truth = [engine.step(int(k)) for k in future]
        stream = Stream(model, torch.from_numpy(shown)[None], torch.from_numpy(keys)[None],
                        steps=steps, generator=torch.Generator(device=device).manual_seed(p))
        made = []
        for i in range(0, frames, 2):
            block = stream.step(torch.from_numpy(future[i : i + 2])[None].to(device))
            made.extend(block.cpu().numpy()[0])
        made = np.stack(made[:frames])
        truth = np.stack(truth)
        # Which view pixels showed ground the prompt had on screen: track the view's
        # world offset with the engine's own positions.
        g = game.clone()
        x0, y0 = g.position
        before = [shown[-1]] + list(made[:-1])
        before_truth = [shown[-1]] + list(truth[:-1])
        for t in range(frames):
            rows["scroll"].append(scroll(before[t], made[t]) == scroll(before_truth[t], truth[t]))
            rows["facing"].append(np.array_equal(made[t][ME, ME], truth[t][ME, ME]))
            g.step(int(future[t]))
            px, py = g.position
            seen = np.zeros((VIEW, VIEW), bool)  # world pixels inside the prompt's last view
            ox, oy = px - x0, py - y0
            ys, xs = np.mgrid[0:VIEW, 0:VIEW]
            inside = (xs + ox >= 0) & (xs + ox < VIEW) & (ys + oy >= 0) & (ys + oy < VIEW)
            seen[inside] = True
            seen[ME, ME] = False
            new = ~seen
            new[ME, ME] = False
            same = made[t][:, :VIEW] == truth[t][:, :VIEW]
            rows["seen"].append(same[seen].mean())
            if new.any():
                rows["new"].append(same[new].mean())
            rows["minimap"].append((made[t][:, VIEW:] == truth[t][:, VIEW:]).mean())
        if gif is not None and p < 6:  # the prompt, then truth (left) and model (right)
            pairs.append(np.concatenate([np.concatenate([shown, truth]),
                                         np.concatenate([shown, made])], axis=2))
    scores = {k: float(np.mean(v)) for k, v in rows.items()}
    if gif is not None:
        from tiny_world_model.render import clips_to_gif

        gif.write_bytes(clips_to_gif(np.stack(pairs), cols=2, scale=3, fps=10))
    return scores


def main() -> None:
    from tiny_world_model.play import load

    parser = argparse.ArgumentParser(description="Score an explorer model against the engine.")
    parser.add_argument("checkpoint")
    parser.add_argument("--prompts", type=int, default=24)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--gif", type=Path, help="write truth (left) vs model (right) clips here")
    args = parser.parse_args()
    s = evaluate(load(args.checkpoint, args.device), args.prompts, args.frames, args.steps,
                 gif=args.gif)
    print(f"over {args.prompts} prompts x {args.frames} frames, against the engine:")
    print(f"  view scrolled the right way    {s['scroll']:.1%} of frames")
    print(f"  explorer faces the right way   {s['facing']:.1%}")
    print(f"  view pixels, ground the prompt showed   {s['seen']:.1%} correct")
    print(f"  view pixels, ground scrolled in since   {s['new']:.1%} correct")
    print(f"  minimap pixels                 {s['minimap']:.1%} correct")


if __name__ == "__main__":
    main()
