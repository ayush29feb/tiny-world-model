"""The explorer's action-following test: its scroll reader, and a run end to end."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from games.explore.game import (  # noqa: E402
    STEP,  # noqa: E402
    Action,
    ExploreGame,
)
from tiny_world_model.dit import DiT, DiTConfig  # noqa: E402
from tiny_world_model.explore_eval import evaluate, scroll  # noqa: E402


def test_the_scroll_reader_matches_the_engine_on_real_frames():
    """Read off real frames, every shift has to be exactly the engine's own."""
    for seed in range(5):
        game = ExploreGame(seed=seed, theme="classic")
        rng = np.random.default_rng(seed)
        frame = game.render()
        for _ in range(60):
            key = Action(int(rng.integers(5)))
            x, y = game.position
            nxt = game.step(key)
            nx, ny = game.position
            assert scroll(frame, nxt) == (nx - x, ny - y)
            frame = nxt


def test_walking_shifts_the_view_two_pixels_a_frame():
    game = ExploreGame(seed=2, theme="classic")
    for a in (Action.RIGHT, Action.LEFT, Action.UP, Action.DOWN):
        dx, dy = STEP[a]
        if not game.blocked(game.x + dx, game.y + dy):
            before = game.render()
            assert scroll(before, game.step(a)) == (2 * dx, 2 * dy)
            return
    pytest.skip("boxed in")


def test_an_evaluation_runs_and_scores_between_0_and_1():
    model = DiT(DiTConfig(frames=32, height=64, width=96, channels=4, dim=32, depth=1, heads=2,
                          causal=True, actions=5)).eval()
    scores = evaluate(model, prompts=1, frames=4, steps=1)
    assert set(scores) == {"scroll", "facing", "seen", "new", "minimap"}
    assert all(0 <= v <= 1 for v in scores.values())
