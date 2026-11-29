"""The model player: its frame-reading bot, its pictures, and a whole recorded run."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

from games.dino import Action, DinoGame  # noqa: E402
from tiny_world_model.dit import DiT, DiTConfig  # noqa: E402
from tiny_world_model.play import Watcher, picture, record, scripted_keys  # noqa: E402


def test_the_watcher_survives_the_real_game_from_pixels_alone():
    """Long model runs are only a test of the model if the player isn't what ends
    them. It decides once per two frames, as it does when playing the model."""
    for seed in range(3):
        game, watcher = DinoGame(seed=seed), Watcher()
        frame = game.render()
        for i in range(1500):
            if i % 2 == 0:
                key = watcher.key(frame)
            frame = game.step(key)
            assert not game.done, f"seed {seed}: crashed at frame {i}"


def test_scripted_keys_are_mostly_nothing_with_held_jumps_and_ducks():
    keys = scripted_keys(np.random.default_rng(0), 3000)
    assert (keys == Action.NOOP).mean() > 0.6
    runs = np.split(keys, np.flatnonzero(np.diff(keys)) + 1)
    jumps = [len(r) for r in runs if r[0] == Action.JUMP]
    ducks = [len(r) for r in runs if r[0] == Action.DUCK]
    assert jumps and ducks
    assert min(jumps) >= 8 and min(ducks) >= 12


def test_a_picture_is_the_frame_enlarged_over_a_key_bar():
    frame = DinoGame(seed=0).render()
    rgb = picture(frame, [(Action.JUMP, True), (Action.NOOP, False)], "note", scale=3)
    assert rgb.shape == (48 * 3 + 12 * 3, 128 * 3, 3) and rgb.dtype == np.uint8


def test_a_recorded_run_writes_its_gif_and_timeline(tmp_path):
    pytest.importorskip("matplotlib")
    config = DiTConfig(frames=32, dim=32, depth=1, heads=2, causal=True, actions=len(Action))
    record(DiT(config).eval(), tmp_path / "run", frames=8, steps=1, seed=0, scale=1)
    assert (tmp_path / "run.gif").stat().st_size > 0
    assert (tmp_path / "run_timeline.png").stat().st_size > 0
