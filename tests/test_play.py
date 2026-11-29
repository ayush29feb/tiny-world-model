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


def test_the_explorer_gets_its_own_keys_prompts_and_colours():
    from tiny_world_model.play import DINO, EXPLORE, ExplorePrompts, game_for

    colour = DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=1, heads=2,
                       causal=True, actions=5)
    assert game_for(DiT(colour)) is EXPLORE
    assert game_for(DiT(DiTConfig(frames=8, dim=32, depth=1, heads=2, causal=True,
                                  actions=3))) is DINO
    frames, actions = ExplorePrompts(np.random.default_rng(0)).next()
    assert frames.shape == (8, 64, 96) and frames.dtype == np.uint8 and actions.shape == (7,)
    rgb = picture(frames[-1], [(4, False)], "note", scale=2, spec=EXPLORE)
    assert rgb.shape == (64 * 2 + 12 * 2, 96 * 2, 3)


def test_a_model_can_be_prompted_with_another_games_frames():
    """The explorer model on run-and-gun frames: the keys must land in its 5."""
    import numpy as np

    from tiny_world_model.play import EXPLORE, GUNNER, borrowed_prompts

    frames, keys = borrowed_prompts(GUNNER, EXPLORE)(np.random.default_rng(0)).next()
    assert frames.shape == (8, 64, 96) and keys.shape == (7,)
    assert keys.min() >= 0 and keys.max() < len(EXPLORE.keys)
    frames, keys = borrowed_prompts(EXPLORE, GUNNER)(np.random.default_rng(0)).next()
    assert keys.max() < len(GUNNER.keys)
