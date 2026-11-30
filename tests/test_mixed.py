"""One model of both colour games: the shared controller and the mixed clip stream."""

import itertools

import numpy as np
import pytest

from games import controller as C
from games.mixed import DEFAULT as GAMES
from games.mixed import interleaved, mixed_stream


def test_controller_keys_are_a_dpad_and_two_buttons():
    assert C.NUM_KEYS == 20 and len(set(C.KEY_NAMES)) == 20
    assert C.parts(C.key(C.RIGHT, a=True, b=True)) == (C.RIGHT, True, True)
    assert C.KEY_NAMES[C.key(C.LEFT, b=True)] == "LB"


def test_each_game_reads_the_controller_its_own_way():
    from games.gunner.game import LEFT, NONE, RIGHT, action

    # The explorer walks with the d-pad and ignores the buttons.
    assert C.to_explore(C.key(C.UP, a=True, b=True)) == C.to_explore(C.key(C.UP)) == 1
    assert C.to_explore(C.key(b=True)) == 0
    # The run-and-gun: left/right run, up or A jumps, B shoots, down does nothing.
    assert C.to_gunner(C.key(C.RIGHT, b=True)) == action(RIGHT, shoot=True)
    assert C.to_gunner(C.key(C.UP)) == C.to_gunner(C.key(a=True)) == action(NONE, jump=True)
    assert C.to_gunner(C.key(C.DOWN)) == action()
    assert C.to_gunner(C.key(C.LEFT, a=True)) == action(LEFT, jump=True)
    # Bots' keys go in and come back out unchanged.
    assert all(C.to_gunner(C.from_gunner(g)) == g for g in range(12))
    assert all(C.to_explore(C.from_explore(e)) == e for e in range(5))


def test_mixed_clips_use_controller_keys_from_both_games():
    clips = list(itertools.islice(mixed_stream(0), 80))
    assert {c.game for c in clips} == set(GAMES)
    for c in clips:
        assert c.frames.shape == (33, 64, 96) and c.frames.dtype == np.uint8
        assert c.actions.min() >= 0 and c.actions.max() < C.NUM_KEYS
    pressed = np.concatenate([c.actions for c in clips if c.random and c.game == "explore"])
    assert any(C.parts(k)[2] for k in pressed)  # random keys press B in the explorer too
    again = list(itertools.islice(mixed_stream(0), 5))
    assert all(np.array_equal(a.frames, b.frames) for a, b in zip(clips, again, strict=False))
    assert [c.game for c in itertools.islice(interleaved(1), 4)] == list(GAMES) * 2


def test_training_and_the_player_know_the_mixed_game():
    torch = pytest.importorskip("torch")
    from tiny_world_model.config import DataConfig
    from tiny_world_model.data import game_data
    from tiny_world_model.dit import DiT, DiTConfig
    from tiny_world_model.play import game_for

    model = DiTConfig(height=64, width=96, channels=4, dim=32, depth=1, heads=2, causal=True,
                      actions=C.NUM_KEYS, predict="data")
    data = DataConfig(game="explore+gunner", random_keys=0.5)
    game = game_data(data.game)
    game.check(data, model)
    dataset = game.dataset(data, 0, model.frames - 1)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=4)))
    assert batch["frames"].shape == (4, 32, 64, 96) and batch["actions"].shape == (4, 31)
    assert [c.game for c in game.clips(data, 1, model.frames - 1, 4)] == list(GAMES) * 2
    spec = game_for(DiT(model), "gunner")
    assert len(spec.keys) == C.NUM_KEYS and "gunner" in spec.name
    frames, keys = spec.prompts(np.random.default_rng(0)).next()
    assert frames.shape == (8, 64, 96) and keys.max() < C.NUM_KEYS
