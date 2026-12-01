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
    from dataclasses import replace

    from hydra.utils import instantiate

    from tiny_world_model.config import compose
    from tiny_world_model.dit import DiT
    from tiny_world_model.play import game_for

    cfg = compose(["game=mix", "task=world", "data.dataset.games=[explore,gunner]"])
    model = replace(cfg.model, dim=32, depth=1, heads=2)
    n = model.frames - 1
    dataset = instantiate(cfg.data.dataset)(seed=0, clip_len=n, random_keys=0.5)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=4)))
    assert batch["frames"].shape == (4, 32, 64, 96) and batch["actions"].shape == (4, 31)
    fixed = instantiate(cfg.data.stream)(seed=1, clip_len=n)
    assert [next(fixed).game for _ in range(4)] == list(GAMES) * 2
    spec = game_for(DiT(model), "gunner")
    assert len(spec.keys) == C.NUM_KEYS and "gunner" in spec.name
    frames, keys = spec.prompts(np.random.default_rng(0)).next()
    assert frames.shape == (8, 64, 96) and keys.max() < C.NUM_KEYS


def test_random_controller_keys_hold_the_dpad_and_tap_the_buttons():
    keys = C.random_keys(np.random.default_rng(0), 20000, mean_hold=6.0)
    d, a, b = (np.array(x) for x in zip(*(C.parts(k) for k in keys), strict=True))
    assert np.bincount(d, minlength=5).min() > 0.15 * len(keys)  # every direction
    assert np.diff(np.flatnonzero(np.diff(d))).mean() > 4  # held
    for button, gap in ((a, 16.0), (b, 8.0)):
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, button, 0])))[::2]
        assert runs.max() <= 2  # down for 1-2 steps: taps
        assert abs(len(keys) / len(runs) - (gap + 1.5)) < 1.5  # one about every gap


@pytest.mark.parametrize("name", ["explore", "gunner", "skyraid", "glide", "crossing",
                                  "ascent", "cavern", "dungeon"])
def test_mixed_clips_hold_keys_for_whole_tubelets_and_replay_exactly(name):
    """Every game's clips: actions[0] alone, then pairs the same, so a press lands on a
    tubelet's first frame; and replaying the keys on a copy of the game -- buttons let
    go, as recording does -- gives the clip's frames exactly, bot and random alike."""
    from games.mixed import record
    from games.registry import GAMES as REG

    e, rng = REG[name], np.random.default_rng(11)
    for random_share in (0.0, 1.0):
        game = e.make(int(rng.integers(2**31)), "random")
        bot = e.bot(np.random.default_rng(1))
        e.warmup(game, bot, rng)
        start = game.clone() if hasattr(game, "clone") else None
        clip = record(game, lambda g=game, b=bot: e.bot_key(b, g), e.to_game, rng, 31,
                      random_share, 6.0, name)
        assert clip.random == bool(random_share)
        assert np.array_equal(clip.actions[1:-1:2], clip.actions[2::2])
        if start is not None:
            if hasattr(start, "release_buttons"):
                start.release_buttons()
            replay = [start.render()] + [start.step(e.to_game(int(k))) for k in clip.actions]
            assert np.array_equal(np.stack(replay), clip.frames), (name, random_share)


def test_one_game_in_one_look():
    """data.look reaches every world: classic draws one look, only the layout varies."""
    from games.mixed import game_clips
    from tiny_world_model.config import compose

    cfg = compose(["game=mix", "data.dataset.games=[dungeon]", "data.look=classic"])
    assert cfg.data.dataset["look"] == cfg.data.stream["look"] == "classic"
    assert compose(["game=mix"]).data.dataset["look"] == "random"
    classic = [c.frames[0] for c in itertools.islice(game_clips("dungeon", 0, look="classic"), 12)]
    random = [c.frames[0] for c in itertools.islice(game_clips("dungeon", 0), 12)]
    # The wall in the bottom-left corner is the look: one in classic, many at random.
    assert len({f[-8:, :8].tobytes() for f in classic}) == 1
    assert len({f[-8:, :8].tobytes() for f in random}) > 3
    with pytest.raises(ValueError):
        next(game_clips("dungeon", 0, look="jungle"))
