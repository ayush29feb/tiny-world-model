import numpy as np
import pytest

from games import bench as core
from games import dungeon_bench as D
from games.dungeon import Dungeon, DungeonBot


@pytest.fixture(scope="module")
def scenarios():
    return D.build("classic", per=1, seed=0, log=lambda *_: None)


def test_one_of_each_mechanic(scenarios):
    assert sorted(s.mechanic for s in scenarios) == sorted(m.name for m in D.MECHANICS)


def test_the_engine_passes_and_a_key_blind_model_does_not(scenarios):
    """The engine's own frames pass every scenario; frames that ignore the keys (the
    control's, played for the plan too) fail every one, since a key drives each."""
    for s in scenarios:
        assert core.judge(D, s, s.plan, s.control)["pass"], s.mechanic
        assert not core.judge(D, s, s.control, s.control)["pass"], s.mechanic


def test_the_readers_follow_the_engine_through_rooms():
    """Hero (where, which way) on every frame it is shown and still, and the slide on
    exactly the frames the room moves -- including the last, when the engine's counter
    has already reached 0."""
    game = Dungeon(seed=3, look="classic")
    bot, look = DungeonBot(np.random.default_rng(0)), D.Look.of(game)
    prev, was, slides = game.render(), 0, 0
    for _ in range(1500):
        frame = game.step(bot.act(game))
        s = D.state(game)
        hero = D.read_hero(frame, look)
        if s["visible"] and not s["slide"]:
            assert hero == (s["x"], s["y"], s["facing"])
        moving = bool(s["slide"] or was)
        assert (D.read_slide(prev, frame) != (0, 0)) == moving
        slides += moving
        prev, was = frame, s["slide"]
        if game.done:
            break
    assert slides > 50  # it went through doorways


def test_saved_and_loaded_sets_are_the_same(scenarios, tmp_path):
    core.save(scenarios, tmp_path, D)
    assert core.game_of(tmp_path) is D  # a one-file game's bench: games/dungeon_bench.py
    again = core.load(tmp_path)
    for a, b in zip(scenarios, again, strict=True):
        assert a.mechanic == b.mechanic and a.plan_keys == b.plan_keys
        assert np.array_equal(a.plan, b.plan) and np.array_equal(a.prompt, b.prompt)
        assert core.judge(D, b, b.plan, b.control)["pass"]
