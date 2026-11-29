import numpy as np
import pytest

from games import bench as core
from games.explore import bench as E


@pytest.fixture(scope="module")
def scenarios():
    return E.build("classic", per=1, seed=0, log=lambda *_: None)


def test_one_of_each_mechanic(scenarios):
    assert sorted(s.mechanic for s in scenarios) == sorted(m.name for m in E.MECHANICS)


def test_the_engine_passes_and_a_key_blind_model_does_not(scenarios):
    """The engine's own frames pass every scenario. Frames that ignore the keys (the
    control's, played for the plan too) fail every mechanic a key drives, and pass the
    two where nothing should happen (a key mid-step, the buttons)."""
    for s in scenarios:
        assert core.judge(E, s, s.plan, s.control)["pass"], s.mechanic
        blind = core.judge(E, s, s.control, s.control)
        nothing_happens = s.mechanic in ("keys ignored mid-step", "A/B do nothing")
        assert blind["pass"] == nothing_happens, s.mechanic


def test_the_readers_agree_with_the_engine(scenarios):
    for s in scenarios:
        t = s.truth["plan"]
        tl = E.Timeline.read(s.prompt[-1], s.plan, s.look)
        assert tl.facing == t["facing"]
        assert tl.gold == t["gold"] and tl.diamonds == t["diamonds"]
        start = s.truth["start"]
        assert tl.scroll_total == (t["px"][-1] - start["px"], t["py"][-1] - start["py"])


def test_saved_and_loaded_sets_are_the_same(scenarios, tmp_path):
    core.save(scenarios, tmp_path, E)
    assert core.game_of(tmp_path) is E
    for a, b in zip(scenarios, core.load(tmp_path), strict=True):
        np.testing.assert_array_equal(a.plan, b.plan)
        assert a.plan_keys == b.plan_keys
        assert core.judge(E, b, b.plan, b.control)["pass"]


def test_a_five_key_model_skips_the_buttons(scenarios):
    torch = pytest.importorskip("torch")
    from tiny_world_model import bench
    from tiny_world_model.dit import DiT, DiTConfig

    torch.manual_seed(0)
    model = DiT(DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=1,
                          heads=2, causal=True, actions=5)).eval()
    results, _ = bench.run(model, scenarios, E, steps=1, batch=16, log=lambda *_: None)
    assert {r["mechanic"] for r in results} == {
        m.name for m in E.MECHANICS if not m.controller_only}
