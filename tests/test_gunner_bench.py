import numpy as np
import pytest

from games.gunner import bench as B


@pytest.fixture(scope="module")
def scenarios():
    return B.build("classic", per=1, seed=0, log=lambda *_: None)


def test_one_of_each_mechanic(scenarios):
    assert sorted(s.mechanic for s in scenarios) == sorted(m.name for m in B.MECHANICS)


def test_the_engine_passes_and_a_key_blind_model_does_not(scenarios):
    """The scoring has to tell the two apart: the engine's own frames pass every
    scenario; frames that ignore the keys (the control's, played for the plan too)
    fail every mechanic a key drives."""
    for s in scenarios:
        assert B.judge(s, s.plan, s.control)["pass"], s.mechanic
        blind = B.judge(s, s.control, s.control)
        key_free = s.mechanic in ("wall stops you", "enemy fires")
        assert blind["pass"] == key_free, s.mechanic


def test_the_readers_agree_with_the_engine(scenarios):
    for s in scenarios:
        t = s.truth["plan"]
        tl = B.Timeline.read(s.prompt[-1], s.plan, s.look)
        assert tl.kills == [min(k, 48) for k in t["kills"]]
        assert tl.lives == t["lives"]
        for h, visible, y in zip(tl.hero, t["visible"], t["hero_y"], strict=True):
            if visible and h is not None:
                assert h[0] == y


def test_saved_and_loaded_sets_are_the_same(scenarios, tmp_path):
    B.save(scenarios, tmp_path)
    back = B.load(tmp_path)
    for a, b in zip(scenarios, back, strict=True):
        np.testing.assert_array_equal(a.plan, b.plan)
        np.testing.assert_array_equal(a.prompt, b.prompt)
        assert a.plan_keys == b.plan_keys and a.mechanic == b.mechanic
        assert B.judge(b, b.plan, b.control)["pass"]


def test_a_model_runs_through_it(scenarios):
    torch = pytest.importorskip("torch")
    from tiny_world_model import bench
    from tiny_world_model.dit import DiT, DiTConfig

    torch.manual_seed(0)
    model = DiT(DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=1,
                          heads=2, causal=True, actions=20)).eval()
    results, frames = bench.run(model, scenarios[:3], B, steps=1, batch=4,
                                log=lambda *_: None)
    assert len(results) == 3
    assert all(f.shape[1:] == (64, 96) for f in frames.values())
