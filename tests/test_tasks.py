"""The video and world tasks: what each validates and what its sample GIF shows."""

import itertools

import numpy as np
import pytest
import torch

from tiny_world_model.dit import DiT, DiTConfig
from tiny_world_model.tasks import STRIP, key_strips, make_task, with_keys
from tiny_world_model.train import TrainConfig


def config(**kw):
    m = DiTConfig(frames=16, height=64, width=96, channels=4, dim=32, depth=1, heads=2,
                  predict="data", causal=True, actions=12, buttons="gunner")
    base = dict(model=m, game="gunner", look="jungle", sample_clips=2, sample_steps=2,
                val_clips=2, device="cpu")
    return TrainConfig.from_dict({**base, **kw})


@pytest.fixture(scope="module")
def clips():
    from games.gunner.rollout import clip_stream

    return list(itertools.islice(clip_stream(1, clip_len=15, look="jungle"), 2))


def test_auto_picks_the_world_task_for_a_causal_model_trained_on_prefixes(clips):
    assert make_task(config(context_prob=0.5), "cpu", clips, clips).name == "world"
    assert make_task(config(context_prob=0.0), "cpu", clips, clips).name == "video"
    with pytest.raises(ValueError, match="causal"):
        from dataclasses import replace

        cfg = config(task="world")  # a flat name; it lives in cfg.eval
        make_task(replace(cfg, model=replace(cfg.model, causal=False)), "cpu", clips, clips)


def test_the_world_gif_is_the_real_clip_beside_a_rollout_from_its_first_frames(clips):
    cfg = config(context_prob=0.5)
    task = make_task(cfg, "cpu", clips, clips)
    torch.manual_seed(0)
    out = task.samples(DiT(cfg.model).eval())
    assert out.shape == (4, 16, 64 + STRIP, 96)  # real 0, model 0, real 1, model 1
    np.testing.assert_array_equal(out[0, :, :64], clips[0].frames[:16])
    np.testing.assert_array_equal(out[1, :8, :64], clips[0].frames[:8])  # the prompt
    np.testing.assert_array_equal(out[0, :, 64:], out[1, :, 64:])  # the same keys
    assert set(task.validate(DiT(cfg.model).eval())) == {"val_loss", "val_rollout"}


def test_key_strips_light_the_held_buttons():
    from games.palette import Color

    # gunner ids: 0 nothing, 11 right + jump + fire, -1 no action (frame 0)
    strip = key_strips(np.array([[0, 11, -1]]), "gunner", 96, colour=True)[0]
    cells = [strip[:, :, i * 24 + 12] for i in range(4)]  # left, right, jump, fire
    lit = [bool((c == Color.YELLOW).any(axis=1)[f]) for f in range(3) for c in cells]
    assert lit == [False] * 4 + [False, True, True, True] + [False] * 4
    framed = with_keys(np.zeros((1, 3, 8, 96), np.uint8), np.array([[11, 0]]), "gunner")
    assert framed.shape == (1, 3, 8 + STRIP, 96)
    assert not (framed[0, 0, 8:] == Color.YELLOW).any()  # frame 0: no key made it
