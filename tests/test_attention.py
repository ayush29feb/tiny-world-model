"""Attention maps: the capture must compute exactly what the model computes."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tiny_world_model.attention import (  # noqa: E402
    block_attention,
    pass_attention,
    record_rollout,
)
from tiny_world_model.dit import DiT, DiTConfig  # noqa: E402
from tiny_world_model.flow import Stream  # noqa: E402

CONFIG = DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=2, heads=2,
                   causal=True, actions=5, predict="data")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = DiT(CONFIG)
    torch.nn.init.normal_(m.out.weight, std=0.1)
    for block in m.blocks:
        torch.nn.init.normal_(block.modulation[-1].weight, std=0.1)
    return m.eval()


def prompt():
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 16, (4, 64, 96)).astype(np.uint8)
    return frames, rng.integers(0, 5, 3)


def test_the_capture_is_forward_block(model):
    """Same velocity and same keys and values as the model's own cached pass, and
    probabilities that are a distribution over the past and the block itself."""
    c = model.config
    hw = c.grid[1] * c.grid[2]
    first = torch.randn(1, hw, c.token_dim)
    _, past = model.forward_block(first, torch.ones(1), torch.tensor([[1, 2]]), None, 0)
    x, t, fa = torch.randn(1, hw, c.token_dim), torch.tensor([0.3]), torch.tensor([[4, 4]])
    want_v, want_kv = model.forward_block(x, t, fa, past, 1)
    v, kv, probs = block_attention(model, x, t, fa, past, 1)
    torch.testing.assert_close(v, want_v, atol=1e-5, rtol=1e-5)
    for (k, vv), (wk, wv) in zip(kv, want_kv, strict=True):
        torch.testing.assert_close(k, wk)
        torch.testing.assert_close(vv, wv)
    assert probs.shape == (1, c.depth, c.heads, hw, 2 * hw)
    torch.testing.assert_close(probs.sum(-1), torch.ones(probs.shape[:-1]))


def test_every_recomputed_pass_gives_the_rollouts_own_velocity(model):
    """Long enough for the window (4 tubelet-frames here) to slide, which is where a
    plain forward over the window would go wrong: the cached keys and values of a
    block still carry what it saw of blocks that have since left the window."""
    frames, acts = prompt()
    keys = np.random.default_rng(1).integers(0, 5, 12)
    rec = record_rollout(model, frames, acts, keys, steps=3, seed=0)
    assert len(rec.passes) == 2 + 6 and len(rec.frames) == 16
    for block in range(rec.prompt_blocks, len(rec.passes)):
        for step, (_, _, v) in enumerate(rec.passes[block][:-1]):
            probs, first, got = pass_attention(model, rec, block, step)
            torch.testing.assert_close(got, v[0], atol=1e-5, rtol=1e-5)
            assert first == max(0, block - 3)
            torch.testing.assert_close(probs.sum(-1), torch.ones(probs.shape[:-1]))


def test_the_recorded_rollout_is_the_stream_rollout(model):
    frames, acts = prompt()
    keys = np.random.default_rng(2).integers(0, 5, 8)
    rec = record_rollout(model, frames, acts, keys, steps=3, seed=5)
    stream = Stream(model, torch.from_numpy(frames)[None], torch.from_numpy(acts)[None],
                    steps=3, generator=torch.Generator().manual_seed(5))
    made = [stream.step(torch.from_numpy(keys[i : i + 2])[None]).numpy()[0]
            for i in range(0, 8, 2)]
    assert np.array_equal(rec.frames[4:], np.concatenate(made))
    assert rec.per_frame.tolist() == [5, *acts.tolist(), *keys.tolist()]
