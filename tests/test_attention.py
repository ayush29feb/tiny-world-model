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


def test_exported_maps_keep_each_blocks_share(model):
    """4 bits are enough for what the viewer shows: every row's heatmap (sqrt of w over
    its peak) to within one level, and each block's share of a row to about 1%."""
    from tiny_world_model.attention import LEVELS, decode_maps, encode_maps

    frames, acts = prompt()
    rec = record_rollout(model, frames, acts, np.random.default_rng(3).integers(0, 5, 8),
                         steps=3, seed=1)
    probs, first, _ = pass_attention(model, rec, 5, 0)
    p = probs.float().numpy()
    hw = 96
    back, got_first = decode_maps(encode_maps(p, first, hw))
    assert got_first == first and back.shape == (p.size // p.shape[-1], p.shape[-1])
    want = p.reshape(back.shape)
    level = np.sqrt(want / want.max(-1, keepdims=True)) * LEVELS
    # half a level, plus the float16 rounding of each row's peak
    assert np.abs(np.sqrt(back / want.max(-1, keepdims=True)) * LEVELS - level).max() < 0.52
    share = lambda x: (x / x.sum(-1, keepdims=True)).reshape(len(x), -1, hw).sum(-1)  # noqa: E731
    assert np.abs(share(back) - share(want)).max() < 0.05


def test_export_writes_the_page_meta_and_one_file_per_pass_shown(model, tmp_path):
    import json

    from tiny_world_model.attention import export

    frames, acts = prompt()
    rec = record_rollout(model, frames, acts, np.random.default_rng(4).integers(0, 5, 4),
                         steps=3, seed=2)
    export(model, rec, tmp_path, passes=(0, 3))
    meta = json.loads((tmp_path / "data" / "meta.json").read_text())
    assert meta["passes"][0] == [[1.0, 0]]  # a prompt block: only its caching pass
    assert [i for _, i in meta["passes"][2]] == [0, 3]  # steps=3: pass 3 is the caching one
    files = {f.name for f in (tmp_path / "data").iterdir()}
    assert files == {"meta.json"} | {f"b{b}_p{i}.bin" for b, ps in enumerate(meta["passes"])
                                     for _, i in ps}
    page = (tmp_path / "index.html").read_text()
    assert 'window.ATTN_DATA = "data/"' in page and "<!-- static -->" not in page
