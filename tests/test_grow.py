"""Growing a model wider must not change what it computes."""

import torch

from tiny_world_model.dit import DiT, DiTConfig
from tiny_world_model.grow import widen

CONFIG = DiTConfig(frames=4, height=16, width=16, dim=32, depth=2, heads=2, channels=4,
                   actions=12, buttons="gunner", causal=True, predict="data")


def trained_like(config: DiTConfig) -> DiT:
    """A model with every weight random -- adaLN-Zero's zero gates and output layer
    would make any widening look exact."""
    torch.manual_seed(0)
    model = DiT(config)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.2)
    return model.eval()


def test_a_wider_model_computes_the_same():
    small = trained_like(CONFIG)
    state, config = widen(small.state_dict(), CONFIG, noise=0.05)
    assert (config.dim, config.heads) == (64, 4)
    wide = DiT(config).eval()
    wide.load_state_dict(state)  # strict: every tensor has its place and shape
    n = CONFIG.num_tokens
    x = torch.randn(3, n, CONFIG.token_dim)
    t = torch.rand(3, CONFIG.grid[0])
    actions = torch.randint(0, 12, (3, CONFIG.frames - 1))
    with torch.no_grad():
        want, got = small(x, t, actions), wide(x, t, actions)
    assert want.abs().mean() > 0.1  # the model is not trivially zero
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_the_cached_rollout_path_computes_the_same():
    small = trained_like(CONFIG)
    state, config = widen(small.state_dict(), CONFIG)
    wide = DiT(config).eval()
    wide.load_state_dict(state)
    hw = CONFIG.grid[1] * CONFIG.grid[2]
    x = torch.randn(2, hw, CONFIG.token_dim)
    t = torch.full((2,), 0.3)
    keys = torch.randint(0, 12, (2, 2))
    v_small, past_small = small.forward_block(x, t, keys, None, 0)
    v_wide, past_wide = wide.forward_block(x, t, keys, None, 0)
    torch.testing.assert_close(v_wide, v_small, rtol=1e-4, atol=1e-4)
    v_small, _ = small.forward_block(x, t, keys, past_small, 1)
    v_wide, _ = wide.forward_block(x, t, keys, past_wide, 1)
    torch.testing.assert_close(v_wide, v_small, rtol=1e-4, atol=1e-4)


def test_the_two_copies_can_drift_apart():
    """With noise the halves of each split weight differ, so their gradients do too;
    without it they would stay copies forever."""
    small = trained_like(CONFIG)
    state, _ = widen(small.state_dict(), CONFIG, noise=0.05)
    w = state["blocks.0.mlp.2.weight"]
    left, right = w.chunk(2, dim=1)
    assert not torch.allclose(left, right)
    same, _ = widen(small.state_dict(), CONFIG, noise=0.0)
    left, right = same["blocks.0.mlp.2.weight"].chunk(2, dim=1)
    assert torch.equal(left, right)
