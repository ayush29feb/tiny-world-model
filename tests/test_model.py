"""Tests for the tokenizer, the DiT and flow matching."""

import itertools
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from games.dino import clip_stream  # noqa: E402
from games.dino.game import Action  # noqa: E402
from tiny_world_model.dit import (  # noqa: E402
    MIN_NOISE,
    REFERENCE_GAP,
    DiT,
    DiTConfig,
    block_causal_mask,
    rope_tables,
)
from tiny_world_model.flow import (  # noqa: E402
    Stream,
    action_sensitivity,
    clean_prefix,
    drop_actions,
    flow_matching_loss,
    rollout,
    sample,
    validation_loss,
)
from tiny_world_model.tokenizer import (  # noqa: E402
    Patching,
    patchify,
    to_bool,
    to_signed,
    unpatchify,
)

# A small model on short clips, so the tests run fast on CPU.
TINY = DiTConfig(frames=4, dim=32, depth=2, heads=2)


def real_clips(n: int, frames: int) -> torch.Tensor:
    clips = itertools.islice(clip_stream(seed=0, clip_len=frames - 1, num_bots=8), n)
    return torch.stack([torch.from_numpy(c.frames) for c in clips])


# --- tokenizer -------------------------------------------------------------------


def test_patchify_shapes():
    tokens = patchify(torch.zeros(2, 32, 48, 128))
    assert tokens.shape == (2, 16 * 6 * 16, 128)


def test_patchify_round_trip_is_exact_on_game_clips():
    clips = real_clips(3, frames=32)
    tokens = patchify(to_signed(clips))
    assert torch.equal(to_bool(unpatchify(tokens, 32, 48, 128)), clips)


def test_each_pixel_lands_in_the_right_token():
    clips = torch.zeros(1, 32, 48, 128)
    clips[0, 5, 20, 100] = 1  # frame 5, row 20, column 100
    tokens = patchify(clips)
    # frame 5 -> time slot 2 (offset 1); row 20 -> row slot 2 (offset 4);
    # column 100 -> column slot 12 (offset 4)
    token = (2 * 6 + 2) * 16 + 12
    value = (1 * 8 + 4) * 8 + 4
    assert tokens[0, token, value] == 1
    assert tokens.sum() == 1


def test_clip_size_must_divide_into_patches():
    with pytest.raises(ValueError, match="frames=33"):
        patchify(torch.zeros(1, 33, 48, 128))


def test_signed_round_trip():
    frames = real_clips(1, frames=4)
    signed = to_signed(frames)
    assert set(signed.unique().tolist()) == {-1.0, 1.0}
    assert torch.equal(to_bool(signed), frames)


def test_other_patch_sizes_round_trip():
    patching = Patching(patch_t=1, patch_h=4, patch_w=4)
    x = torch.randn(2, 3, 48, 128)
    tokens = patchify(x, patching)
    assert tokens.shape == (2, 3 * 12 * 32, 16)
    assert torch.equal(unpatchify(tokens, 3, 48, 128, patching), x)


# --- model -----------------------------------------------------------------------


def test_default_model_size():
    model = DiT()
    assert model.config.num_tokens == 1536
    assert 2_000_000 < model.num_params() < 3_000_000


def test_model_output_matches_input_and_starts_at_zero():
    model = DiT(TINY)
    x = torch.randn(2, TINY.num_tokens, 128)
    v = model(x, torch.rand(2))
    assert v.shape == x.shape
    # adaLN-Zero: an untrained model predicts zero velocity.
    assert torch.equal(v, torch.zeros_like(v))


def test_model_rejects_the_wrong_clip_size():
    with pytest.raises(ValueError, match="expected"):
        DiT(TINY)(torch.randn(1, 7, 128), torch.rand(1))


def test_loss_backpropagates_to_every_parameter():
    model = DiT(TINY)
    loss = flow_matching_loss(model, real_clips(2, frames=4))
    loss.backward()
    assert torch.isfinite(loss)
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for {missing}"


def test_loss_checks_clip_shape():
    with pytest.raises(ValueError, match="model expects"):
        flow_matching_loss(DiT(TINY), real_clips(1, frames=6))


def test_sample_shape_and_type():
    clips = sample(DiT(TINY), num_clips=2, steps=3)
    assert clips.shape == (2, 4, 48, 128)
    assert clips.dtype == torch.bool


def test_training_reduces_the_loss():
    torch.manual_seed(0)
    model = DiT(TINY)
    clips = real_clips(4, frames=4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    def avg_loss():
        with torch.no_grad():
            return sum(flow_matching_loss(model, clips).item() for _ in range(10)) / 10

    before = avg_loss()
    for _ in range(60):
        opt.zero_grad()
        flow_matching_loss(model, clips).backward()
        opt.step()
    assert avg_loss() < 0.7 * before


# --- schedule and validation loss -------------------------------------------------

from tiny_world_model.flow import (  # noqa: E402
    VALIDATION_TS,
    Schedule,
    sampling_times,
    shift_t,
)


def test_shift_moves_times_toward_noise_and_keeps_the_ends():
    t = torch.tensor([0.0, 0.5, 1.0])
    assert torch.allclose(shift_t(t, 1.0), t)
    assert torch.allclose(shift_t(t, 3.0), torch.tensor([0.0, 0.25, 1.0]))
    grid = torch.linspace(0, 1, 101)
    assert torch.all(shift_t(grid, 3.0) <= grid + 1e-6)
    assert torch.all(torch.diff(shift_t(grid, 3.0)) > 0), "shift must keep the order"


@pytest.mark.parametrize(
    "schedule, median, heavy_noise",
    [
        (Schedule("uniform", shift=1.0), 0.50, 0.30),
        (Schedule("logit_normal", shift=1.0), 0.50, 0.20),
        (Schedule(), 0.25, 0.60),  # the default: logit-normal shifted by 3
    ],
)
def test_schedule_concentrates_training_where_expected(schedule, median, heavy_noise):
    t = schedule.sample(200_000, "cpu", generator=torch.Generator().manual_seed(0))
    assert t.min() > 0 and t.max() < 1
    assert t.median().item() == pytest.approx(median, abs=0.01)
    assert (t < 0.3).float().mean().item() == pytest.approx(heavy_noise, abs=0.01)


def test_unknown_schedule_is_rejected():
    with pytest.raises(ValueError, match="unknown dist"):
        Schedule("cosine").sample(4, "cpu")


def test_sampling_times_run_from_noise_to_data():
    times = sampling_times(20, 3.0)
    assert times[0] == 0 and times[-1] == 1 and len(times) == 21
    assert torch.all(torch.diff(times) > 0)
    assert (times < 0.25).sum() > (times > 0.75).sum(), "more steps at high noise"


def test_validation_loss_is_deterministic():
    torch.manual_seed(0)
    model = DiT(TINY)
    for p in model.out.parameters():
        p.data.normal_(0, 0.1)  # make the output non-zero
    frames = real_clips(2, frames=4)
    noise = torch.randn(2, TINY.num_tokens, 128)
    first = validation_loss(model, frames, noise)
    torch.randn(100)  # disturb the global RNG: the result must not depend on it
    assert validation_loss(model, frames, noise) == first
    assert len(VALIDATION_TS) == 8 and VALIDATION_TS[0] == 0.0625


def test_untrained_validation_loss_is_the_velocity_size():
    # An untrained model predicts zero, so the loss is the mean of (x1 - x0)^2 = 1 + 1.
    frames = real_clips(2, frames=4)
    noise = torch.randn(2, TINY.num_tokens, 128, generator=torch.Generator().manual_seed(0))
    assert validation_loss(DiT(TINY), frames, noise) == pytest.approx(2.0, abs=0.05)


def test_sampling_with_a_shift_still_gives_bool_clips():
    clips = sample(DiT(TINY), num_clips=2, steps=4, shift=3.0)
    assert clips.shape == (2, 4, 48, 128) and clips.dtype == torch.bool


# --- 3D RoPE ----------------------------------------------------------------------

from tiny_world_model.dit import apply_rope, rope_axis_dims  # noqa: E402

GRID = (16, 6, 16)  # (time, rows, columns) of the default 32-frame clip


def token_index(t, r, c, grid=GRID):
    return (t * grid[1] + r) * grid[2] + c


def test_head_dims_split_evenly_across_the_three_axes():
    assert rope_axis_dims(32) == (12, 10, 10)
    for head_dim in (6, 8, 16, 32, 64, 96):
        dims = rope_axis_dims(head_dim)
        assert sum(dims) == head_dim and all(d % 2 == 0 and d > 0 for d in dims)
    for bad in (5, 4, 33):
        with pytest.raises(ValueError):
            rope_axis_dims(bad)


def test_rope_keeps_vector_lengths():
    cos, sin = rope_tables(GRID, 32, 100.0)
    x = torch.randn(2, 4, 1536, 32)
    assert torch.allclose(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-4)


def test_attention_scores_depend_only_on_the_offset_between_tokens():
    cos, sin = rope_tables(GRID, 32, 100.0)
    torch.manual_seed(0)
    q, k = torch.randn(32), torch.randn(32)

    def score(i, j):
        qi = apply_rope(q.expand(1536, 32), cos, sin)[i]
        kj = apply_rope(k.expand(1536, 32), cos, sin)[j]
        return (qi @ kj).item()

    # The same offset (2 later in time, 1 row down, 3 columns right) at three places.
    pairs = [((0, 0, 0), (2, 1, 3)), ((5, 2, 7), (7, 3, 10)), ((13, 4, 12), (15, 5, 15))]
    scores = [score(token_index(*a), token_index(*b)) for a, b in pairs]
    assert scores[1] == pytest.approx(scores[0], abs=1e-4)
    assert scores[2] == pytest.approx(scores[0], abs=1e-4)
    # A different offset gives a different score.
    assert score(token_index(0, 0, 0), token_index(2, 1, 4)) != pytest.approx(scores[0], abs=1e-3)


def test_each_axis_rotates_only_its_own_dimensions():
    cos, sin = rope_tables(GRID, 32, 100.0)
    x = torch.randn(32).expand(1536, 32)
    rotated = apply_rope(x, cos, sin)
    start = rotated[token_index(3, 2, 5)]
    # Moving along time changes only the time dimensions (the first 12), etc.
    for moved, axis_dims in (
        ((4, 2, 5), slice(0, 12)),
        ((3, 3, 5), slice(12, 22)),
        ((3, 2, 6), slice(22, 32)),
    ):
        diff = (rotated[token_index(*moved)] - start).abs() > 1e-6
        assert diff[axis_dims].any()
        diff[axis_dims] = False
        assert not diff.any(), f"moving to {moved} changed another axis's dimensions"


@pytest.mark.parametrize(
    "positions, learned, rope",
    [
        ("rope", False, True),
        ("learned", True, False),
        ("both", True, True),
    ],
)
def test_position_options(positions, learned, rope):
    model = DiT(DiTConfig(frames=4, dim=32, depth=2, heads=2, positions=positions))
    names = set(model.state_dict())
    assert ("pos_t" in names) is learned
    assert "rope_cos" not in names, "RoPE tables are rebuilt, not saved"
    assert hasattr(model, "rope_cos") is rope
    x = torch.randn(2, model.config.num_tokens, 128)
    assert model(x, torch.rand(2)).shape == x.shape


def test_unknown_positions_are_rejected():
    with pytest.raises(ValueError, match="positions"):
        DiT(DiTConfig(positions="sinusoidal"))


def test_rope_is_the_default():
    assert DiTConfig().positions == "rope"
    assert not any(n.startswith("pos_") for n, _ in DiT().named_parameters())


@pytest.mark.parametrize("attention", ["full", "factorized"])
def test_flops_per_clip_matches_torchs_own_counter(attention):
    """The analytic FLOPs count is what PyTorch measures for the same forward pass.

    The TFLOPS in the training log is derived from this formula, so if it drifts the
    speed numbers quietly become fiction -- and the two attention modes count
    differently, so both need pinning.
    """
    from torch.utils.flop_counter import FlopCounterMode

    config = DiTConfig(
        frames=4, height=16, width=16, dim=64, depth=2, heads=4, attention=attention
    )
    model = DiT(config)
    tokens = torch.randn(2, config.num_tokens, config.patching.patch_dim)
    t = torch.rand(2)

    with FlopCounterMode(display=False) as counted:
        model(tokens, t)

    predicted = 2 * config.flops_per_clip(backward=False)  # 2 clips in the batch
    assert counted.get_total_flops() == pytest.approx(predicted, rel=0.02)


def test_rope_rotates_a_stack_exactly_as_it_rotates_each_tensor():
    """Blocks rotate q and k stacked, in one call; that must equal rotating each.

    The saving is half the RoPE kernels per block. If apply_rope ever stopped
    broadcasting over leading dimensions it would silently change every attention
    score instead of failing, so pin it.
    """
    from tiny_world_model.dit import apply_rope, rope_tables

    cos, sin = rope_tables((2, 2, 2), head_dim=8, theta=100.0)
    q, k = torch.randn(3, 4, 8, 8), torch.randn(3, 4, 8, 8)

    stacked = apply_rope(torch.stack((q, k)), cos, sin)

    assert torch.equal(stacked[0], apply_rope(q, cos, sin))
    assert torch.equal(stacked[1], apply_rope(k, cos, sin))


def test_to_signed_still_matches_the_arithmetic_it_replaced():
    """One torch.where instead of `frames.float() * 2 - 1`, to the bit."""
    frames = real_clips(2, frames=4)
    assert torch.equal(to_signed(frames), frames.float() * 2 - 1)



@pytest.mark.parametrize("positions", ["rope", "learned", "both"])
def test_factorized_attention_runs_with_every_position_scheme(positions):
    """Factorized attention needs its own RoPE tables; the others must still work."""
    config = DiTConfig(
        frames=4, height=16, width=16, dim=64, depth=2, heads=4,
        attention="factorized", positions=positions,
    )
    model = DiT(config)
    tokens = torch.randn(2, config.num_tokens, config.patching.patch_dim)

    out = model(tokens, torch.rand(2))

    assert out.shape == tokens.shape
    assert torch.isfinite(out).all()


def test_factorized_attention_mixes_across_both_space_and_time():
    """Every token must be able to influence every other, even in two hops.

    Two blocks is the minimum for that: one to spread within a frame, one across
    time. If either half were wired wrong this would still run, so check the reach.
    """
    config = DiTConfig(
        frames=4, height=16, width=16, dim=64, depth=2, heads=4, attention="factorized"
    )
    model = DiT(config).eval()
    tokens = torch.zeros(1, config.num_tokens, config.patching.patch_dim)
    t = torch.rand(1)
    # adaLN-Zero starts every block as the identity and the output layer at zero, so
    # an untrained model returns zeros whatever it is given. Undo both, or this
    # measures nothing.
    torch.manual_seed(0)
    for block in model.blocks:
        torch.nn.init.normal_(block.modulation[-1].weight, std=0.02)
    torch.nn.init.normal_(model.out.weight, std=0.02)

    base = model(tokens, t)
    poked = tokens.clone()
    poked[0, 0] = 1.0  # the first token: frame 0, top-left
    moved = (model(poked, t) - base).abs().sum(dim=-1)[0]

    last_token_of_another_frame = config.num_tokens - 1
    assert moved[last_token_of_another_frame] > 0


# --- action conditioning ----------------------------------------------------------

TINY_ACTIONS = replace(TINY, actions=len(Action))


def real_actions(n: int, frames: int) -> torch.Tensor:
    clips = itertools.islice(clip_stream(seed=0, clip_len=frames - 1, num_bots=8), n)
    return torch.stack([torch.from_numpy(c.actions) for c in clips])


def woken(config: DiTConfig = TINY_ACTIONS) -> DiT:
    """A model whose output is not identically zero.

    adaLN-Zero starts every block as the identity and the output layer at zero, so a
    fresh model returns zeros whatever it is conditioned on, and every test of
    "did this change the answer?" would pass for the wrong reason.
    """
    torch.manual_seed(0)
    model = DiT(config)
    torch.nn.init.normal_(model.out.weight, std=0.1)
    for block in model.blocks:
        torch.nn.init.normal_(block.modulation[-1].weight, std=0.1)
    return model


def test_changing_one_action_changes_the_velocity():
    model = woken()
    x = torch.randn(2, TINY_ACTIONS.num_tokens, TINY_ACTIONS.patching.patch_dim)
    t = torch.rand(2)
    actions = torch.zeros(2, TINY_ACTIONS.frames - 1, dtype=torch.long)
    jumped = actions.clone()
    jumped[:, 1] = Action.JUMP
    assert not torch.allclose(model(x, t, actions), model(x, t, jumped))


def test_no_actions_means_the_null_action():
    """`None` has to be exactly the unconditional branch, or guidance steers from
    something the model was never trained on."""
    model = woken()
    x = torch.randn(2, TINY_ACTIONS.num_tokens, TINY_ACTIONS.patching.patch_dim)
    t = torch.rand(2)
    null = torch.full((2, TINY_ACTIONS.frames - 1), len(Action), dtype=torch.long)
    assert torch.equal(model(x, t, None), model(x, t, null))


def test_a_model_without_conditioning_refuses_actions():
    x = torch.randn(1, TINY.num_tokens, TINY.patching.patch_dim)
    with pytest.raises(ValueError, match="no action conditioning"):
        DiT(TINY)(x, torch.rand(1), torch.zeros(1, TINY.frames - 1, dtype=torch.long))


def test_actions_need_one_entry_per_gap_between_frames():
    model = DiT(TINY_ACTIONS)
    x = torch.randn(1, TINY_ACTIONS.num_tokens, TINY_ACTIONS.patching.patch_dim)
    with pytest.raises(ValueError, match="expected actions of shape"):
        model(x, torch.rand(1), torch.zeros(1, TINY_ACTIONS.frames, dtype=torch.long))


def test_an_unknown_action_is_rejected():
    model = DiT(TINY_ACTIONS)
    x = torch.randn(1, TINY_ACTIONS.num_tokens, TINY_ACTIONS.patching.patch_dim)
    too_big = torch.full((1, TINY_ACTIONS.frames - 1), len(Action) + 1, dtype=torch.long)
    with pytest.raises(ValueError, match="actions must be"):
        model(x, torch.rand(1), too_big)


def test_action_dropout_replaces_whole_sequences_and_leaves_the_rest_alone():
    actions = torch.randint(0, len(Action), (400, 8))
    dropped = drop_actions(actions, 0.25, null=len(Action))
    is_null = dropped.eq(len(Action))
    # Every sequence is either entirely null or entirely untouched.
    assert torch.equal(is_null.all(dim=1), is_null.any(dim=1))
    assert torch.equal(dropped[~is_null.any(dim=1)], actions[~is_null.any(dim=1)])
    assert 0.15 < is_null.all(dim=1).float().mean() < 0.35


def test_no_dropout_leaves_actions_untouched():
    actions = torch.randint(0, len(Action), (16, 8))
    assert torch.equal(drop_actions(actions, 0.0, null=len(Action)), actions)


def test_guidance_of_one_is_plain_conditional_sampling():
    model = woken()
    actions = real_actions(2, frames=TINY_ACTIONS.frames)
    kwargs = dict(num_clips=2, steps=3, actions=actions, threshold=False)
    plain = sample(model, generator=torch.Generator().manual_seed(0), **kwargs)
    guided = sample(model, generator=torch.Generator().manual_seed(0), guidance=1.0, **kwargs)
    assert torch.equal(plain, guided)


def test_guidance_above_one_moves_away_from_the_unconditional_answer():
    model = woken()
    actions = real_actions(2, frames=TINY_ACTIONS.frames)
    kwargs = dict(num_clips=2, steps=3, actions=actions, threshold=False)
    plain = sample(model, generator=torch.Generator().manual_seed(0), **kwargs)
    guided = sample(model, generator=torch.Generator().manual_seed(0), guidance=3.0, **kwargs)
    assert not torch.allclose(plain, guided)


def test_sampling_checks_it_has_one_action_sequence_per_clip():
    with pytest.raises(ValueError, match="action sequences for"):
        sample(DiT(TINY_ACTIONS), num_clips=4, steps=2, actions=real_actions(2, frames=4))


def test_conditioning_costs_no_matmuls():
    """An embedding lookup is a gather, so the TFLOPS figure stays honest."""
    assert replace(TINY, actions=3).flops_per_clip() == TINY.flops_per_clip()


def test_the_loss_and_gradients_reach_the_action_embedding():
    """On a woken model: with adaLN-Zero's zero output layer nothing upstream of it
    gets gradient at all, so a fresh model would pass this for the wrong reason."""
    model = woken()
    loss = flow_matching_loss(
        model, real_clips(2, frames=4), real_actions(2, frames=4), action_dropout=0.0
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert model.action_embed.weight.grad.abs().sum() > 0


def test_action_sensitivity_scores_the_same_clips_three_ways():
    model = woken()
    frames = real_clips(4, frames=TINY_ACTIONS.frames)
    # Spelled out rather than taken from the bots: over three frames in a quiet
    # stretch every clip's actions are NOOP, and then "wrong" is not wrong at all.
    actions = torch.tensor([[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 0, 1]])
    noise = torch.randn(4, TINY_ACTIONS.num_tokens, TINY_ACTIONS.patching.patch_dim)

    scores = action_sensitivity(model, frames, noise, actions)

    assert set(scores) == {"right", "wrong", "none"}
    assert scores["right"] == validation_loss(model, frames, noise, actions)
    # An untrained model has no reason to prefer the right actions, but it must at
    # least be *sensitive* to them, or the probe could never detect anything.
    assert len({round(v, 9) for v in scores.values()}) == 3


def test_a_model_that_ignores_its_actions_scores_the_same_three_ways():
    """The probe's null result, pinned: adaLN-Zero's output layer is zero, so this
    model's prediction cannot depend on anything, actions included."""
    model = DiT(TINY_ACTIONS)
    frames = real_clips(4, frames=TINY_ACTIONS.frames)
    actions = torch.tensor([[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 0, 1]])
    noise = torch.randn(4, TINY_ACTIONS.num_tokens, TINY_ACTIONS.patching.patch_dim)

    scores = action_sensitivity(model, frames, noise, actions)

    assert scores["right"] == scores["wrong"] == scores["none"]


# --- block-causal attention ------------------------------------------------------

# Eight frames at patch_t=2 gives four tubelet-frames, so there is a middle as well
# as two ends: enough for "the past" and "the future" to be distinct from "itself".
CAUSAL = replace(TINY, frames=8, causal=True)
BIDIRECTIONAL = replace(CAUSAL, causal=False)


def tubelet_frames(config: DiTConfig) -> int:
    return config.grid[1] * config.grid[2]  # tokens in one tubelet-frame


def leaks_backwards(config: DiTConfig) -> tuple[bool, bool]:
    """Change the last tubelet-frame's tokens; report what moved.

    Returns (did anything before it move, did it itself move). The second is the
    control: a perturbation that changed nothing anywhere would pass the first
    assertion for the wrong reason.
    """
    model = woken(config)
    hw = tubelet_frames(config)
    last = (config.grid[0] - 1) * hw
    x = torch.randn(1, config.num_tokens, config.patching.patch_dim)
    t = torch.rand(1)

    before = model(x, t)
    changed = x.clone()
    changed[:, last:] = torch.randn_like(changed[:, last:])
    after = model(changed, t)

    return (
        not torch.equal(before[:, :last], after[:, :last]),
        not torch.equal(before[:, last:], after[:, last:]),
    )


def test_block_causal_mask_allows_the_present_and_the_past():
    mask = block_causal_mask((4, 6, 16))
    hw = 6 * 16

    assert mask.shape == (4 * hw, 4 * hw)
    # A token in tubelet-frame 2 sees frames 0, 1 and 2 whole, and nothing after.
    row = mask[2 * hw + 5]
    assert row[: 3 * hw].all()
    assert not row[3 * hw :].any()
    # Within a tubelet-frame it is unrestricted in both directions -- that is the
    # "block" in block-causal, and why patch_t frames are generated together.
    assert mask[2 * hw][2 * hw + hw - 1] and mask[2 * hw + hw - 1][2 * hw]
    # Exactly the lower block triangle: (gt + 1) / 2gt of all pairs.
    assert mask.sum() == sum((i + 1) * hw * hw for i in range(4))


def test_a_causal_model_cannot_see_a_later_tubelet_frame():
    """The whole point. Nothing but attention mixes tokens, so if the mask is right
    the earlier outputs are identical to the bit, not merely close."""
    leaked, itself_changed = leaks_backwards(CAUSAL)
    assert not leaked
    assert itself_changed


def test_a_bidirectional_model_does_see_a_later_tubelet_frame():
    """The control that gives the test above its teeth: the same perturbation on the
    same architecture without the mask reaches every earlier token."""
    leaked, itself_changed = leaks_backwards(BIDIRECTIONAL)
    assert leaked
    assert itself_changed


def test_factorized_attention_is_causal_too():
    """Factorized attention takes no mask: its time half is a plain triangle, so it
    goes through is_causal instead. Same guarantee, so it gets the same test."""
    config = replace(CAUSAL, attention="factorized")
    leaked, itself_changed = leaks_backwards(config)
    assert not leaked
    assert itself_changed

    leaked, _ = leaks_backwards(replace(config, causal=False))
    assert leaked


def test_a_causal_model_still_conditions_on_its_actions():
    config = replace(CAUSAL, actions=len(Action))
    model = woken(config)
    x = torch.randn(2, config.num_tokens, config.patching.patch_dim)
    t = torch.rand(2)
    actions = torch.zeros(2, config.frames - 1, dtype=torch.long)
    jumped = actions.clone()
    jumped[:, 1] = Action.JUMP
    assert not torch.allclose(model(x, t, actions), model(x, t, jumped))


def test_an_action_does_not_reach_an_earlier_frame():
    """Conditioning must not smuggle the future in by the back door: each action is
    added to the tubelet-frame it produces, so a later action has to stay invisible."""
    config = replace(CAUSAL, actions=len(Action))
    model = woken(config)
    hw = tubelet_frames(config)
    last = (config.grid[0] - 1) * hw
    x = torch.randn(1, config.num_tokens, config.patching.patch_dim)
    t = torch.rand(1)
    actions = torch.zeros(1, config.frames - 1, dtype=torch.long)
    later = actions.clone()
    later[:, -1] = Action.JUMP  # the very last action, inside the last tubelet-frame

    assert torch.equal(model(x, t, actions)[:, :last], model(x, t, later)[:, :last])


def test_the_causal_mask_is_not_saved_in_checkpoints():
    """It is derived from the config, like the RoPE tables. A persistent buffer here
    would make every causal checkpoint unloadable by `seed_from_checkpoint`, which
    refuses a checkpoint holding tensors this model has no place for."""
    assert not any("causal" in key for key in DiT(CAUSAL).state_dict())


def test_a_causal_model_trains():
    torch.manual_seed(0)
    model = DiT(replace(CAUSAL, actions=len(Action)))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    frames = real_clips(4, frames=CAUSAL.frames)
    actions = real_actions(4, frames=CAUSAL.frames)

    losses = []
    for _ in range(20):
        loss = flow_matching_loss(model, frames, actions)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0]


# --- a flow time per tubelet-frame, clean-prefix training and rollout -------------


def test_one_time_for_the_clip_is_the_same_time_for_every_tubelet_frame():
    model = woken(CAUSAL)
    x = torch.randn(2, CAUSAL.num_tokens, CAUSAL.patching.patch_dim)
    t = torch.rand(2)
    per_block = t[:, None].expand(2, CAUSAL.grid[0])
    assert torch.allclose(model(x, t), model(x, per_block), atol=1e-6)


def test_a_later_tubelet_frames_noise_level_cannot_reach_an_earlier_one():
    """Each tubelet-frame's time modulates only its own tokens, and the mask keeps
    attention from carrying it back: so in a causal model, raising the noise level of
    the last tubelet-frame leaves every earlier output identical to the bit."""
    model = woken(CAUSAL)
    hw = tubelet_frames(CAUSAL)
    last = (CAUSAL.grid[0] - 1) * hw
    x = torch.randn(1, CAUSAL.num_tokens, CAUSAL.patching.patch_dim)
    t = torch.full((1, CAUSAL.grid[0]), 0.8)
    noisier = t.clone()
    noisier[:, -1] = 0.1

    before, after = model(x, t), model(x, noisier)

    assert torch.equal(before[:, :last], after[:, :last])
    assert not torch.allclose(before[:, last:], after[:, last:])


def test_the_model_rejects_a_flow_time_of_the_wrong_shape():
    model = DiT(CAUSAL)
    x = torch.randn(1, CAUSAL.num_tokens, CAUSAL.patching.patch_dim)
    with pytest.raises(ValueError, match="one per tubelet-frame"):
        model(x, torch.rand(1, CAUSAL.grid[0] + 1))


def test_clean_prefix_holds_the_first_frames_at_t_1():
    times = clean_prefix(torch.tensor([0.3, 0.7]), torch.tensor([0, 2]), 4)
    assert torch.allclose(times, torch.tensor([[0.3, 0.3, 0.3, 0.3], [1.0, 1.0, 0.7, 0.7]]))


class _FixedVelocity(torch.nn.Module):
    """Predicts zero everywhere except a huge value on the first `bad` tubelet-frames:
    if the loss looked at those at all, it would be enormous."""

    def __init__(self, config: DiTConfig, bad: int) -> None:
        super().__init__()
        self.config, self.bad = config, bad

    def forward(self, xt, t, actions=None):
        out = torch.zeros_like(xt)
        out[:, : self.bad * tubelet_frames(self.config)] = 1e6
        return out


def test_the_clean_prefix_is_left_out_of_the_loss():
    x1 = patchify(to_signed(real_clips(2, frames=CAUSAL.frames)), CAUSAL.patching)
    x0 = torch.randn_like(x1)
    hw = tubelet_frames(CAUSAL)

    loss = validation_loss(
        _FixedVelocity(CAUSAL, bad=2),
        unpatchify(x1, CAUSAL.frames, 48, 128, CAUSAL.patching) > 0,
        x0,
        ts=(0.5,),
        context=2,
    )

    # Zero predicted everywhere that counts, so the loss is the target's own size.
    assert loss == pytest.approx((x1 - x0)[:, 2 * hw :].square().mean().item(), rel=1e-5)


def test_training_with_a_clean_prefix_reaches_every_parameter():
    model = woken(replace(CAUSAL, actions=len(Action)))
    frames = real_clips(2, frames=CAUSAL.frames)
    actions = real_actions(2, frames=CAUSAL.frames)
    loss = flow_matching_loss(model, frames, actions, context_prob=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert not [n for n, p in model.named_parameters() if p.grad is None]


def test_rollout_returns_the_prompt_unchanged_and_generates_the_rest():
    model = woken(CAUSAL)
    prompt = real_clips(2, frames=CAUSAL.frames)
    gen = torch.Generator().manual_seed(0)

    clips = rollout(model, prompt, context=2, steps=2, generator=gen)

    assert clips.shape == prompt.shape and clips.dtype == torch.bool
    # Two tubelet-frames of context at patch_t = 2: four real frames, kept exactly.
    assert torch.equal(clips[:, :4], prompt[:, :4])
    assert not torch.equal(clips[:, 4:], prompt[:, 4:])


def test_rollout_only_reads_the_prompt_up_to_its_context():
    """What comes after the context in the prompt must not leak in: that is the
    future the model is meant to be predicting."""
    model = woken(CAUSAL)
    prompt = real_clips(2, frames=CAUSAL.frames)
    other_future = prompt.clone()
    other_future[:, 4:] = ~other_future[:, 4:]

    a = rollout(model, prompt, 2, steps=2, generator=torch.Generator().manual_seed(0))
    b = rollout(model, other_future, 2, steps=2, generator=torch.Generator().manual_seed(0))

    assert torch.equal(a, b)


def test_rollout_rejects_a_context_with_nothing_left_to_generate():
    with pytest.raises(ValueError, match="context"):
        rollout(DiT(CAUSAL), real_clips(1, frames=CAUSAL.frames), context=CAUSAL.grid[0])


# --- the KV cache and streaming ---------------------------------------------------

CAUSAL_ACT = replace(CAUSAL, actions=len(Action))


def _with_null_first(config: DiTConfig, actions: torch.Tensor) -> torch.Tensor:
    """Per-frame actions: frame f was produced by actions[f - 1]; frame 0 by nothing."""
    return torch.cat([torch.full((actions.shape[0], 1), config.actions), actions], dim=1)


def _append(past, kv):
    if past is None:
        return kv
    pairs = zip(past, kv, strict=True)
    return [(torch.cat([a, c], 2), torch.cat([b, d], 2)) for (a, b), (c, d) in pairs]


@pytest.mark.parametrize("predict", ["velocity", "data"])
def test_a_cached_tubelet_frame_matches_the_full_model(predict):
    """The cache's whole claim: 96 tokens plus the cached past give the velocity the
    full causal model gives for that tubelet-frame, with the past clean at t = 1."""
    config = replace(CAUSAL_ACT, predict=predict)
    model = woken(config)
    hw = tubelet_frames(config)
    x1 = patchify(to_signed(real_clips(2, frames=config.frames)), config.patching)
    actions = real_actions(2, frames=config.frames)
    per_frame = _with_null_first(config, actions)
    k, t = 2, 0.4
    noisy = x1.clone()
    noisy[:, k * hw :] = (1 - t) * torch.randn_like(noisy[:, k * hw :]) + t * x1[:, k * hw :]
    times = torch.tensor([[1.0] * k + [t] * (config.grid[0] - k)] * 2)
    with torch.no_grad():
        full = model(noisy, times, actions)[:, k * hw : (k + 1) * hw]

    past = None
    for j in range(k):
        _, kv = model.forward_block(
            x1[:, j * hw : (j + 1) * hw], torch.ones(2), per_frame[:, 2 * j : 2 * j + 2], past, j
        )
        past = _append(past, kv)
    cached, _ = model.forward_block(
        noisy[:, k * hw : (k + 1) * hw], torch.full((2,), t), per_frame[:, 2 * k : 2 * k + 2],
        past, k,
    )

    assert torch.allclose(cached, full, atol=1e-5)


def test_rope_tables_for_one_tubelet_frame_are_rows_of_the_full_table():
    full_cos, full_sin = rope_tables((4, 6, 16), 16, 100.0)
    cos, sin = rope_tables((1, 6, 16), 16, 100.0, offset=2)
    assert torch.equal(cos, full_cos[2 * 96 : 3 * 96])
    assert torch.equal(sin, full_sin[2 * 96 : 3 * 96])


def test_sliding_along_changes_nothing_but_the_positions():
    """With RoPE only differences of position count, so two tubelet-frames give the
    same velocity at positions 0 and 1 as at 40 and 41 -- which is what makes a
    window that slides past the clip length sound."""
    model = woken(CAUSAL_ACT)
    hw = tubelet_frames(CAUSAL_ACT)
    x1 = patchify(to_signed(real_clips(2, frames=CAUSAL_ACT.frames)), CAUSAL_ACT.patching)
    keys = torch.zeros(2, 2, dtype=torch.long)

    def velocity(start):
        _, past = model.forward_block(x1[:, :hw], torch.ones(2), keys, None, start)
        v, _ = model.forward_block(
            0.3 * x1[:, hw : 2 * hw], torch.full((2,), 0.3), keys, past, start + 1
        )
        return v

    assert torch.allclose(velocity(0), velocity(40), atol=1e-4)


def _stream(model, seed=0, **kw):
    prompt = real_clips(2, frames=CAUSAL_ACT.frames)[:, :4]
    actions = real_actions(2, frames=CAUSAL_ACT.frames)[:, :3]
    return Stream(model, prompt, actions, steps=2, generator=torch.Generator().manual_seed(seed),
                  **kw)


def test_a_stream_rolls_far_past_the_clip_and_keeps_its_window():
    model = woken(CAUSAL_ACT)  # built for 4 tubelet-frames
    stream = _stream(model)
    for _ in range(10):
        frames = stream.step(torch.full((2, 2), Action.JUMP))
        assert frames.shape == (2, 2, 48, 128) and frames.dtype == torch.bool
    assert stream.position == 2 + 10  # the 2 prompt tubelet-frames, then 10 more
    # The window is 4 tubelet-frames, the new one included: 3 stay cached.
    assert all(k.shape[2] == 3 * tubelet_frames(CAUSAL_ACT) for k, _ in stream.cache)


def test_a_stream_is_reproducible_from_its_generator():
    model = woken(CAUSAL_ACT)
    a, b = _stream(model), _stream(model)
    keys = torch.zeros(2, 2, dtype=torch.long)
    assert all(torch.equal(a.step(keys), b.step(keys)) for _ in range(3))


def test_a_stream_needs_a_causal_model():
    with pytest.raises(ValueError, match="block-causal"):
        _stream(woken(replace(CAUSAL_ACT, causal=False)))


def test_a_data_model_returns_the_velocity_its_clean_guess_implies():
    """predict="data": the network guesses the clean tokens and forward() returns
    v = (guess - x_t) / (1 - t), with 1 - t clamped, so everything downstream still
    receives velocity."""
    config = replace(CAUSAL_ACT, predict="data")
    model = woken(config)
    x = torch.randn(2, config.num_tokens, config.token_dim)
    t = torch.tensor([0.3, 0.99])
    with torch.no_grad():
        v = model(x, t)
        model.config = replace(config, predict="velocity")  # the raw output: the guess
        guess = model(x, t)
    expected = (guess - x) / torch.tensor([0.7, MIN_NOISE])[:, None, None]
    assert torch.allclose(v, expected, atol=1e-5)
    # Untrained, the guess is all zero: the velocity points from x_t to the origin.
    fresh = DiT(config)
    with torch.no_grad():
        assert torch.allclose(fresh(x, t), -x / torch.tensor([0.7, MIN_NOISE])[:, None, None])


def test_predict_must_be_velocity_or_data():
    with pytest.raises(ValueError, match="predict"):
        DiT(DiTConfig(predict="noise"))


# --- a reference: a clean picture of the world, always in context ----------------

REF = replace(CAUSAL_ACT, frames=10, reference=True)  # the reference + 4 tubelet-frames


def test_only_its_rope_position_marks_the_reference():
    """No learned vector: the reference is REFERENCE_GAP time steps before frame 0,
    the frames after it at 0, 1, 2, ... and nothing else differs."""
    model = DiT(REF)
    plain = DiT(replace(REF, reference=False))
    assert {n for n, _ in model.named_parameters()} == {n for n, _ in plain.named_parameters()}
    gt, gh, gw = REF.grid
    head = REF.dim // REF.heads
    cos, _ = rope_tables((1, gh, gw), head, REF.rope_theta, offset=-REFERENCE_GAP)
    frames_cos, _ = rope_tables((gt - 1, gh, gw), head, REF.rope_theta)
    hw = gh * gw
    assert torch.equal(model.rope_cos[:hw], cos)
    assert torch.equal(model.rope_cos[hw:], frames_cos)


def ref_clips(n: int) -> torch.Tensor:
    """Clips whose first tubelet-frame is a picture: the same frame twice."""
    clips = real_clips(n, frames=REF.frames)
    clips[:, 1] = clips[:, 0]
    return clips


def test_a_reference_sees_only_itself_and_every_frame_sees_it():
    model = woken(REF)
    hw = tubelet_frames(REF)
    x = patchify(to_signed(ref_clips(2)), REF.patching)
    t = torch.full((2,), 0.5)
    actions = real_actions(2, frames=REF.frames)
    with torch.no_grad():
        before = model(x, t, actions)
        later = x.clone()
        later[:, hw:] = torch.randn_like(later[:, hw:])
        after = model(later, t, actions)
        changed_ref = x.clone()
        changed_ref[:, :hw] = torch.randn_like(changed_ref[:, :hw])
        moved = model(changed_ref, t, actions)
    assert torch.equal(before[:, :hw], after[:, :hw])  # frames can't reach it
    assert not torch.allclose(before[:, hw:], moved[:, hw:])  # it reaches every frame


def test_a_reference_is_clean_whatever_time_the_clip_is_given():
    model = woken(REF)
    x = patchify(to_signed(ref_clips(2)), REF.patching)
    actions = real_actions(2, frames=REF.frames)
    gt = REF.grid[0]
    with torch.no_grad():
        one = model(x, torch.full((2,), 0.3), actions)
        per = model(x, torch.tensor([[1.0] + [0.3] * (gt - 1)] * 2), actions)
    assert torch.equal(one, per)


@pytest.mark.parametrize("k", [1, 3])
def test_a_cached_frame_with_a_reference_matches_the_full_model(k):
    """k = 1: the first frame made with only the reference before it -- a game started
    from a single picture."""
    model = woken(REF)
    hw = tubelet_frames(REF)
    x1 = patchify(to_signed(ref_clips(2)), REF.patching)
    actions = real_actions(2, frames=REF.frames)
    per_frame = _with_null_first(REF, actions)
    t = 0.4
    noisy = x1.clone()
    noisy[:, k * hw :] = (1 - t) * torch.randn_like(noisy[:, k * hw :]) + t * x1[:, k * hw :]
    times = torch.tensor([[1.0] * k + [t] * (REF.grid[0] - k)] * 2)
    with torch.no_grad():
        full = model(noisy, times, actions)[:, k * hw : (k + 1) * hw]
    past = None
    for j in range(k):  # the reference REFERENCE_GAP before frame 0, then frames 0, 1, ...
        position = -REFERENCE_GAP if j == 0 else j - 1
        _, kv = model.forward_block(x1[:, j * hw : (j + 1) * hw], torch.ones(2),
                                    per_frame[:, 2 * j : 2 * j + 2], past, position)
        past = _append(past, kv)
    cached, _ = model.forward_block(noisy[:, k * hw : (k + 1) * hw], torch.full((2,), t),
                                    per_frame[:, 2 * k : 2 * k + 2], past, k - 1)
    assert torch.allclose(cached, full, atol=1e-5)


def test_moving_cached_keys_in_time_is_exact():
    """The reference sees only itself, so all its keys, every layer's, are the ones
    it would have had at any other position, turned by RoPE's time angle."""
    model = woken(REF)
    hw = tubelet_frames(REF)
    ref = patchify(to_signed(ref_clips(2)), REF.patching)[:, :hw]
    null = torch.full((2, 2), REF.actions)
    with torch.no_grad():
        _, at0 = model.forward_block(ref, torch.ones(2), null, None, 0)
        _, at7 = model.forward_block(ref, torch.ones(2), null, None, 7)
    for (k_moved, v_moved), (k7, v7) in zip(model.move_in_time(at0, 7), at7, strict=True):
        assert torch.allclose(k_moved, k7, atol=1e-5)
        assert torch.allclose(v_moved, v7, atol=1e-6)


def test_a_stream_keeps_its_reference_just_before_the_window():
    model = woken(REF)
    hw = tubelet_frames(REF)
    prompt = ref_clips(2)[:, :4]  # the reference and one tubelet of frames
    actions = real_actions(2, frames=REF.frames)[:, :3]
    stream = Stream(model, prompt, actions, steps=2, generator=torch.Generator().manual_seed(0))
    assert stream.ref_position == -REFERENCE_GAP and stream.position == 1
    for _ in range(9):
        frames = stream.step(torch.zeros(2, 2, dtype=torch.long))
        assert frames.shape == (2, 2, 48, 128)
    # A window of 5: the reference, 3 cached tubelet-frames and the new one.
    cached = stream.cache[0][0].shape[2] // hw
    assert cached == 3
    assert stream.ref_position == stream.position - cached - REFERENCE_GAP
    assert all(k.shape[2] == hw for k, _ in stream.ref_kv)


def test_sampling_with_a_reference_gives_it_back_unchanged():
    model = woken(replace(REF, causal=False))
    clips = ref_clips(2)
    out = sample(model, 2, steps=2, actions=real_actions(2, frames=REF.frames),
                 reference=clips[:, :2], generator=torch.Generator().manual_seed(0))
    assert torch.equal(out[:, :2], clips[:, :2])
    with pytest.raises(ValueError, match="reference"):
        sample(model, 2, steps=2)


# --- QK-norm ----------------------------------------------------------------------

def test_without_qk_norm_the_model_has_the_same_tensors_as_before():
    plain = {n for n, _ in DiT(CAUSAL_ACT).named_parameters()}
    assert not any("q_norm" in n or "k_norm" in n for n in plain)
    normed = {n for n, _ in DiT(replace(CAUSAL_ACT, qk_norm=True)).named_parameters()}
    assert normed - plain == {f"blocks.{i}.{q}_norm.weight" for i in range(CAUSAL_ACT.depth)
                              for q in "qk"}


def test_qk_norm_bounds_the_attention_scores():
    """With q and k normalised, a score is at most |scale|^2 * sqrt(head_dim) however
    large the projections grow."""
    from tiny_world_model.dit import split_heads

    config = replace(CAUSAL_ACT, qk_norm=True)
    model = woken(config)
    block = model.blocks[0]
    with torch.no_grad():
        block.qkv.weight.mul_(1000)  # projections run away
        h = torch.randn(2, 10, config.dim)
        q, k, _ = split_heads(h, block.qkv, block.heads, None, block.qk_norms())
        hd = config.dim // config.heads
        scores = (q @ k.transpose(-1, -2)) / hd ** 0.5
    assert scores.abs().max() <= hd ** 0.5 + 1e-3


def test_a_cached_frame_with_qk_norm_matches_the_full_model():
    config = replace(REF, qk_norm=True)
    model = woken(config)
    with torch.no_grad():
        for block in model.blocks:  # scales away from 1, so the norms are really in play
            block.q_norm.weight.uniform_(0.5, 2.0)
            block.k_norm.weight.uniform_(0.5, 2.0)
    hw = tubelet_frames(config)
    x1 = patchify(to_signed(ref_clips(2)), config.patching)
    actions = real_actions(2, frames=config.frames)
    per_frame = _with_null_first(config, actions)
    k, t = 3, 0.4
    noisy = x1.clone()
    noisy[:, k * hw :] = (1 - t) * torch.randn_like(noisy[:, k * hw :]) + t * x1[:, k * hw :]
    times = torch.tensor([[1.0] * k + [t] * (config.grid[0] - k)] * 2)
    with torch.no_grad():
        full = model(noisy, times, actions)[:, k * hw : (k + 1) * hw]
    past = None
    for j in range(k):
        position = -REFERENCE_GAP if j == 0 else j - 1
        _, kv = model.forward_block(x1[:, j * hw : (j + 1) * hw], torch.ones(2),
                                    per_frame[:, 2 * j : 2 * j + 2], past, position)
        past = _append(past, kv)
    cached, _ = model.forward_block(noisy[:, k * hw : (k + 1) * hw], torch.full((2,), t),
                                    per_frame[:, 2 * k : 2 * k + 2], past, k - 1)
    assert torch.allclose(cached, full, atol=1e-5)


def test_a_stream_can_start_from_the_reference_alone():
    from tiny_world_model.dit import REFERENCE_GAP as gap

    model = woken(REF)
    hw = tubelet_frames(REF)
    picture = ref_clips(1)[:, :2]  # the reference only: one picture, twice
    stream = Stream(model, picture, torch.full((1, 1), REF.actions), steps=2,
                    generator=torch.Generator().manual_seed(0))
    assert stream.position == 0 and stream.ref_position == -gap and stream.cache is None
    for _ in range(7):
        frames = stream.step(torch.zeros(1, 2, dtype=torch.long))
        assert frames.shape == (1, 2, 48, 128)
    cached = stream.cache[0][0].shape[2] // hw
    assert cached == 3 and stream.ref_position == stream.position - cached - gap


@pytest.mark.parametrize("reference", [False, True])
def test_every_attention_kernel_computes_the_same_block_causal_attention(reference):
    """sdpa (a dense mask), flex (a block mask) and chunked (one unmasked call per
    tubelet-frame) are three ways to compute one thing: same outputs, same gradients.
    A bidirectional control differs, so the comparison is not vacuous."""
    from tiny_world_model.dit import DiT, DiTConfig

    cfg = DiTConfig(frames=8 if reference else 6, height=16, width=16, dim=32, depth=2,
                    heads=2, causal=True, actions=3, reference=reference)
    torch.manual_seed(0)
    base = DiT(cfg)
    with torch.no_grad():  # adaLN-Zero starts every output at exactly 0: make it a real net
        for w in base.parameters():
            w.normal_(0, 0.2)
    x = torch.randn(2, cfg.num_tokens, cfg.token_dim)
    t = torch.rand(2)
    a = torch.randint(0, 3, (2, cfg.frames - 1))

    def run(model):
        model.zero_grad()
        out = model(x, t, a)
        out.pow(2).mean().backward()
        return out.detach(), base.blocks[0].qkv.weight.grad.clone() if model is base else \
            model.blocks[0].qkv.weight.grad.clone()

    want, want_grad = run(base)
    chunked = DiT(replace(cfg, attention_kernel="chunked"))
    chunked.load_state_dict(base.state_dict())
    got, got_grad = run(chunked)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(got_grad, want_grad, atol=1e-5, rtol=1e-4)
    # FlexAttention has no backward on the CPU: its outputs here, its gradients on CUDA.
    flexed = DiT(replace(cfg, attention_kernel="flex"))
    flexed.load_state_dict(base.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(flexed(x, t, a), want, atol=1e-5, rtol=1e-4)
    loose = DiT(replace(cfg, causal=False))
    loose.load_state_dict(base.state_dict())
    assert not torch.allclose(loose(x, t, a), want, atol=1e-3)


def test_an_unknown_attention_kernel_is_refused():
    from tiny_world_model.dit import DiT, DiTConfig

    with pytest.raises(ValueError, match="attention_kernel"):
        DiT(DiTConfig(frames=4, dim=32, depth=1, heads=2, attention_kernel="fast"))
