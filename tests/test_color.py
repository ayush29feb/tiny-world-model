"""Colour frames through the model: palette indices as binary planes."""

import itertools

import pytest

torch = pytest.importorskip("torch")

from games.explore.game import Action  # noqa: E402
from games.explore.rollout import clip_stream  # noqa: E402
from tiny_world_model.dit import DiT, DiTConfig  # noqa: E402
from tiny_world_model.flow import Stream, flow_matching_loss, sample  # noqa: E402
from tiny_world_model.tokenizer import decode, encode, patchify, to_signed  # noqa: E402

COLOR = DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=2, heads=2,
                  causal=True, actions=len(Action), predict="data")


def explore_clips(n, frames=8):
    clips = list(itertools.islice(clip_stream(seed=0, clip_len=frames - 1, max_walk=60), n))
    return (torch.stack([torch.from_numpy(c.frames) for c in clips]),
            torch.stack([torch.from_numpy(c.actions) for c in clips]))


def test_colour_frames_round_trip_exactly():
    frames, _ = explore_clips(3, frames=32)
    tokens = encode(frames, channels=4)
    assert tokens.shape == (3, 16 * 8 * 12, 4 * 128)
    assert set(tokens.unique().tolist()) == {-1.0, 1.0}
    assert torch.equal(decode(tokens, 32, 64, 96, channels=4), frames)


def test_every_palette_index_survives():
    frames = torch.arange(16, dtype=torch.uint8).repeat(2 * 64 * 96 // 16).reshape(1, 2, 64, 96)
    assert torch.equal(decode(encode(frames, channels=4), 2, 64, 96, channels=4), frames)


def test_black_and_white_encoding_is_unchanged():
    frames = torch.rand(2, 4, 48, 128) > 0.5
    assert torch.equal(encode(frames), patchify(to_signed(frames)))


def test_a_colour_model_trains_samples_and_streams():
    torch.manual_seed(0)
    model = DiT(COLOR)
    assert model.embed.in_features == 512 and model.out.out_features == 512
    frames, actions = explore_clips(2)
    loss = flow_matching_loss(model, frames, actions, context_prob=0.5)
    loss.backward()
    assert torch.isfinite(loss)
    clips = sample(model, 1, steps=2, actions=actions[:1])
    assert clips.shape == (1, 8, 64, 96) and clips.dtype == torch.uint8 and clips.max() < 16
    stream = Stream(model, frames[:1, :4], actions[:1, :3], steps=2,
                    generator=torch.Generator().manual_seed(0))
    block = stream.step(torch.full((1, 2), int(Action.RIGHT)))
    assert block.shape == (1, 2, 64, 96) and block.dtype == torch.uint8


def test_a_black_and_white_checkpoint_still_reads_as_one_channel():
    from tiny_world_model.train import _LEGACY_MODEL_SETTINGS

    assert _LEGACY_MODEL_SETTINGS["channels"] == 1


# colors="rgb": each pixel as its palette colour's RGB in -1..1, 3 planes.
RGB = DiTConfig(frames=8, height=64, width=96, channels=3, colors="rgb", dim=32, depth=2,
                heads=2, causal=True, actions=len(Action), predict="data")


def test_rgb_frames_round_trip_exactly():
    frames, _ = explore_clips(3, frames=32)
    tokens = encode(frames, channels=3, colors="rgb")
    assert tokens.shape == (3, 16 * 8 * 12, 3 * 128)
    assert tokens.min() >= -1 and tokens.max() <= 1
    assert torch.equal(decode(tokens, 32, 64, 96, channels=3, colors="rgb"), frames)
    every = torch.arange(16, dtype=torch.uint8).repeat(2 * 64 * 96 // 16).reshape(1, 2, 64, 96)
    assert torch.equal(decode(encode(every, channels=3, colors="rgb"), 2, 64, 96,
                              channels=3, colors="rgb"), every)


def test_rgb_tokens_are_the_palette_colours():
    from games.palette import PALETTE

    frames = torch.full((1, 2, 8, 8), 7, dtype=torch.uint8)  # GRASS everywhere
    token = encode(frames, channels=3, colors="rgb")[0, 0]  # red plane, green, blue
    expected = torch.tensor(PALETTE[7], dtype=torch.float32) / 127.5 - 1
    assert torch.allclose(token.reshape(3, -1), expected[:, None].expand(3, 128))


def test_snapping_gives_the_exact_tokens_of_the_decoded_frame():
    from tiny_world_model.tokenizer import snap

    frames, _ = explore_clips(1, frames=2)
    clean = encode(frames, channels=3, colors="rgb")
    noisy = clean + 0.05 * torch.randn(clean.shape, generator=torch.Generator().manual_seed(0))
    assert torch.equal(snap(noisy, "rgb"), clean)
    bits = encode(frames, channels=4)
    assert torch.equal(snap(bits * 0.3, "bits"), bits)


def test_an_rgb_model_trains_samples_and_streams():
    torch.manual_seed(0)
    model = DiT(RGB)
    assert model.embed.in_features == 384 and model.out.out_features == 384
    frames, actions = explore_clips(2)
    loss = flow_matching_loss(model, frames, actions, context_prob=0.5)
    loss.backward()
    assert torch.isfinite(loss)
    clips = sample(model, 1, steps=2, actions=actions[:1])
    assert clips.shape == (1, 8, 64, 96) and clips.dtype == torch.uint8 and clips.max() < 16
    stream = Stream(model, frames[:1, :4], actions[:1, :3], steps=2,
                    generator=torch.Generator().manual_seed(0))
    block = stream.step(torch.full((1, 2), int(Action.RIGHT)))
    assert block.shape == (1, 2, 64, 96) and block.dtype == torch.uint8


def test_rgb_needs_three_channels():
    with pytest.raises(ValueError, match="channels=3"):
        DiT(DiTConfig(height=64, width=96, channels=4, colors="rgb", dim=32, depth=1, heads=2))
    with pytest.raises(ValueError, match="colors must be"):
        DiT(DiTConfig(height=64, width=96, channels=4, colors="hsv", dim=32, depth=1, heads=2))


def test_the_colors_group_switches_a_colour_game_to_rgb():
    pytest.importorskip("hydra")
    from tiny_world_model.config import compose

    bits = compose(["game=explore"]).model
    assert (bits.channels, bits.colors) == (4, "bits")
    rgb = compose(["game=gunner", "task=world", "colors=rgb"]).model
    assert (rgb.channels, rgb.colors, rgb.predict) == (3, "rgb", "data")
    from tiny_world_model.train import _LEGACY_MODEL_SETTINGS

    assert _LEGACY_MODEL_SETTINGS["colors"] == "bits"
