"""The browser export: ONNX graphs, and the play loop the page runs on them."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from games.dino import Action  # noqa: E402
from games.dino.measure import altitude_trace, shows_game_over  # noqa: E402
from tiny_world_model.dit import DiT, DiTConfig  # noqa: E402
from tiny_world_model.flow import Stream  # noqa: E402
from tiny_world_model.web import OnnxStream, export  # noqa: E402

CONFIG = DiTConfig(frames=8, dim=32, depth=2, heads=2, causal=True, actions=len(Action))


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A small playable model with float16-exact weights, like the released ones, so
    storing them as float16 in the ONNX file changes nothing."""
    torch.manual_seed(0)
    model = DiT(CONFIG)
    torch.nn.init.normal_(model.out.weight, std=0.1)
    for block in model.blocks:
        torch.nn.init.normal_(block.modulation[-1].weight, std=0.1)
    model.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
    out = export(model.eval(), tmp_path_factory.mktemp("web"))
    return model, out, json.loads((out / "meta.json").read_text())


def prompt(out, i):
    p = json.loads((out / "prompts.json").read_text())
    bits = np.fromfile(out / "prompts.bin", np.uint8).reshape(p["count"], p["frames"], 48, -1)
    return np.unpackbits(bits, axis=-1).astype(bool)[i], np.array(p["actions"][i])


def test_the_browser_loop_gives_exactly_the_frames_stream_gives(exported):
    """OnnxStream is the spec the page's JavaScript follows: fixed-size cache, roll
    graph, hidden slots, RoPE tables per position. It has to match flow.Stream."""
    model, out, meta = exported
    frames, actions = prompt(out, 0)
    frames = frames[:4]  # 2 tubelet-frames of prompt for this 4-tubelet-frame model
    reference = Stream(model, torch.from_numpy(frames)[None], torch.from_numpy(actions[:3])[None],
                       steps=3, generator=torch.Generator().manual_seed(0))
    browser = OnnxStream(out / "model.onnx", out / "roll.onnx", meta, frames, actions[:3], steps=3)
    noise = torch.Generator().manual_seed(0)  # what Stream draws, once per tubelet-frame
    for b in range(7):  # well past the window: the roll has to slide it correctly
        keys = [Action.JUMP] * 2 if b == 1 else [Action.NOOP] * 2
        want = reference.step(torch.tensor([keys])).numpy()[0]
        got = browser.step(keys, noise=torch.randn(1, 96, 128, generator=noise).numpy())
        assert np.array_equal(got, want), f"tubelet-frame {b} differs"


def test_the_export_ships_what_the_page_needs(exported):
    _, out, meta = exported
    assert {f.name for f in out.iterdir()} == {
        "model.onnx", "roll.onnx", "meta.json", "prompts.json", "prompts.bin"}
    assert meta["cache_tokens"] == (CONFIG.grid[0] - 1) * meta["tokens"]
    frames, actions = prompt(out, 5)
    assert frames.shape == (8, 48, 128) and actions.shape == (7,)
    assert (altitude_trace(frames) == 0).all()  # every prompt starts on the ground
    over = np.zeros(48 * 128, bool)
    over[meta["game_over_pixels"]] = True
    assert shows_game_over(over.reshape(48, 128)) and not shows_game_over(frames[-1])


EXPLORE_CONFIG = DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=2, heads=2,
                           causal=True, actions=5, predict="data")


@pytest.fixture(scope="module")
def exported_explorer(tmp_path_factory):
    torch.manual_seed(1)
    model = DiT(EXPLORE_CONFIG)
    torch.nn.init.normal_(model.out.weight, std=0.1)
    for block in model.blocks:
        torch.nn.init.normal_(block.modulation[-1].weight, std=0.1)
    model.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
    out = export(model.eval(), tmp_path_factory.mktemp("web_explore"))
    return model, out, json.loads((out / "meta.json").read_text())


def test_the_explorer_export_ships_colour_prompts_palette_and_keys(exported_explorer):
    from games.palette import PALETTE
    from tiny_world_model.web import load_prompts

    _, out, meta = exported_explorer
    assert meta["game"] == "explore" and meta["channels"] == 4 and meta["patch_dim"] == 512
    assert meta["keys"] == ["NOOP", "UP", "DOWN", "LEFT", "RIGHT"]
    assert meta["palette"] == PALETTE.tolist()
    frames, actions = load_prompts(out)
    assert frames.shape == (48, 8, 64, 96) and frames.dtype == np.uint8 and frames.max() < 16
    assert actions.shape == (48, 7)


def test_the_browser_loop_matches_stream_on_a_colour_model(exported_explorer):
    from tiny_world_model.web import load_prompts

    model, out, meta = exported_explorer
    frames, actions = load_prompts(out)
    frames, actions = frames[0, :4], actions[0, :3]
    reference = Stream(model, torch.from_numpy(frames)[None], torch.from_numpy(actions)[None],
                       steps=3, generator=torch.Generator().manual_seed(0))
    browser = OnnxStream(out / "model.onnx", out / "roll.onnx", meta, frames, actions, steps=3)
    noise = torch.Generator().manual_seed(0)
    for b in range(6):
        keys = [4, 4] if b < 3 else [2, 2]
        want = reference.step(torch.tensor([keys])).numpy()[0]
        got = browser.step(keys, noise=torch.randn(1, 96, 512, generator=noise).numpy())
        assert got.dtype == np.uint8 and np.array_equal(got, want), f"tubelet-frame {b} differs"


GUNNER_CONFIG = DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=2, heads=2,
                          causal=True, actions=12, buttons="gunner", predict="data")


@pytest.fixture(scope="module")
def exported_gunner(tmp_path_factory, monkeypatch_module):
    """A tiny run-and-gun model, exported with a small file limit so its weights are
    split into external-data files the way the 116 MB jungle model's are."""
    import tiny_world_model.web as web

    torch.manual_seed(2)
    model = DiT(GUNNER_CONFIG)
    torch.nn.init.normal_(model.out.weight, std=0.1)
    for block in model.blocks:
        torch.nn.init.normal_(block.modulation[-1].weight, std=0.1)
    model.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
    model.trained_look = "jungle"
    monkeypatch_module.setattr(web, "MAX_FILE", 40_000)
    out = export(model.eval(), tmp_path_factory.mktemp("web_gunner"))
    return model, out, json.loads((out / "meta.json").read_text())


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_the_gunner_export_splits_weights_and_ships_jungle_prompts(exported_gunner):
    from games.gunner.game import ACTION_NAMES
    from tiny_world_model.web import load_prompts

    _, out, meta = exported_gunner
    assert meta["game"] == "gunner" and meta["look"] == "jungle"
    assert meta["keys"] == list(ACTION_NAMES) and meta["null_action"] == 12
    assert len(meta["weights"]) >= 2
    for name in meta["weights"]:
        assert 0 < (out / name).stat().st_size <= 40_000
    frames, actions = load_prompts(out)
    assert frames.shape == (48, 8, 64, 96) and actions.shape == (48, 7) and actions.max() < 12
    # keys change once per tubelet, as in the training clips: (a[2k-1], a[2k]) equal
    assert (actions[:, 1::2] == actions[:, 2::2]).all()


def test_the_browser_loop_matches_stream_with_split_weights(exported_gunner):
    from tiny_world_model.web import load_prompts

    model, out, meta = exported_gunner
    frames, actions = load_prompts(out)
    frames, actions = frames[3, :4], actions[3, :3]
    reference = Stream(model, torch.from_numpy(frames)[None], torch.from_numpy(actions)[None],
                       steps=3, generator=torch.Generator().manual_seed(0))
    browser = OnnxStream(out / "model.onnx", out / "roll.onnx", meta, frames, actions, steps=3)
    noise = torch.Generator().manual_seed(0)
    for b in range(6):
        keys = [10, 10] if b == 1 else [9, 9] if b == 3 else [8, 8]  # RJ, RS, R
        want = reference.step(torch.tensor([keys])).numpy()[0]
        got = browser.step(keys, noise=torch.randn(1, 96, 512, generator=noise).numpy())
        assert np.array_equal(got, want), f"tubelet-frame {b} differs"


def test_a_qk_norm_model_exports_and_plays_like_stream(tmp_path):
    """QK-norm adds two RMSNorms per block; the ONNX graph must carry them exactly."""
    from dataclasses import replace

    torch.manual_seed(0)
    model = DiT(replace(CONFIG, qk_norm=True))
    torch.nn.init.normal_(model.out.weight, std=0.1)
    for block in model.blocks:
        torch.nn.init.normal_(block.modulation[-1].weight, std=0.1)
        torch.nn.init.uniform_(block.q_norm.weight, 0.5, 2.0)
        torch.nn.init.uniform_(block.k_norm.weight, 0.5, 2.0)
    model.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
    model = model.eval()
    out = export(model, tmp_path)
    meta = json.loads((out / "meta.json").read_text())
    frames, actions = prompt(out, 0)
    frames = frames[:4]
    reference = Stream(model, torch.from_numpy(frames)[None], torch.from_numpy(actions[:3])[None],
                       steps=3, generator=torch.Generator().manual_seed(0))
    browser = OnnxStream(out / "model.onnx", out / "roll.onnx", meta, frames, actions[:3], steps=3)
    noise = torch.Generator().manual_seed(0)
    for b in range(5):
        want = reference.step(torch.tensor([[Action.NOOP] * 2])).numpy()[0]
        drawn = torch.randn(1, 96, 128, generator=noise).numpy()
        got = browser.step([Action.NOOP] * 2, noise=drawn)
        assert np.array_equal(got, want), f"tubelet-frame {b} differs"
