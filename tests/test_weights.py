"""Exporting playable weights, and fetching them safely."""

from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")

from games.dino import Action  # noqa: E402
from tiny_world_model import weights  # noqa: E402
from tiny_world_model.dit import DiT, DiTConfig  # noqa: E402
from tiny_world_model.play import load  # noqa: E402

PLAYABLE = DiTConfig(frames=8, dim=32, depth=1, heads=2, causal=True, actions=len(Action))


def training_checkpoint(tmp_path, config=PLAYABLE):
    torch.manual_seed(0)
    model = DiT(config)
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {"config": {"model": asdict(config), "lr": 1e-3}, "model": model.state_dict(),
         "ema": model.state_dict(), "opt": {"big": torch.zeros(1000)}, "step": 7},
        path,
    )
    return path, model


def test_export_keeps_only_the_ema_weights_and_settings_in_half_precision(tmp_path):
    source, model = training_checkpoint(tmp_path)
    out = weights.export(source, tmp_path / "play.pt")
    state = torch.load(out, weights_only=True)

    assert set(state) == {"config", "ema", "step", "source"}
    assert state["config"] == {"model": asdict(PLAYABLE)}
    assert all(v.dtype == torch.float16 for v in state["ema"].values() if v.is_floating_point())
    loaded = load(out, "cpu")  # what play does with it
    for name, p in loaded.state_dict().items():
        assert p.dtype == model.state_dict()[name].dtype  # back to float32 for playing
        assert torch.equal(p, model.state_dict()[name].half().to(p.dtype))


def test_fetch_downloads_once_and_checks_the_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("TINY_WORLD_MODEL_CACHE", str(tmp_path / "cache"))
    source, _ = training_checkpoint(tmp_path)
    url = source.as_uri()  # urllib reads file:// like a download, without a network

    got = weights.fetch(url, sha256=weights.sha256_of(source))
    assert got.parent == tmp_path / "cache" and got.read_bytes() == source.read_bytes()

    source.write_bytes(b"changed upstream")  # a second fetch uses the verified copy
    assert weights.fetch(url, sha256=weights.sha256_of(got)) == got


def test_fetch_refuses_a_file_whose_hash_does_not_match(tmp_path, monkeypatch):
    monkeypatch.setenv("TINY_WORLD_MODEL_CACHE", str(tmp_path / "cache"))
    source, _ = training_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        weights.fetch(source.as_uri(), sha256="0" * 64)
    assert not any((tmp_path / "cache").iterdir()), "nothing half-checked is left in the cache"


def test_play_refuses_a_model_it_cannot_drive(tmp_path):
    """An unconditioned or bidirectional model would load fine and then ignore the keys."""
    source, _ = training_checkpoint(tmp_path, DiTConfig(frames=8, dim=32, depth=1, heads=2))
    with pytest.raises(SystemExit, match="block-causal"):
        load(weights.export(source, tmp_path / "play.pt"), "cpu")


def test_the_released_weights_are_pinned():
    assert weights.RELEASED.url.startswith("https://github.com/ayush29feb/tiny-world-model/")
    assert len(weights.RELEASED.sha256) == 64 and int(weights.RELEASED.sha256, 16) >= 0
