"""TrainConfig in sections: round trips, the flat configs of older checkpoints, and
the per-game data table."""

from dataclasses import asdict

import pytest

torch = pytest.importorskip("torch")

from tiny_world_model.config import (  # noqa: E402
    FLAT,
    DataConfig,
    LossConfig,
    OptimConfig,
    TrainConfig,
    merge,
)
from tiny_world_model.dit import DiTConfig  # noqa: E402
from tiny_world_model.flow import Schedule  # noqa: E402


def flatten(cfg: TrainConfig) -> dict:
    """The layout checkpoints had before the sections: every setting at the top."""
    nested, flat = asdict(cfg), {}
    for old, (section, name) in FLAT.items():
        flat[old] = nested[section][name]
    flat["schedule"] = nested["loss"]["schedule"]
    return flat | {k: v for k, v in nested.items()
                   if k not in ("data", "loss", "optim", "eval", "checkpoint")}


def test_a_config_round_trips_through_its_saved_dict():
    cfg = TrainConfig(model=DiTConfig(dim=64, causal=True, actions=12),
                      data=DataConfig(game="gunner", look="jungle", random_keys=0.5),
                      loss=LossConfig(schedule=Schedule(shift=1.0), context_prob=0.5),
                      optim=OptimConfig(lr=3e-4), steps=60_000, stop_at=4_000)
    assert TrainConfig.from_dict(asdict(cfg)) == cfg
    assert TrainConfig.from_dict(flatten(cfg)) == cfg  # a checkpoint from before sections
    assert cfg.end == 4_000


def test_unknown_settings_fail():
    with pytest.raises(TypeError):
        TrainConfig.from_dict({"stepz": 10})
    with pytest.raises(TypeError):
        TrainConfig.from_dict({"optim": {"lr": 1e-3, "learning_rate": 1e-3}})


def test_merge_keeps_a_sections_other_settings():
    base = asdict(TrainConfig(optim=OptimConfig(lr=3e-4, warmup_steps=7)))
    cfg = TrainConfig.from_dict(merge(base, {"optim": {"lr": 1e-3}}))
    assert (cfg.optim.lr, cfg.optim.warmup_steps) == (1e-3, 7)


def test_a_checkpoint_saved_with_a_flat_config_still_resumes(tmp_path):
    from tiny_world_model.train import train

    cfg = TrainConfig.from_dict({
        "model": DiTConfig(frames=4, dim=32, depth=1, heads=2), "steps": 2, "batch_size": 2,
        "device": "cpu", "num_workers": 0, "val_every": 0, "sample_every": 100,
        "log_every": 100, "checkpoint_dir": str(tmp_path), "lr_decay": "constant"})
    train(cfg)
    state = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    state["config"] = flatten(cfg)
    torch.save(state, tmp_path / "checkpoint.pt")
    from dataclasses import replace

    train(replace(cfg, steps=3))
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=False)["step"] == 3


def test_the_data_table_knows_each_games_looks_and_shape():
    from games.gunner.game import THEMES
    from tiny_world_model.data import GAMES, game_data

    assert set(GAMES["gunner"].looks) == set(THEMES)
    with pytest.raises(ValueError, match="look"):
        game_data("dino").check(DataConfig(game="dino", look="jungle"), DiTConfig())
    with pytest.raises(ValueError, match="doesn't fit"):
        game_data("explore").check(DataConfig(game="explore"), DiTConfig())
    with pytest.raises(ValueError, match="game must be"):
        game_data("chess")
