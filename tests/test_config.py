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


@pytest.mark.parametrize("game", ["dino", "explore", "gunner", "mix"])
def test_every_game_config_makes_clips_its_model_fits(game):
    """A game's YAML names its dataset and clip stream; instantiated, they give clips of
    the shape and keys the model it sets up expects."""
    import itertools

    from hydra.utils import instantiate

    from tiny_world_model.config import compose

    cfg = compose([f"game={game}", "task=world"])
    m, n = cfg.model, cfg.model.frames - 1
    clip = next(iter(instantiate(cfg.data.stream)(seed=0, clip_len=n)))
    assert clip.frames.shape == (m.frames, m.height, m.width) and clip.actions.max() < m.actions
    batch = next(itertools.islice(iter(instantiate(cfg.data.dataset)(
        seed=0, clip_len=n, random_keys=cfg.data.random_keys)), 1))
    assert tuple(batch["frames"].shape) == (m.frames, m.height, m.width)


def test_groups_set_what_they_are_for():
    from tiny_world_model.config import compose

    world = compose(["game=gunner", "task=world", "model=dit512x12", "data.look=classic"])
    assert (world.model.dim, world.model.heads, world.model.causal) == (512, 8, True)
    assert (world.loss.context_prob, world.data.random_keys) == (0.5, 0.5)
    assert world.data.dataset["look"] == world.data.stream["look"] == "classic"
    assert world.eval.task["_target_"].endswith("WorldTask")
    assert compose([]) .data.game == "dino" and not compose([]).model.causal
    with pytest.raises(Exception, match="stepz"):
        compose(["stepz=10"])


def test_an_experiment_is_the_overrides_it_was_launched_with():
    """configs/experiment/dungeon_classic.yaml names a whole run: game, task, model and
    settings, the same TrainConfig its command-line overrides gave."""
    from dataclasses import asdict

    from tiny_world_model.config import compose

    launched = ["game=mix", "task=world", "model=dit512x12", "data.dataset.games=[dungeon]",
                "data.look=classic", "model.attention_kernel=flex", "model.qk_norm=true",
                "compile=true", "data.workers=38", "eval.val_every=500",
                "eval.sample_every=2000", "checkpoint.every=2000", "steps=17000",
                "optim.lr=5e-4"]
    assert asdict(compose(["experiment=dungeon_classic"])) == asdict(compose(launched))
    # Command-line overrides still win over the experiment.
    assert compose(["experiment=dungeon_classic", "optim.lr=1e-4"]).optim.lr == 1e-4
