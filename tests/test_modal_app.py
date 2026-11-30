"""The Modal submission scripts: that the settings they send compose locally.

modal_app composes configs/train.yaml with the run's Hydra overrides on your machine
and sends the result to the container, so a typo or a wrong nesting fails here, before
a GPU is rented.
"""

from __future__ import annotations

import pytest

modal_app = pytest.importorskip("modal_app", reason="needs the modal extra")

from tiny_world_model.config import TrainConfig  # noqa: E402


def test_no_overrides_is_the_default_run_on_the_volume():
    cfg = TrainConfig.from_dict(modal_app.compose("run1", ""))
    assert (cfg.steps, cfg.batch_size, cfg.optim.lr_decay) == (20_000, 64, "wsd")
    assert (cfg.data.game, cfg.model.dim, cfg.model.depth) == ("dino", 128, 8)
    # Checkpoints must land on the mounted volume, or a killed run can't be resumed.
    assert cfg.checkpoint.dir == f"{modal_app.VOL}/runs/run1"


def test_overrides_set_groups_and_single_settings():
    settings = modal_app.compose(
        "run2", "game=gunner task=world model=dit512x12 optim.lr=3e-4 "
                "loss.schedule.shift=1.0 data.look=classic steps=100")
    cfg = TrainConfig.from_dict(settings)
    assert (cfg.model.dim, cfg.model.causal, cfg.model.actions) == (512, True, 12)
    assert (cfg.optim.lr, cfg.steps, cfg.data.look) == (3e-4, 100, "classic")
    assert cfg.loss.schedule.shift == 1.0
    assert cfg.loss.schedule.dist == "logit_normal"  # Schedule's own default kept


def test_an_unknown_setting_fails_here_and_not_on_a_gpu():
    with pytest.raises(Exception, match="stepz"):
        modal_app.compose("run3", "stepz=10")


def test_every_benchmark_variant_is_a_valid_training_config():
    """The sweep's variants are merged over a composed config; each must still be a
    TrainConfig, or a GPU discovers it."""
    bench = pytest.importorskip("modal_bench", reason="needs the modal extra")
    from tiny_world_model.config import merge

    base = modal_app.compose("bench", "")
    variants = bench.build_variants(
        models="128x8,512x12", attention="factorized",
        batch_sizes="16,32", compile=True, num_workers=2,
        lrs="3e-4,1e-3", compare_compile=True,
    )
    assert len(variants) == 2 * 2 * 2 * 2  # models x batches x lrs x compile on/off
    assert {v["optim"]["lr"] for v in variants} == {3e-4, 1e-3}
    for variant in variants:
        cfg = TrainConfig.from_dict(
            {k: v for k, v in merge(base, variant).items() if k != "label"})
        assert cfg.model.dim in (128, 512)
        assert cfg.model.heads == cfg.model.dim // 64
        assert cfg.model.attention == "factorized"
