"""The Modal submission script: that its flags still match TrainConfig.

modal_app.py turns command-line flags into TrainConfig keyword arguments, so a
renamed or removed field there would only show up when a job started on a GPU.
"""

from __future__ import annotations

import pytest

modal_app = pytest.importorskip("modal_app", reason="needs the modal extra")


def test_default_flags_build_the_default_training_config():
    cfg = modal_app.build_config("run1", modal_app.build_overrides())

    assert cfg.steps == 20_000
    assert cfg.batch_size == 64
    assert cfg.optim.lr_decay == "wsd"
    assert cfg.model.dim == 128
    assert cfg.model.depth == 8
    assert cfg.model.positions == "rope"
    # Checkpoints must land on the mounted volume, or a killed run can't be resumed.
    assert cfg.checkpoint.dir == f"{modal_app.VOL}/runs/run1"


def test_config_json_overrides_flags_and_keeps_its_siblings():
    overrides = modal_app.build_overrides(
        steps=100, config='{"model": {"depth": 2}, "val_every": 0, "schedule": {"shift": 1.0}}'
    )
    cfg = modal_app.build_config("run2", overrides)

    assert cfg.steps == 100
    assert cfg.eval.val_every == 0
    assert cfg.model.depth == 2
    assert cfg.model.dim == 128  # a partial "model" dict keeps the other flags
    assert cfg.loss.schedule.shift == 1.0
    assert cfg.loss.schedule.dist == "logit_normal"  # Schedule's own default


def test_an_unknown_setting_fails_here_and_not_on_a_gpu():
    with pytest.raises(TypeError):
        modal_app.build_config("run3", modal_app.build_overrides(config='{"stepz": 10}'))


def test_every_benchmark_variant_is_a_valid_training_config():
    """The sweep's variants must survive build_config, or a GPU discovers it.

    A model field at the top level instead of under "model" is accepted by the
    local entrypoint and only fails inside the container, after the card is rented.
    """
    bench = pytest.importorskip("modal_bench", reason="needs the modal extra")

    variants = bench.build_variants(
        models="128x8,512x12", attention="factorized",
        batch_sizes="16,32", compile=True, num_workers=2,
        lrs="3e-4,1e-3", compare_compile=True,
    )

    assert len(variants) == 2 * 2 * 2 * 2  # models x batches x lrs x compile on/off
    assert {v["optim"]["lr"] for v in variants} == {3e-4, 1e-3}
    for variant in variants:
        settings = {k: v for k, v in variant.items() if k != "label"}
        cfg = modal_app.build_config("bench", settings)
        assert cfg.model.dim in (128, 512)
        assert cfg.model.heads == cfg.model.dim // 64
        assert cfg.model.attention == "factorized"


def test_action_flags_land_at_the_right_nesting_level():
    """`actions` is a model setting and the other two are training settings; getting
    that wrong is exactly the mistake build_config exists to catch early."""
    cfg = modal_app.build_config(
        "run4",
        modal_app.build_overrides(actions=3, action_dropout=0.2, guidance=2.5),
    )

    assert cfg.model.actions == 3
    assert cfg.loss.action_dropout == 0.2
    assert cfg.eval.guidance == 2.5


def test_training_is_unconditional_unless_actions_are_asked_for():
    """So an existing run resumed without the flag keeps the model it had."""
    assert modal_app.build_config("run5", modal_app.build_overrides()).model.actions == 0


def test_causal_is_a_model_setting_and_defaults_to_off():
    """Nesting it wrong would be silently accepted locally and only fail in the
    container; defaulting it on would change every run that doesn't mention it."""
    assert modal_app.build_config("run6", modal_app.build_overrides()).model.causal is False
    assert modal_app.build_config("run7", modal_app.build_overrides(causal=True)).model.causal


def test_context_prob_is_a_training_setting():
    cfg = modal_app.build_config("run8", modal_app.build_overrides(context_prob=0.5))
    assert cfg.loss.context_prob == 0.5


def test_random_keys_is_a_training_setting():
    cfg = modal_app.build_config("run9", modal_app.build_overrides(random_keys=0.5))
    assert cfg.data.random_keys == 0.5


def test_game_explore_sets_the_colour_frame_shape():
    cfg = modal_app.build_config("run10", modal_app.build_overrides(game="explore", actions=5))
    assert cfg.data.game == "explore"
    assert (cfg.model.height, cfg.model.width, cfg.model.channels) == (64, 96, 4)
    assert cfg.model.predict == "data"  # its tokens are wider than the model


def test_game_explore_plus_gunner_is_one_colour_model_with_controller_keys():
    cfg = modal_app.build_config("run11", modal_app.build_overrides(game="explore+gunner",
                                                                    actions=20))
    assert cfg.data.game == "explore+gunner"
    assert (cfg.model.height, cfg.model.width, cfg.model.channels) == (64, 96, 4)
    assert cfg.model.predict == "data" and cfg.model.actions == 20


def test_config_json_may_be_nested_by_section():
    overrides = modal_app.build_overrides(
        config='{"data": {"look": "jungle"}, "eval": {"val_every": 1000}, '
               '"checkpoint": {"keep": 30}}',
        game="gunner", actions=12)
    cfg = modal_app.build_config("run5", overrides)
    assert (cfg.data.look, cfg.eval.val_every, cfg.checkpoint.keep) == ("jungle", 1000, 30)
    assert cfg.checkpoint.dir.endswith("runs/run5") and cfg.model.predict == "data"
