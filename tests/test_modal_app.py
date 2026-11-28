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
    assert cfg.lr_decay == "wsd"
    assert cfg.model.dim == 128
    assert cfg.model.depth == 8
    assert cfg.model.positions == "rope"
    # Checkpoints must land on the mounted volume, or a killed run can't be resumed.
    assert cfg.checkpoint_dir == f"{modal_app.VOL}/runs/run1"


def test_config_json_overrides_flags_and_keeps_its_siblings():
    overrides = modal_app.build_overrides(
        steps=100, config='{"model": {"depth": 2}, "val_every": 0, "schedule": {"shift": 1.0}}'
    )
    cfg = modal_app.build_config("run2", overrides)

    assert cfg.steps == 100
    assert cfg.val_every == 0
    assert cfg.model.depth == 2
    assert cfg.model.dim == 128  # a partial "model" dict keeps the other flags
    assert cfg.schedule.shift == 1.0
    assert cfg.schedule.dist == "logit_normal"  # Schedule's own default


def test_an_unknown_setting_fails_here_and_not_on_a_gpu():
    with pytest.raises(TypeError):
        modal_app.build_config("run3", modal_app.build_overrides(config='{"stepz": 10}'))
