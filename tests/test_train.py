"""Tests for the training loop, GIF rendering and the live notebook monitor."""

import io
import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from games.dino.game import Action  # noqa: E402
from tiny_world_model.config import (  # noqa: E402
    CheckpointConfig,
    DataConfig,
    EvalConfig,
    OptimConfig,
    TrainConfig,
)
from tiny_world_model.dit import DiT, DiTConfig  # noqa: E402
from tiny_world_model.render import clips_to_gif  # noqa: E402
from tiny_world_model.train import Trainer, lr_at, param_groups, train  # noqa: E402

TINY = DiTConfig(frames=4, dim=32, depth=2, heads=2)


class Recorder:
    def __init__(self):
        self.logs, self.samples = [], []

    def on_log(self, step, metrics):
        self.logs.append((step, metrics))

    def on_samples(self, step, clips):
        self.samples.append((step, clips))


def tiny_config(**overrides):
    base = dict(
        model=TINY,
        steps=6,
        batch_size=2,
        num_workers=0,
        device="cpu",
        warmup_steps=2,
        log_every=2,
        sample_every=3,
        sample_clips=2,
        sample_steps=2,
        val_every=0,  # building a validation set takes ~2s; only the val tests turn it on
    )
    base.update(overrides)
    # Flat names (lr=, checkpoint_dir=, ...) land in their sections: config.FLAT.
    return TrainConfig.from_dict(base)


def test_logs_and_samples_arrive_on_schedule():
    rec = Recorder()
    train(tiny_config(), monitor=rec)
    assert [s for s, _ in rec.logs] == [2, 4, 6]
    assert [s for s, _ in rec.samples] == [3, 6]
    for _, m in rec.logs:
        assert m["loss"] > 0 and m["clips_per_sec"] > 0 and m["lr"] > 0
    clips = rec.samples[-1][1]
    assert clips.shape == (2, 4, 48, 128) and clips.dtype == torch.bool


def test_warmup_ramps_the_learning_rate():
    rec = Recorder()
    train(tiny_config(steps=4, log_every=1, warmup_steps=4, lr=1e-3), monitor=rec)
    lrs = [m["lr"] for _, m in rec.logs]
    assert lrs == pytest.approx([2.5e-4, 5e-4, 7.5e-4, 1e-3])


def test_ema_weights_trail_the_trained_weights():
    ema = train(tiny_config(ema_decay=0.5), monitor=Recorder())
    assert any(p.abs().sum() > 0 for p in ema.out.parameters()), "EMA never moved"


def test_checkpoint_resume(tmp_path):
    # Constant lr, so resuming is plain; the "wsd" rewind has its own tests below.
    first = Recorder()
    train(
        tiny_config(steps=4, lr_decay="constant", checkpoint_dir=str(tmp_path), checkpoint_every=2),
        monitor=first,
    )
    assert (tmp_path / "checkpoint.pt").exists()
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=False)["step"] == 4

    second = Recorder()
    train(
        tiny_config(steps=6, lr_decay="constant", checkpoint_dir=str(tmp_path), checkpoint_every=2),
        monitor=second,
    )
    assert [s for s, _ in second.logs] == [6], "should resume at step 4, not start over"
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=False)["step"] == 6


def test_stop_at_pauses_a_run_without_changing_its_schedule(tmp_path):
    """Stopped at step 4 of 8 and resumed, a run logs, saves and sets the lr exactly as
    one that ran straight through: `stop_at` ends the call, not the schedule."""
    straight = Recorder()
    train(tiny_config(steps=8, log_every=1, lr_decay="wsd"), monitor=straight)
    first, second = Recorder(), Recorder()
    cfg = dict(steps=8, log_every=1, lr_decay="wsd", checkpoint_dir=str(tmp_path),
               checkpoint_every=100)
    train(tiny_config(stop_at=4, **cfg), monitor=first)
    assert [s for s, _ in first.logs] == [1, 2, 3, 4]
    assert [s for s, _ in first.samples] == [3, 4]  # the stop gets a sample too
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=False)["step"] == 4
    train(tiny_config(**cfg), monitor=second)
    assert [s for s, _ in second.logs] == [5, 6, 7, 8]
    lrs = [m["lr"] for _, m in first.logs + second.logs]
    assert lrs == pytest.approx([m["lr"] for _, m in straight.logs])


def test_gif_has_one_frame_per_clip_frame():
    from PIL import Image

    clips = torch.rand(5, 4, 48, 128) < 0.1
    img = Image.open(io.BytesIO(clips_to_gif(clips, cols=4, scale=2)))
    assert img.format == "GIF"
    assert img.n_frames == 4
    assert img.size == (4 * 256 + 5 * 4, 2 * 96 + 3 * 4)  # 4 columns, 2 rows


def test_live_monitor_runs_outside_a_notebook(tmp_path, capsys):
    pytest.importorskip("IPython")
    pytest.importorskip("matplotlib")
    from tiny_world_model.notebook import LiveMonitor

    monitor = LiveMonitor(save_dir=str(tmp_path))
    for step in (25, 50, 75):
        monitor.on_log(step, {"loss": 1.0 / step, "clips_per_sec": 300.0, "lr": 3e-4})
    monitor.on_samples(75, torch.rand(2, 4, 48, 128) < 0.1)
    assert (tmp_path / "samples_0000075.gif").exists()
    assert monitor._plot_png().startswith(b"\x89PNG")


# --- EMA warmup ------------------------------------------------------------------


def test_ema_decay_warms_up_to_its_maximum():
    from tiny_world_model.train import ema_decay_at

    decays = [ema_decay_at(n, 0.999) for n in (0, 10, 100, 1000, 100_000)]
    assert decays == sorted(decays), "decay should only rise"
    assert decays[0] < 0.2
    assert decays[-1] == 0.999
    # The share of the untrained model left in the EMA after 1,000 updates.
    leftover = 1.0
    for n in range(1000):
        leftover *= ema_decay_at(n, 0.999)
    assert leftover < 1e-3  # with a fixed 0.999 it would be 0.999**1000, about 37%


def _same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.values(), b.values(), strict=True))


def test_checkpoint_records_ema_updates(tmp_path):
    cfg = tiny_config(steps=4, checkpoint_dir=str(tmp_path), checkpoint_every=2)
    train(cfg, monitor=Recorder())
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=False)["ema_updates"] == 4


def test_resuming_a_pre_warmup_checkpoint_restarts_the_ema(tmp_path):
    cfg = tiny_config(steps=4, checkpoint_dir=str(tmp_path), checkpoint_every=2)
    train(cfg, monitor=Recorder())
    path = tmp_path / "checkpoint.pt"
    state = torch.load(path, weights_only=False)
    # Make it look like a checkpoint saved before the fix: no update count, and an
    # EMA that is nothing like the trained weights.
    del state["ema_updates"]
    state["ema"] = {k: torch.zeros_like(v) for k, v in state["ema"].items()}
    torch.save(state, path)

    ema = train(cfg, monitor=Recorder())  # already at step 4: resumes and trains 0 steps
    assert _same_weights(ema.state_dict(), state["model"])


def test_resuming_a_new_checkpoint_keeps_its_ema(tmp_path):
    cfg = tiny_config(steps=4, checkpoint_dir=str(tmp_path), checkpoint_every=2)
    train(cfg, monitor=Recorder())
    state = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    ema = train(cfg, monitor=Recorder())
    assert _same_weights(ema.state_dict(), state["ema"])
    assert not _same_weights(ema.state_dict(), state["model"])


def test_reset_ema_option_restarts_it(tmp_path):
    cfg = tiny_config(steps=4, checkpoint_dir=str(tmp_path), checkpoint_every=2)
    train(cfg, monitor=Recorder())
    state = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    reset = tiny_config(steps=4, checkpoint_dir=str(tmp_path), reset_ema=True)
    ema = train(reset, monitor=Recorder())
    assert _same_weights(ema.state_dict(), state["model"])


# --- speed changes -----------------------------------------------------------------


def test_batched_ema_update_matches_the_formula():
    import copy

    from tiny_world_model.dit import DiT
    from tiny_world_model.train import _update_ema

    torch.manual_seed(0)
    model = DiT(TINY)
    for p in model.parameters():
        p.data.normal_()
    ema = copy.deepcopy(model)
    for p in ema.parameters():
        p.data.normal_()
    expected = [
        e.detach() * 0.9 + m.detach() * 0.1
        for e, m in zip(ema.parameters(), model.parameters(), strict=True)
    ]
    _update_ema(ema, model, 0.9)
    for got, want in zip(ema.parameters(), expected, strict=True):
        assert torch.allclose(got, want, atol=1e-6)


def test_gpu_stats_are_empty_off_the_gpu():
    from tiny_world_model.train import gpu_stats

    assert gpu_stats("cpu") == {}
    assert gpu_stats("mps") == {}


def test_compiled_training_saves_plain_weight_names(tmp_path):
    from tiny_world_model.dit import DiT

    cfg = tiny_config(
        steps=2,
        log_every=1,
        sample_every=2,
        compile=True,
        checkpoint_dir=str(tmp_path),
        checkpoint_every=2,
    )
    rec = Recorder()
    train(cfg, monitor=rec)
    assert [s for s, _ in rec.logs] == [1, 2]
    state = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert not any(k.startswith("_orig_mod.") for k in state["model"])
    DiT(TINY).load_state_dict(state["model"])  # loads into an uncompiled model


def test_live_monitor_plots_gpu_stats(tmp_path):
    pytest.importorskip("IPython")
    pytest.importorskip("matplotlib")
    from tiny_world_model.notebook import LiveMonitor

    monitor = LiveMonitor()
    for step, util in ((25, 60.0), (50, 85.0)):
        monitor.on_log(
            step,
            {"loss": 0.5, "clips_per_sec": 200.0, "lr": 3e-4, "gpu_util": util, "gpu_mem_gb": 5.4},
        )
    (tmp_path / "plot.png").write_bytes(monitor._plot_png())
    assert monitor.gpu_utils == [60.0, 85.0] and monitor.gpu_mem == 5.4


# --- validation loss ----------------------------------------------------------------


def test_validation_loss_is_logged_on_schedule():
    rec = Recorder()
    train(tiny_config(steps=4, log_every=4, val_every=2, val_clips=2), monitor=rec)
    with_val = [(s, m) for s, m in rec.logs if "val_loss" in m]
    assert [s for s, _ in with_val] == [2, 4]  # step 2 is logged because of validation
    for _, m in with_val:
        assert m["val_loss"] > 0 and m["val_loss_ema"] > 0


def test_live_monitor_plots_validation_loss(tmp_path):
    pytest.importorskip("IPython")
    pytest.importorskip("matplotlib")
    from tiny_world_model.notebook import LiveMonitor

    monitor = LiveMonitor()
    monitor.on_log(25, {"loss": 0.5, "clips_per_sec": 200.0, "lr": 6e-4})
    monitor.on_log(
        50,
        {"loss": 0.4, "clips_per_sec": 200.0, "lr": 6e-4, "val_loss": 0.45, "val_loss_ema": 0.5},
    )
    assert monitor.val_steps == [50]
    (tmp_path / "plot.png").write_bytes(monitor._plot_png())


# --- resuming with a different model ---------------------------------------------------


def test_resuming_with_a_different_model_is_refused(tmp_path):
    learned = tiny_config(
        steps=2,
        model=DiTConfig(frames=4, dim=32, depth=2, heads=2, positions="learned"),
        checkpoint_dir=str(tmp_path),
        checkpoint_every=2,
    )
    train(learned, monitor=Recorder())
    rope = tiny_config(steps=4, checkpoint_dir=str(tmp_path))  # TINY now uses RoPE
    with pytest.raises(ValueError, match="positions: checkpoint has 'learned', config has 'rope'"):
        train(rope, monitor=Recorder())


def test_checkpoints_from_before_rope_resume_as_learned(tmp_path):
    learned_model = DiTConfig(frames=4, dim=32, depth=2, heads=2, positions="learned")
    cfg = tiny_config(
        steps=2, model=learned_model, checkpoint_dir=str(tmp_path), checkpoint_every=2
    )
    train(cfg, monitor=Recorder())
    path = tmp_path / "checkpoint.pt"
    state = torch.load(path, weights_only=False)
    for key in ("positions", "rope_theta"):  # make it look like an older checkpoint
        del state["config"]["model"][key]
    torch.save(state, path)

    rec = Recorder()
    train(tiny_config(steps=4, model=learned_model, checkpoint_dir=str(tmp_path)), monitor=rec)
    assert [s for s, _ in rec.logs] == [4]  # resumed at step 2


# --- learning-rate schedule ------------------------------------------------------------


def test_cosine_decay_runs_from_peak_to_floor():
    from tiny_world_model.train import lr_at

    cfg = TrainConfig(steps=1000, optim=OptimConfig(warmup_steps=100, lr=1e-3, lr_decay="cosine"))
    lrs = [lr_at(s, cfg) for s in range(cfg.steps)]
    assert lrs[99] == pytest.approx(1e-3)  # end of warmup: the peak
    assert max(lrs) == pytest.approx(1e-3)
    assert lrs[549] == pytest.approx(5.5e-4)  # halfway through the decay
    assert lrs[-1] == pytest.approx(1e-4)  # last step: the floor
    decay = lrs[100:]
    assert decay == sorted(decay, reverse=True)


def test_constant_lr_stays_at_peak():
    from tiny_world_model.train import lr_at

    cfg = TrainConfig(steps=1000, optim=OptimConfig(warmup_steps=100, lr=1e-3, lr_decay="constant"))
    assert {lr_at(s, cfg) for s in range(100, 1000)} == {1e-3}


def test_wsd_is_flat_then_cools_down_over_the_last_fifth():
    from tiny_world_model.train import cooldown_start, lr_at

    cfg = TrainConfig(steps=1000, optim=OptimConfig(warmup_steps=100, lr=1e-3, lr_decay="wsd"))
    assert cooldown_start(cfg) == 800
    lrs = [lr_at(s, cfg) for s in range(cfg.steps)]
    assert set(lrs[99:800]) == {1e-3}
    assert lrs[899] == pytest.approx(5.5e-4)  # halfway through the cooldown
    assert lrs[-1] == pytest.approx(1e-4)


def test_unknown_lr_decay_is_refused():
    with pytest.raises(ValueError, match="lr_decay"):
        train(tiny_config(lr_decay="linear"), monitor=Recorder())


def test_extending_a_finished_wsd_run_rewinds_to_before_the_cooldown(tmp_path, capsys):
    # 10 steps with a 20% cooldown: flat to step 8, cooling over steps 9-10.
    first = tiny_config(steps=10, lr_decay="wsd", checkpoint_dir=str(tmp_path), checkpoint_every=5)
    train(first, monitor=Recorder())
    before = torch.load(tmp_path / "checkpoint_before_cooldown.pt", weights_only=False)
    assert before["step"] == 8

    rec = Recorder()
    longer = tiny_config(
        steps=20, lr_decay="wsd", checkpoint_dir=str(tmp_path), log_every=1, checkpoint_every=5
    )
    train(longer, monitor=rec)
    assert "rewinding from step 10" in capsys.readouterr().out
    # Kept under its own name, so keep_checkpoints pruning cannot remove it.
    assert (tmp_path / "checkpoint_cooled_step10.pt").exists()
    steps = [s for s, _ in rec.logs]
    assert steps[0] == 9  # resumed from step 8, not 10
    lrs = dict((s, m["lr"]) for s, m in rec.logs)
    assert lrs[9] == lrs[16] == pytest.approx(longer.optim.lr)  # full rate again until step 16
    assert lrs[20] == pytest.approx(longer.optim.lr * longer.optim.min_lr_ratio)
    assert torch.load(tmp_path / "checkpoint_before_cooldown.pt", weights_only=False)["step"] == 16


def test_extending_a_run_that_has_not_cooled_down_just_continues(tmp_path, capsys):
    train(
        tiny_config(
            steps=4,
            lr_decay="wsd",
            checkpoint_dir=str(tmp_path),
            checkpoint_every=2,
            warmup_steps=1,
        ),
        monitor=Recorder(),
    )
    # Stopped by hand at step 4 of a planned 10 would look like this; here the plan
    # was 4, so step 4 is the end. Make it look unfinished by editing the saved plan.
    path = tmp_path / "checkpoint.pt"
    state = torch.load(path, weights_only=False)
    state["config"]["steps"] = 10
    torch.save(state, path)
    rec = Recorder()
    train(
        tiny_config(
            steps=12, lr_decay="wsd", checkpoint_dir=str(tmp_path), log_every=1, warmup_steps=1
        ),
        monitor=rec,
    )
    assert "rewinding" not in capsys.readouterr().out
    assert rec.logs[0][0] == 5


def test_numbered_checkpoints_are_kept_and_pruned(tmp_path):
    """A spike is only recoverable if a checkpoint from before it still exists.

    checkpoint.pt is overwritten every save, so the run keeps the newest few saves
    under numbered names as well, and prunes the rest.
    """
    from tiny_world_model.train import snapshots

    cfg = TrainConfig(
        model=DiTConfig(frames=4, dim=32, depth=1, heads=2),
        data=DataConfig(workers=0), steps=6, batch_size=2, device="cpu",
        eval=EvalConfig(val_every=0, sample_every=100, log_every=100),
        checkpoint=CheckpointConfig(dir=str(tmp_path), every=1, keep=3),
    )
    train(cfg)

    kept = [p.name for p in snapshots(tmp_path)]
    assert kept == ["checkpoint_step4.pt", "checkpoint_step5.pt", "checkpoint_step6.pt"]
    # The resume pointer is untouched and still holds the final step.
    assert (tmp_path / "checkpoint.pt").exists()
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=False)["step"] == 6
    # Any snapshot can be resumed from by copying it over checkpoint.pt.
    assert torch.load(tmp_path / "checkpoint_step4.pt", weights_only=False)["step"] == 4


def test_keeping_no_checkpoints_leaves_only_the_resume_pointer(tmp_path):
    cfg = TrainConfig(
        model=DiTConfig(frames=4, dim=32, depth=1, heads=2),
        data=DataConfig(workers=0), steps=3, batch_size=2, device="cpu",
        eval=EvalConfig(val_every=0, sample_every=100, log_every=100),
        checkpoint=CheckpointConfig(dir=str(tmp_path), every=1, keep=0),
    )
    train(cfg)

    from tiny_world_model.train import snapshots

    assert snapshots(tmp_path) == []
    assert (tmp_path / "checkpoint.pt").exists()


# --- action conditioning ----------------------------------------------------------

TINY_ACTIONS = replace(TINY, actions=len(Action))


def test_a_conditioned_run_trains_samples_and_checkpoints(tmp_path):
    """The whole loop with actions on: the batch's actions reach the loss, the fixed
    validation set and the sample clips get action sequences of their own, and the
    checkpoint round-trips."""
    recorder = Recorder()
    cfg = tiny_config(
        model=TINY_ACTIONS, val_every=3, val_clips=2, guidance=2.0,
        checkpoint_dir=str(tmp_path),
    )
    train(cfg, monitor=recorder)

    from tiny_world_model.tasks import STRIP

    # Each frame has its keys drawn under it.
    assert recorder.samples and recorder.samples[-1][1].shape == (2, 4, 48 + STRIP, 128)
    assert any("val_loss" in metrics for _, metrics in recorder.logs)
    state = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert state["config"]["model"]["actions"] == len(Action)
    assert "action_embed.weight" in state["model"]


def test_a_conditioned_run_refuses_to_resume_an_unconditional_checkpoint(tmp_path):
    train(tiny_config(checkpoint_dir=str(tmp_path)), monitor=Recorder())
    with pytest.raises(ValueError, match="actions"):
        train(tiny_config(model=TINY_ACTIONS, checkpoint_dir=str(tmp_path)), monitor=Recorder())


def test_checkpoints_from_before_conditioning_count_as_unconditional(tmp_path):
    """Older checkpoints have no "actions" key; they were unconditional models."""
    train(tiny_config(checkpoint_dir=str(tmp_path)), monitor=Recorder())
    path = tmp_path / "checkpoint.pt"
    state = torch.load(path, weights_only=False)
    del state["config"]["model"]["actions"]
    torch.save(state, path)
    train(tiny_config(steps=8, checkpoint_dir=str(tmp_path)), monitor=Recorder())


def test_a_run_can_start_from_another_runs_weights(tmp_path):
    """The point of init_from: a conditioned model inherits an unconditional one, so
    the only thing left to learn is what the actions mean."""
    source = tmp_path / "source"
    train(tiny_config(checkpoint_dir=str(source), lr_decay="constant"), monitor=Recorder())
    parent = torch.load(source / "checkpoint.pt", weights_only=False)

    # steps=0 so nothing is trained and the weights can be compared as they were loaded.
    for carry, want in (("all", parent["ema"]), ("weights", parent["model"])):
        target = tmp_path / carry
        cfg = tiny_config(model=TINY_ACTIONS, steps=0, checkpoint_dir=str(target),
                          init_from=str(source / "checkpoint.pt"), carry=carry)
        ema = train(cfg, monitor=Recorder()).state_dict()  # train() returns the EMA
        assert torch.equal(ema["embed.weight"], want["embed.weight"]), carry
        assert "action_embed.weight" in ema, "the new tensor keeps its fresh init"
        assert not (target / "checkpoint.pt").exists(), "seeding alone is not a resume point"


def test_a_continued_run_carries_the_optimizer_and_the_learning_rate(tmp_path):
    """carry='all': AdamW's moments come with the weights (by name), and the learning
    rate starts at the parent's last rate instead of warming up from 0."""
    import tiny_world_model.train as tr

    source = tmp_path / "source"
    train(tiny_config(checkpoint_dir=str(source), lr_decay="constant", lr=4e-4, steps=4),
          monitor=Recorder())
    parent = torch.load(source / "checkpoint.pt", weights_only=False)
    cfg = tiny_config(steps=4, lr=1e-3, warmup_steps=4, lr_decay="constant", log_every=1,
                      checkpoint_dir=str(tmp_path / "child"),
                      init_from=str(source / "checkpoint.pt"))
    t = tr.Trainer(cfg, monitor=Recorder())
    by_name = tr.optimizer_state_by_name(parent)
    for name, p in t.model.named_parameters():
        torch.testing.assert_close(t.opt.state[p]["exp_avg"], by_name[name]["exp_avg"])
    assert t.ema_updates == parent["ema_updates"]
    assert t.start_lr == pytest.approx(4e-4)
    lrs = [tr.lr_at(s, cfg, t.start_lr) for s in range(4)]
    assert lrs == pytest.approx([5.5e-4, 7e-4, 8.5e-4, 1e-3])  # 4e-4 -> 1e-3, not 0 -> 1e-3


def test_a_cooled_parent_is_continued_from_before_its_cooldown(tmp_path, capsys):
    source = tmp_path / "source"
    train(tiny_config(checkpoint_dir=str(source), steps=10, lr_decay="wsd", warmup_steps=1,
                      checkpoint_every=100), monitor=Recorder())  # cooldown from step 8
    import tiny_world_model.train as tr

    t = tr.Trainer(tiny_config(steps=2, checkpoint_dir=str(tmp_path / "child"),
                               init_from=str(source / "checkpoint.pt")), monitor=Recorder())
    assert "continuing from checkpoint_before_cooldown.pt" in capsys.readouterr().out
    assert t.start_lr == pytest.approx(1e-3)  # the flat rate, not the cooled one
    assert t.lineage[-1]["end"] == 8


def test_seeding_refuses_a_checkpoint_this_model_has_no_place_for(tmp_path):
    """Unconditional cannot inherit conditioned: the action embedding would be
    silently dropped, and the run would look fine while ignoring it."""
    source = tmp_path / "source"
    train(tiny_config(model=TINY_ACTIONS, checkpoint_dir=str(source)), monitor=Recorder())
    cfg = tiny_config(steps=0, init_from=str(source / "checkpoint.pt"))
    with pytest.raises(ValueError, match="no place for"):
        train(cfg, monitor=Recorder())


def test_a_runs_own_checkpoint_wins_over_init_from(tmp_path):
    """Otherwise every restart of a long run would throw away its progress."""
    source, target = tmp_path / "source", tmp_path / "target"
    train(tiny_config(checkpoint_dir=str(source)), monitor=Recorder())
    train(tiny_config(checkpoint_dir=str(target)), monitor=Recorder())
    own = torch.load(target / "checkpoint.pt", weights_only=False)["model"]

    cfg = tiny_config(
        steps=8, checkpoint_dir=str(target), init_from=str(source / "checkpoint.pt")
    )
    train(cfg, monitor=Recorder())
    resumed = torch.load(target / "checkpoint.pt", weights_only=False)

    assert resumed["step"] == 8, "it resumed its own run rather than starting over"
    seeded = torch.load(source / "checkpoint.pt", weights_only=False)["model"]
    assert not torch.equal(own["embed.weight"], seeded["embed.weight"]), "the two differ"


def test_parameters_that_came_from_scratch_get_their_own_rate_and_no_decay(tmp_path):
    """Measured on the action embedding: sharing the fine-tuning rate of 14.5M
    converged weights, it shrank and sensitivity stalled; at 10x with no weight
    decay it grew and sensitivity rose four-fold."""
    source = tmp_path / "source"
    train(tiny_config(checkpoint_dir=str(source)), monitor=Recorder())
    cfg = tiny_config(
        model=TINY_ACTIONS, steps=0, init_from=str(source / "checkpoint.pt"),
        fresh_param_lr_mult=10.0,
    )
    model = DiT(cfg.model)
    groups = param_groups(model, ["action_embed.weight"], cfg.optim.fresh_param_lr_mult)

    assert len(groups) == 2
    assert groups[0]["lr_mult"] == 10.0 and groups[0]["weight_decay"] == 0.0
    assert [p.shape for p in groups[0]["params"]] == [model.action_embed.weight.shape]
    assert groups[1]["lr_mult"] == 1.0
    total = sum(len(g["params"]) for g in groups)
    assert total == len(list(model.parameters())), "every parameter lands in exactly one group"


def test_one_rate_throughout_when_nothing_is_fresh_or_the_multiplier_is_off():
    cfg = tiny_config(model=TINY_ACTIONS, fresh_param_lr_mult=10.0)
    model = DiT(cfg.model)
    assert len(param_groups(model, [], cfg.optim.fresh_param_lr_mult)) == 1
    off = tiny_config(model=TINY_ACTIONS, fresh_param_lr_mult=1.0)
    assert len(param_groups(model, ["action_embed.weight"], off.optim.fresh_param_lr_mult)) == 1


def test_a_seeded_run_resumes_with_its_groups_intact(tmp_path):
    """The optimizer state only loads back if the groups line up, so which
    parameters were fresh has to survive in the checkpoint rather than being
    recomputed from a flag that may not be passed again."""
    source, target = tmp_path / "source", tmp_path / "target"
    train(tiny_config(checkpoint_dir=str(source)), monitor=Recorder())
    seeded = tiny_config(
        model=TINY_ACTIONS, checkpoint_dir=str(target),
        init_from=str(source / "checkpoint.pt"),
    )
    train(seeded, monitor=Recorder())
    saved = torch.load(target / "checkpoint.pt", weights_only=False)
    assert saved["fresh_params"] == ["action_embed.weight"]

    # Resuming without init_from must still rebuild the two groups, from the checkpoint.
    resumed = train(
        tiny_config(model=TINY_ACTIONS, steps=8, checkpoint_dir=str(target)),
        monitor=Recorder(),
    )
    assert resumed is not None
    assert torch.load(target / "checkpoint.pt", weights_only=False)["step"] == 8


def test_a_causal_run_will_not_resume_a_bidirectional_checkpoint(tmp_path):
    """Masking attention changes what every weight means, so the two are different
    models even though their tensors line up exactly. Nothing would raise on its own:
    the mask is a buffer, not a parameter, so the load would quietly succeed."""
    bidirectional = tiny_config(steps=2, checkpoint_dir=str(tmp_path), checkpoint_every=2)
    train(bidirectional, monitor=Recorder())

    causal = tiny_config(
        steps=4,
        model=replace(bidirectional.model, causal=True),
        checkpoint_dir=str(tmp_path),
    )
    with pytest.raises(ValueError, match="causal: checkpoint has False, config has True"):
        train(causal, monitor=Recorder())


def test_checkpoints_from_before_causal_attention_resume_as_bidirectional(tmp_path):
    """Every checkpoint so far was trained without the setting, so its absence has to
    read as the old behaviour rather than as a mismatch."""
    cfg = tiny_config(steps=2, checkpoint_dir=str(tmp_path), checkpoint_every=2)
    train(cfg, monitor=Recorder())

    path = tmp_path / "checkpoint.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    del state["config"]["model"]["causal"]
    torch.save(state, path)

    train(replace(cfg, steps=4), monitor=Recorder())  # resumes rather than raising


def test_a_causal_run_trains_with_a_clean_prefix():
    """context_prob reaches the loss from TrainConfig, on the model it is meant for."""
    causal = DiTConfig(frames=8, dim=32, depth=2, heads=2, causal=True, actions=len(Action))
    rec = Recorder()
    train(tiny_config(model=causal, context_prob=0.5, steps=4), monitor=rec)
    assert rec.logs and all(math.isfinite(m["loss"]) for _, m in rec.logs)


def test_the_logged_lr_is_the_base_rate_even_with_fresh_parameters(tmp_path):
    """A warm start puts the fresh parameters in their own group at
    fresh_param_lr_mult times the rate. The log reported group 0 -- which is that
    one -- so a run warming up to 3e-4 read 3e-4 at step 50 instead of 3e-5."""
    source = tmp_path / "source"
    train(tiny_config(checkpoint_dir=str(source)), monitor=Recorder())
    rec = Recorder()
    cfg = tiny_config(
        model=TINY_ACTIONS, steps=4, lr=1e-3, warmup_steps=100,
        init_from=str(source / "checkpoint.pt"), fresh_param_lr_mult=10.0,
        carry="weights",  # warmup from 0; a carried start ramps from the parent's rate
    )
    train(cfg, monitor=rec)

    for step, metrics in rec.logs:
        assert metrics["lr"] == pytest.approx(1e-3 * step / 100), step


def test_training_reads_clips_with_random_keys():
    rec = Recorder()
    train(tiny_config(model=TINY_ACTIONS, random_keys=0.5, steps=2), monitor=rec)
    assert rec.logs and all(math.isfinite(m["loss"]) for _, m in rec.logs)


# --- the explorer ----------------------------------------------------------------

EXPLORE_TINY = DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=2, heads=2,
                         causal=True, actions=5, predict="data")


def test_a_causal_colour_model_trains_on_the_explorer(tmp_path):
    """The whole path for the explorer: its clips, colour tokens, actions, a clean
    prefix, random keys, validation and colour sample GIFs."""
    from dataclasses import asdict

    from tiny_world_model.config import compose

    rec = Recorder()
    explorer = asdict(compose(["game=explore"]).data) | {"random_keys": 0.5, "workers": 0}
    cfg = tiny_config(model=EXPLORE_TINY, data=explorer, context_prob=0.5, steps=4,
                      val_every=2, val_clips=2, checkpoint_dir=str(tmp_path))
    train(cfg, monitor=rec)
    assert rec.logs and all(math.isfinite(m["loss"]) for _, m in rec.logs)
    assert any("val_loss" in m for _, m in rec.logs)
    assert rec.samples and rec.samples[-1][1].dtype == torch.uint8
    gif = clips_to_gif(rec.samples[-1][1])
    assert gif[:3] == b"GIF"


def test_a_model_that_does_not_fit_the_game_is_refused():
    from dataclasses import asdict

    from tiny_world_model.config import compose

    explorer = asdict(compose(["game=explore"]).data) | {"workers": 0}
    with pytest.raises(ValueError, match="model expects"):
        train(tiny_config(data=explorer, steps=1), monitor=Recorder())


def test_samples_are_described_for_either_kind_of_frame():
    from tiny_world_model.train import describe_samples

    assert "pixels on" in describe_samples(torch.zeros(1, 2, 4, 4, dtype=torch.bool))
    assert "colours" in describe_samples(torch.full((1, 2, 4, 4), 7, dtype=torch.uint8))


def test_a_run_that_diverges_stops_and_keeps_its_last_good_checkpoint(tmp_path, monkeypatch):
    """A NaN loss makes NaN weights; the run stops instead of training on, and the
    checkpoint on disk is still the last finite one."""
    import tiny_world_model.train as tr

    real = tr.flow_matching_loss
    calls = {"n": 0}

    def poisoned(*args, **kwargs):
        calls["n"] += 1
        loss = real(*args, **kwargs)
        return loss * float("nan") if calls["n"] > 4 else loss

    monkeypatch.setattr(tr, "flow_matching_loss", poisoned)
    rec = Recorder()
    with pytest.raises(tr.Diverged, match="step 5"):
        train(tiny_config(steps=10, log_every=1, checkpoint_dir=str(tmp_path),
                          checkpoint_every=2), monitor=rec)
    state = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert state["step"] == 4
    assert all(torch.isfinite(v).all() for v in state["model"].values())


def test_a_loss_that_is_not_finite_now_and_then_is_tolerated():
    """fp16 overflow makes the odd NaN window, which the GradScaler skips: only
    `nan_patience` in a row, or non-finite weights, stop a run."""
    import tiny_world_model.train as tr

    t = tr.Trainer.__new__(tr.Trainer)
    t.cfg, t.bad_logs, t.ckpt = tiny_config(), 0, None
    t.weights_finite = lambda: True
    t._to_board = lambda f: None
    nan = float("nan")
    for step, loss in enumerate([0.1, nan, nan, 0.1, nan, nan, 0.1]):  # never 3 in a row
        t.check(step, loss)
    with pytest.raises(tr.Diverged, match="3 log lines"):
        for step, loss in enumerate([nan, nan, nan], start=10):
            t.check(step, loss)
    t.bad_logs, t.weights_finite = 0, lambda: False
    with pytest.raises(tr.Diverged, match="weights"):
        t.check(20, nan)  # dead weights stop at once


# --- a plan: phases and a rate drawn point by point --------------------------------

def test_the_rate_follows_its_points():
    from tiny_world_model.train import rate_from_points

    pts = [[0, 0.0], [10, 1.0e-3], [20, 1.0e-3], [30, 1.0e-4]]
    assert rate_from_points(0, pts) == 0.0
    assert rate_from_points(5, pts) == pytest.approx(5e-4)
    assert rate_from_points(15, pts) == pytest.approx(1e-3)
    assert rate_from_points(25, pts) == pytest.approx(5.5e-4)
    assert rate_from_points(99, pts) == pytest.approx(1e-4)  # flat after the last point
    with pytest.raises(ValueError, match="increase"):
        rate_from_points(3, [[0, 1.0], [0, 2.0]])
    cfg = TrainConfig(steps=30, optim=OptimConfig(lr_decay="points", lr_points=pts))
    assert lr_at(25, cfg) == pytest.approx(5.5e-4)


PLAN = [
    {"name": "free", "until": 4, "causal": False, "keys": False, "context_prob": 0.0,
     "task": "video"},
    {"name": "cont", "until": 8, "causal": True, "keys": False, "context_prob": 0.5,
     "task": "world"},
    {"name": "keys", "until": 12, "causal": True, "keys": True, "context_prob": 0.5,
     "task": "world"},
]


def plan_config(**overrides):
    model = replace(TINY_ACTIONS, frames=8, causal=True)
    base = dict(model=model, steps=12, phases=PLAN, lr_decay="points",
                lr_points=[[0, 1e-4], [2, 1e-3], [10, 1e-3], [12, 1e-4]], sample_every=0)
    base.update(overrides)
    return tiny_config(**base)


def test_a_plan_is_checked_before_it_runs():
    from tiny_world_model.train import check_plan

    check_plan(plan_config())
    bad = [dict(p) for p in PLAN]
    bad[1]["until"] = 3
    with pytest.raises(ValueError, match="increasing"):
        check_plan(plan_config(phases=bad))
    with pytest.raises(ValueError, match="model.causal=true"):
        check_plan(plan_config(model=replace(TINY_ACTIONS, frames=8)))
    early = [dict(p) for p in PLAN]
    early[2]["until"] = 10
    with pytest.raises(ValueError, match="before steps"):
        check_plan(plan_config(phases=early))
    world = [dict(p) for p in PLAN]
    world[0]["task"] = "world"
    with pytest.raises(ValueError, match="needs a causal phase"):
        check_plan(plan_config(phases=world))


class PhaseSpy(Trainer):
    """Records what each step trained with."""

    seen: list

    def train_step(self, step):
        self.seen.append((step, self.phase.name, bool(self.model.causal), self.keys,
                          self.pcfg.loss.context_prob, self.task.name))
        return super().train_step(step)


def test_a_plan_switches_phases_at_their_steps_and_keeps_each_end(tmp_path):
    PhaseSpy.seen = []
    PhaseSpy(plan_config(checkpoint_dir=str(tmp_path), checkpoint_every=100)).run()
    by_step = {s: rest for s, *rest in PhaseSpy.seen}
    assert by_step[0] == ["free", False, False, 0.0, "video"]
    assert by_step[3] == ["free", False, False, 0.0, "video"]
    assert by_step[4] == ["cont", True, False, 0.5, "world"]
    assert by_step[8] == ["keys", True, True, 0.5, "world"]
    assert by_step[11] == ["keys", True, True, 0.5, "world"]
    assert (tmp_path / "checkpoint_free.pt").exists()
    assert (tmp_path / "checkpoint_cont.pt").exists()
    assert not (tmp_path / "checkpoint_keys.pt").exists()  # the last phase's end is the end
    keep = torch.load(tmp_path / "checkpoint_cont.pt", weights_only=False)
    assert keep["step"] == 8


def test_a_plan_resumed_mid_way_picks_up_in_the_right_phase(tmp_path):
    first = plan_config(checkpoint_dir=str(tmp_path), checkpoint_every=6, stop_at=6)
    Trainer(first).run()
    PhaseSpy.seen = []
    PhaseSpy(plan_config(checkpoint_dir=str(tmp_path), checkpoint_every=6)).run()
    assert PhaseSpy.seen[0][:2] == (6, "cont")
    assert [s for s, *_ in PhaseSpy.seen] == list(range(6, 12))


def test_every_log_line_says_how_long_the_loop_waited_for_data():
    rec = Recorder()
    train(tiny_config(), monitor=rec)
    waits = [m["data_wait_pct"] for _, m in rec.logs]
    assert waits and all(0 <= w <= 100 for w in waits)


def test_profiling_records_the_real_loop_when_asked_and_only_then(tmp_path, capsys):
    import gzip
    import json

    train(tiny_config(checkpoint_dir=str(tmp_path), checkpoint_every=100, steps=8,
                      profile={"at": 4, "steps": 2, "warmup": 1}), monitor=Recorder())
    out = tmp_path / "profile"
    assert sorted(p.name for p in out.iterdir()) == ["kernels_step4.txt", "trace_step4.json.gz"]
    events = json.loads(gzip.decompress((out / "trace_step4.json.gz").read_bytes()))["traceEvents"]
    names = {e.get("name", "") for e in events}
    assert {"train step 4", "train step 5"} <= names
    assert "train step 3" not in names  # the warm-up step is not kept
    assert "aten::" in (out / "kernels_step4.txt").read_text()
    assert "profiling steps 4-5" in capsys.readouterr().out

    plain = tmp_path / "plain"
    train(tiny_config(checkpoint_dir=str(plain), checkpoint_every=100), monitor=Recorder())
    assert not (plain / "profile").exists()  # off by default


def test_a_profile_window_the_run_never_reaches_writes_nothing(tmp_path):
    train(tiny_config(checkpoint_dir=str(tmp_path), checkpoint_every=100, steps=6,
                      profile={"at": 5, "steps": 4}), monitor=Recorder())
    assert not (tmp_path / "profile").exists()
