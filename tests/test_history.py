"""A run's curves are saved with its weights, carried through warm starts, and drawn."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from test_train import TINY_ACTIONS, Recorder, tiny_config  # noqa: E402

from tiny_world_model import history  # noqa: E402
from tiny_world_model.train import PrintMonitor, train  # noqa: E402


def load(path):
    return torch.load(path, weights_only=False)


def test_a_run_saves_its_curves_in_the_checkpoint_and_draws_them(tmp_path):
    rec = Recorder()
    train(tiny_config(checkpoint_dir=str(tmp_path), checkpoint_every=3), monitor=rec)
    saved = load(tmp_path / "checkpoint.pt")["history"]
    assert [h["step"] for h in saved] == [s for s, _ in rec.logs] == [2, 4, 6]
    for h in saved:
        assert {"loss", "lr", "clips_per_sec", "grad_norm", "grad_norm_max"} <= set(h)
        assert 0 < h["grad_norm"] <= h["grad_norm_max"]
    png = (tmp_path / "losses.png").read_bytes()
    assert png.startswith(b"\x89PNG")
    segments = json.loads((tmp_path / "history.json").read_text())
    assert [s["run"] for s in segments] == [tmp_path.name]
    assert segments[0]["history"] == saved


def test_a_resumed_run_carries_on_its_history(tmp_path):
    cfg = dict(lr_decay="constant", checkpoint_dir=str(tmp_path), checkpoint_every=2)
    train(tiny_config(steps=4, **cfg), monitor=Recorder())
    train(tiny_config(steps=6, **cfg), monitor=Recorder())
    assert [h["step"] for h in load(tmp_path / "checkpoint.pt")["history"]] == [2, 4, 6]


def test_a_warm_start_keeps_the_parents_curves_and_theirs(tmp_path):
    """The lineage: a grandchild's checkpoint holds the curves of both runs before it,
    each with the step the next one started from."""
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    train(tiny_config(checkpoint_dir=str(a)), monitor=Recorder())
    # from_before_cooldown off: these parents cool down at the end, and this is about
    # the lineage's bookkeeping, not where a continuation starts.
    train(tiny_config(model=TINY_ACTIONS, steps=4, checkpoint_dir=str(b),
                      init_from=str(a / "checkpoint.pt"), from_before_cooldown=False),
          monitor=Recorder())
    train(tiny_config(model=TINY_ACTIONS, steps=2, checkpoint_dir=str(c),
                      init_from=str(b / "checkpoint.pt"), from_before_cooldown=False),
          monitor=Recorder())

    state = load(c / "checkpoint.pt")
    assert [(s["run"], s["end"]) for s in state["lineage"]] == [("a", 6), ("b", 4)]
    assert [h["step"] for h in state["lineage"][0]["history"]] == [2, 4, 6]
    assert [h["step"] for h in state["lineage"][1]["history"]] == [2, 4]
    assert [h["step"] for h in state["history"]] == [2]
    segments = json.loads((c / "history.json").read_text())
    assert [s["run"] for s in segments] == ["a", "b", "c"]
    # The command line finds the same lineage in the checkpoint.
    assert [s["run"] for s in history.load(c / "checkpoint.pt")] == ["a", "b", "c"]


def test_a_checkpoint_from_before_lineages_finds_its_parent_through_init_from(tmp_path):
    """Resuming a warm-started run saved before lineages were kept: its parent is still
    named in the config, so the plot can still show where the parent's run ended."""
    a, b = tmp_path / "a", tmp_path / "b"
    train(tiny_config(checkpoint_dir=str(a)), monitor=Recorder())
    cfg = dict(model=TINY_ACTIONS, lr_decay="constant", checkpoint_dir=str(b),
               init_from=str(a / "checkpoint.pt"))
    train(tiny_config(steps=2, **cfg), monitor=Recorder())
    state = load(b / "checkpoint.pt")
    del state["lineage"], state["history"]  # as saved before this existed
    torch.save(state, b / "checkpoint.pt")

    train(tiny_config(steps=4, **cfg), monitor=Recorder())
    resumed = load(b / "checkpoint.pt")
    assert [(s["run"], s["end"]) for s in resumed["lineage"]] == [("a", 6)]
    assert [h["step"] for h in resumed["history"]] == [4], "history starts at the resume"


def test_a_plot_that_fails_never_stops_the_run(tmp_path, monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise ImportError("no matplotlib here")

    monkeypatch.setattr(history, "plot", broken)
    train(tiny_config(checkpoint_dir=str(tmp_path), checkpoint_every=2), monitor=Recorder())
    assert load(tmp_path / "checkpoint.pt")["step"] == 6
    assert capsys.readouterr().out.count("warning: no losses.png") == 1


def test_old_training_logs_are_read_back(capsys):
    """Checkpoints from before history have only their logs: PrintMonitor's lines, the
    old ones without a gradient norm and the new ones with it, read back exactly."""
    PrintMonitor().on_log(500, {"loss": 0.1234, "clips_per_sec": 393.0, "tflops": 207.3,
                                "lr": 3e-4, "grad_norm": 0.512, "gpu_util": 100.0,
                                "gpu_mem_gb": 28.2, "val_loss": 0.7783, "val_loss_ema": 0.7191,
                                "val_rollout": 0.7723, "val_rollout_ema": 0.7135})
    text = (
        "step    250  loss 0.1050  394 clips/s  207.3 TFLOPS  lr 3.00e-04  GPU busy 100%  28.2 GB\n"
        "step    250  samples -> samples_0000250.gif  16 colours\n"
        "noise from the container\n" + capsys.readouterr().out
    )
    parsed = history.parse_log(text)
    assert [h["step"] for h in parsed] == [250, 500]
    assert parsed[0] == {"step": 250, "loss": 0.105, "clips_per_sec": 394.0, "tflops": 207.3,
                         "lr": 3e-4, "gpu_util": 100.0, "gpu_mem_gb": 28.2}
    assert parsed[1]["grad_norm"] == 0.512
    assert parsed[1]["val_loss_ema"] == 0.7191 and parsed[1]["val_rollout_ema"] == 0.7135


def test_the_command_line_fills_a_run_from_its_log(tmp_path, capsys):
    """A run whose checkpoint predates history gets its curves from its log."""
    run = tmp_path / "old-run"
    train(tiny_config(checkpoint_dir=str(run)), monitor=Recorder())
    state = load(run / "checkpoint.pt")
    del state["history"], state["lineage"]  # as saved before this existed
    torch.save(state, run / "checkpoint.pt")
    log = tmp_path / "old.log"
    log.write_text("".join(f"step {s:6d}  loss 0.{s}  100 clips/s  1.0 TFLOPS  lr 1.00e-03\n"
                           for s in (2, 4, 6, 8)))  # 8: past the checkpoint, dropped

    out = tmp_path / "plot.png"
    history.main([str(run / "checkpoint.pt"), "--out", str(out), "--log", f"old-run={log}"])
    assert out.read_bytes().startswith(b"\x89PNG")
    assert "old-run: 3 log entries, ended at step 6" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no run 'other'"):
        history.main([str(run / "checkpoint.pt"), "--log", f"other={log}"])


def scalars(logdir, tag="loss/train"):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(logdir))
    events.Reload()
    return [e.step for e in events.Scalars(tag)] if tag in events.Tags()["scalars"] else []


def test_tensorboard_shows_the_lineage_on_one_step_axis(tmp_path):
    """Each run of the lineage is its own TensorBoard run, oldest first, and a
    warm-started run's steps continue from where its parent stopped."""
    pytest.importorskip("tensorboard")
    a, b = tmp_path / "a", tmp_path / "b"
    train(tiny_config(checkpoint_dir=str(a)), monitor=Recorder())
    cfg = dict(model=TINY_ACTIONS, lr_decay="constant", checkpoint_dir=str(b),
               init_from=str(a / "checkpoint.pt"), checkpoint_every=2,
               from_before_cooldown=False)
    train(tiny_config(steps=4, **cfg), monitor=Recorder())

    assert sorted(p.name for p in (b / "tb").iterdir()) == ["0-a", "1-b"]
    assert scalars(b / "tb" / "0-a") == [2, 4, 6]
    assert scalars(b / "tb" / "1-b") == [8, 10], "b's steps 2 and 4, after a's 6"
    assert scalars(b / "tb" / "1-b", "optim/grad_norm") == [8, 10]

    # Resumed, the run's board is rebuilt from its history: no step appears twice.
    train(tiny_config(steps=6, **cfg), monitor=Recorder())
    assert scalars(b / "tb" / "1-b") == [8, 10, 12]


def test_the_command_line_exports_any_lineage_to_tensorboard(tmp_path, capsys):
    pytest.importorskip("tensorboard")
    run = tmp_path / "run"
    train(tiny_config(checkpoint_dir=str(run)), monitor=Recorder())
    history.main([str(run / "history.json"), "--out", str(tmp_path / "p.png"),
                  "--tensorboard", str(tmp_path / "board")])
    assert scalars(tmp_path / "board" / "0-run") == [2, 4, 6]
    assert "tensorboard --logdir" in capsys.readouterr().out


class FakeVolume:
    """The two calls modal_board makes, over a dict of path -> bytes."""

    def __init__(self, files):
        self.files = files

    def listdir(self, path, recursive=False):
        from modal.types import FileEntry, FileEntryType

        found = [FileEntry(path=p, type=FileEntryType.FILE, mtime=0, size=len(b))
                 for p, b in self.files.items() if p.startswith(path + "/")]
        if not found:
            raise FileNotFoundError(path)
        return found

    def read_file_into_fileobj(self, path, fileobj):
        return fileobj.write(self.files[path])


def test_modal_board_mirrors_a_runs_board_folder(tmp_path):
    pytest.importorskip("modal")
    from modal_board import sync

    vol = FakeVolume({"runs/r/tb/0-a/events.1": b"aa", "runs/r/tb/1-r/events.2": b"b",
                      "runs/r/checkpoint.pt": b"weights, never copied"})
    assert sync(vol, "runs/r/tb", tmp_path) == 2
    assert (tmp_path / "0-a" / "events.1").read_bytes() == b"aa"
    assert sync(vol, "runs/r/tb", tmp_path) == 0, "nothing changed, nothing copied"

    vol.files["runs/r/tb/1-r/events.2"] = b"bigger"  # the live run logged more
    del vol.files["runs/r/tb/0-a/events.1"]          # a restart rebuilt the lineage
    vol.files["runs/r/tb/0-a/events.3"] = b"new"
    assert sync(vol, "runs/r/tb", tmp_path) == 3
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")
                  if p.is_file()) == ["0-a/events.3", "1-r/events.2"]
    assert sync(vol, "runs/nothing/tb", tmp_path / "x") == 0, "a run that has not logged yet"


def test_a_parent_saved_on_the_modal_volume_is_found_in_the_local_run_folders(
        tmp_path, monkeypatch):
    """Runs on Modal name their parent by its volume path (/vol/runs/<run>/<file>); a
    copy fetched into a local run folder stands in for it."""
    from tiny_world_model import history

    a, b = tmp_path / "runs" / "a", tmp_path / "b"
    train(tiny_config(checkpoint_dir=str(a)), monitor=Recorder())
    train(tiny_config(model=TINY_ACTIONS, steps=2, lr_decay="constant", checkpoint_dir=str(b),
                      init_from=str(a / "checkpoint.pt")), monitor=Recorder())
    state = load(b / "checkpoint.pt")
    del state["lineage"]  # as saved before lineages were kept ...
    state["config"]["checkpoint"]["init_from"] = "/vol/runs/a/checkpoint.pt"  # ... on Modal
    torch.save(state, b / "checkpoint.pt")
    assert [s["run"] for s in history.lineage_of(b / "checkpoint.pt")] == ["b"]
    monkeypatch.setattr(history, "RUN_ROOTS", [tmp_path / "runs"])
    assert [s["run"] for s in history.lineage_of(b / "checkpoint.pt")] == ["a", "b"]
