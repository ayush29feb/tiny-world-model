"""Watch Modal runs in TensorBoard on this machine, live.

    python modal_board.py gunner-styles-dit512x12            # one run and its lineage
    python modal_board.py run-a run-b --every 30 --port 6007 # several, side by side

A run on Modal writes its TensorBoard events into the volume, under
runs/<run>/tb/<i>-<lineage run>/ (tiny_world_model/history.py). This copies those
folders to artifacts/tb/<run>/ every `--every` seconds -- only files that grew or
are new, and it deletes ones the run removed (a restarted run rebuilds its lineage's
folders) -- and serves TensorBoard over artifacts/tb on http://localhost:<port>.
Nothing runs on Modal: it only reads the volume, so it costs nothing. Ctrl-C stops it.

The run's container commits the volume every few seconds and its writer flushes every
20 s and at each checkpoint, so the board trails the run by under a minute or so.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

VOLUME_NAME = "tiny-world-model"  # modal_app.VOLUME_NAME; not imported, so no image is built
LOCAL = Path("artifacts/tb")


def sync(volume, remote: str, local: Path) -> int:
    """Mirror the volume folder `remote` into `local`; returns how many files changed."""
    from modal.types import FileEntryType

    try:
        entries = volume.listdir(remote, recursive=True)
    except Exception:  # noqa: BLE001 - not there yet: the run has not logged
        return 0
    files = {e.path[len(remote):].lstrip("/"): e for e in entries if e.type == FileEntryType.FILE}
    changed = 0
    for rel, entry in files.items():
        dest = local / rel
        if dest.exists() and dest.stat().st_size == entry.size:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".partial")
        with tmp.open("wb") as f:
            volume.read_file_into_fileobj(entry.path, f)
        tmp.replace(dest)
        changed += 1
    if local.exists():
        for path in sorted(local.rglob("*"), reverse=True):  # files before their folders
            rel = path.relative_to(local).as_posix()
            if path.is_file() and rel not in files:
                path.unlink()
                changed += 1
            elif path.is_dir() and not any(path.iterdir()):
                path.rmdir()
    return changed


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", help="run names: folders under runs/ in the volume")
    p.add_argument("--every", type=float, default=60, help="seconds between copies")
    p.add_argument("--port", type=int, default=6006)
    p.add_argument("--once", action="store_true", help="copy once and exit, no TensorBoard")
    args = p.parse_args(argv)

    import modal

    volume = modal.Volume.from_name(VOLUME_NAME)
    board = None
    try:
        while True:
            for run in args.runs:
                n = sync(volume, f"runs/{run}/tb", LOCAL / run)
                if n:
                    print(f"{time.strftime('%H:%M:%S')}  {run}: {n} files updated", flush=True)
            if args.once:
                return
            if board is None:
                board = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir",
                                          str(LOCAL), "--port", str(args.port),
                                          "--reload_interval", "15"])
                print(f"TensorBoard on http://localhost:{args.port}", flush=True)
            time.sleep(args.every)
    except KeyboardInterrupt:
        pass
    finally:
        if board is not None:
            board.terminate()


if __name__ == "__main__":
    main()
