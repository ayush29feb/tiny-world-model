"""Playable weights: export them from a training checkpoint, and fetch the released ones.

A training checkpoint holds four copies of the weights -- the trained ones, the EMA,
and AdamW's two running averages -- 232 MB at width 256 x 12. Playing needs one: the
EMA weights plus the model's settings, stored in half precision, about 29 MB.

    python -m tiny_world_model.weights CHECKPOINT OUT.pt   # export

`python -m tiny_world_model.play` with no checkpoint downloads `RELEASED` once into
~/.cache/tiny-world-model (or $TINY_WORLD_MODEL_CACHE), checks its SHA-256, and plays
it. Every load uses `torch.load(weights_only=True)`, so a downloaded file can hold
tensors and plain settings but cannot run code.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Released:
    url: str
    sha256: str
    about: str


# The weights `play` uses by default, attached to a GitHub release of this repo.
RELEASED = Released(
    url="https://github.com/ayush29feb/tiny-world-model/releases/download/"
    "dino-v1/dino-dit256x12-causal-rk.pt",
    sha256="e738c7ccea23428a8d7dcebe34f59aa0e66d41d99a39726593b2f2a4126e9658",
    about="block-causal, action-conditioned dino model: run dino-dit256x12-causal-rk, "
    "step 5,000 (EMA weights, float16)",
)


def export(checkpoint: str | Path, out: str | Path, half: bool = True) -> Path:
    """Write only what playing needs: the EMA weights and the model settings."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ema = {
        k: v.half() if half and v.is_floating_point() else v for k, v in state["ema"].items()
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {"model": state["config"]["model"]},
            "ema": ema,
            "step": state["step"],
            "source": Path(checkpoint).parent.name,
        },
        out,
    )
    return out


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_dir() -> Path:
    return Path(os.environ.get("TINY_WORLD_MODEL_CACHE", Path.home() / ".cache/tiny-world-model"))


def fetch(url: str = RELEASED.url, sha256: str | None = RELEASED.sha256) -> Path:
    """Download `url` into the cache once; with `sha256`, refuse anything else.

    The file lands under a temporary name and is renamed only after the check, so
    an interrupted or tampered download never sits in the cache looking finished.
    """
    path = cache_dir() / url.rstrip("/").rsplit("/", 1)[-1]
    if path.exists() and (sha256 is None or sha256_of(path) == sha256):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    print(f"downloading {url}", file=sys.stderr, flush=True)
    with urllib.request.urlopen(url) as response, open(partial, "wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    if sha256 is not None and (got := sha256_of(partial)) != sha256:
        partial.unlink()
        raise ValueError(f"{url} has SHA-256 {got}, expected {sha256}; not using it")
    partial.replace(path)
    print(f"saved to {path} ({path.stat().st_size / 1e6:.0f} MB)", file=sys.stderr, flush=True)
    return path


def resolve(checkpoint: str | None) -> Path:
    """None: the released weights. A URL: downloaded once. Anything else: a local file."""
    if checkpoint is None:
        return fetch()
    if checkpoint.startswith(("http://", "https://")):
        return fetch(checkpoint, sha256=None)
    return Path(checkpoint)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export playable weights from a checkpoint.")
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--full", action="store_true", help="keep float32 instead of float16")
    args = parser.parse_args()
    out = export(args.checkpoint, args.out, half=not args.full)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB, sha256 {sha256_of(out)}")


if __name__ == "__main__":
    main()
