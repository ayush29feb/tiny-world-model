"""PyTorch dataset of clips from several games at once (games/mixed.py).

    loader = DataLoader(MixedClips(seed=0), batch_size=64, num_workers=6)
    batch["frames"]   # (64, clip_len + 1, 64, 96) uint8 palette indices
    batch["actions"]  # (64, clip_len) int64 controller keys, 0..19 (games/controller.py)
    batch["game"]     # (64,) index into the mix's games, in the order given
    batch["random"]   # (64,) bool: random keys rather than the game's bot

`keep` and `hold_a` (games.mixed.game_clips) change which clips are made, for training
only: the validation stream (`interleaved`) stays as it was, so losses stay comparable.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from games.mixed import DEFAULT, mixed_stream


class MixedClips(IterableDataset):
    def __init__(self, seed: int = 0, clip_len: int = 32, random_keys: float = 0.5,
                 weights: dict[str, float] | None = None,
                 games: tuple[str, ...] = DEFAULT, look: str = "random",
                 keep: dict[str, float] | None = None, hold_a: float = 0.0) -> None:
        super().__init__()
        self.seed, self.clip_len, self.look = seed, clip_len, look
        self.keep = {str(k): float(v) for k, v in keep.items()} if keep else None
        self.hold_a = float(hold_a)
        self.random_keys, self.weights, self.games = random_keys, weights, tuple(games)
        from games.mixed import parse

        parse("+".join(self.games))  # unknown names fail here, not in a worker

    def __iter__(self):
        # Each worker its own stream, or every worker would play the same games.
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        seed = int(np.random.SeedSequence([self.seed, worker_id]).generate_state(1)[0])
        for clip in mixed_stream(seed, self.clip_len, self.random_keys, self.weights,
                                 self.games, self.look, self.keep, self.hold_a):
            yield {
                "frames": torch.from_numpy(clip.frames),
                "actions": torch.from_numpy(clip.actions),
                "game": self.games.index(clip.game),
                "random": clip.random,
            }
