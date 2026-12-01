"""PyTorch dataset that plays the run-and-gun inside DataLoader workers.

    loader = DataLoader(GunnerClips(seed=0), batch_size=64, num_workers=4)
    batch["frames"]   # (64, clip_len + 1, 64, 96) uint8 palette indices, 0..15
    batch["actions"]  # (64, clip_len) int64, 0..11 (games.gunner.action)
    batch["lives"], batch["kills"], batch["random"], batch["map_seed"]  # (64,) each

Nothing is stored. Every clip is a new level entered at a random point
(games/gunner/rollout.py), each worker its own stream; re-iterating the same dataset
replays the same clips, so another seed gives a fixed validation set. The only torch
import under games/gunner.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from games.gunner.rollout import clip_stream


class GunnerClips(IterableDataset):
    def __init__(self, seed: int = 0, clip_len: int = 32, max_skip: int = 900,
                 random_keys: float = 0.5, look: str = "random",
                 reference: bool | str = False) -> None:
        super().__init__()
        self.seed = seed
        self.clip_len = clip_len
        self.max_skip = max_skip
        self.random_keys = random_keys
        self.look = look
        # First two frames: another moment of the same game (True / "frame") or the
        # world's sprite sheet ("sheet"); see rollout.clip_stream.
        self.reference = reference

    def __iter__(self):
        # Each worker its own stream, or every worker would play the same levels.
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        stream_seed = int(np.random.SeedSequence([self.seed, worker_id]).generate_state(1)[0])
        for clip in clip_stream(stream_seed, self.clip_len, self.max_skip, self.random_keys,
                                 look=self.look, reference=self.reference):
            yield {
                "frames": torch.from_numpy(clip.frames),
                "actions": torch.from_numpy(clip.actions),
                "start_tick": clip.start_tick,
                "lives": clip.lives,
                "kills": clip.kills,
                "random": clip.random,
                "map_seed": clip.map_seed,
            }
