"""PyTorch dataset that plays the explorer inside DataLoader workers.

    loader = DataLoader(ExploreClips(seed=0), batch_size=64, num_workers=2)
    batch["frames"]    # (64, clip_len + 1, 64, 96) uint8 palette indices, 0..15
    batch["actions"]   # (64, clip_len) int64: 0 NOOP, 1 UP, 2 DOWN, 3 LEFT, 4 RIGHT
    batch["explored"]  # (64,) tiles explored when each clip starts
    batch["random"]    # (64,) bool: keys from random_keys rather than the bot

Nothing is stored. Each worker runs its own room of bots (games/explore/rollout.py);
re-iterating the same dataset replays the same clips, so another seed gives a fixed
validation set. Like DinoClips, this is the only torch import under games/explore.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from games.explore.rollout import clip_stream


class ExploreClips(IterableDataset):
    def __init__(
        self,
        seed: int = 0,
        clip_len: int = 32,
        num_bots: int = 64,
        max_episode_frames: int = 3000,
        random_keys: float = 0.5,
    ) -> None:
        super().__init__()
        self.seed = seed
        self.clip_len = clip_len
        self.num_bots = num_bots
        self.max_episode_frames = max_episode_frames
        self.random_keys = random_keys

    def __iter__(self):
        # Each worker its own stream, or every worker would play the same maps.
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        stream_seed = int(np.random.SeedSequence([self.seed, worker_id]).generate_state(1)[0])
        for clip in clip_stream(stream_seed, self.clip_len, self.num_bots,
                                self.max_episode_frames, self.random_keys):
            yield {
                "frames": torch.from_numpy(clip.frames),
                "actions": torch.from_numpy(clip.actions),
                "start_tick": clip.start_tick,
                "explored": clip.explored,
                "random": clip.random,
            }
