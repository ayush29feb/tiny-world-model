"""Random clips of the right shape, made for nothing: for timing the GPU alone.

    data.dataset._target_=tiny_world_model.synthetic.SyntheticClips

A real game's clips cost CPU time to make, and with too few workers the GPU waits for
them (F56: the 31k run waited 55-66% of the time). To time a model -- a kernel, a
shape -- without that, train on these: the same shapes and dtypes as a game's clips,
from a pool made once, so a worker hands one out at once. What the model learns from
them is noise; only the clock is meaningful.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import IterableDataset


class SyntheticClips(IterableDataset):
    """Clips of `clip_len + 1` frames of `height` x `width` palette indices (`colours`
    of them; 2 gives bool frames, as dino's) and `clip_len` actions below `actions`.
    Other keyword arguments -- a game dataset's own settings, left over from the
    config this replaces (look, reference, ...) -- are accepted and ignored."""

    def __init__(self, seed: int = 0, clip_len: int = 32, random_keys: float = 0.0,
                 height: int = 64, width: int = 96, colours: int = 16, actions: int = 12,
                 pool: int = 256, **_ignored) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        shape = (pool, clip_len + 1, height, width)
        frames = rng.integers(colours, size=shape, dtype=np.uint8)
        self.frames = torch.from_numpy(frames > 0 if colours == 2 else frames)
        self.actions = torch.from_numpy(rng.integers(max(actions, 1), size=(pool, clip_len)))
        self.seed = seed

    def __iter__(self):
        i = self.seed
        while True:
            k = i % len(self.frames)
            yield {"frames": self.frames[k], "actions": self.actions[k]}
            i += 1
