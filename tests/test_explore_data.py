"""Explorer clips: made on the fly by bots, with the keys that produced them."""

import itertools

import numpy as np
import pytest

from games.explore.game import Action
from games.explore.rollout import Bot, clip_stream, random_keys


def take(stream, n):
    return list(itertools.islice(stream, n))


def test_clip_shapes_and_types():
    clip = next(clip_stream(seed=0, clip_len=16, num_bots=4, max_episode_frames=200))
    assert clip.frames.shape == (17, 64, 96) and clip.frames.dtype == np.uint8
    assert clip.actions.shape == (16,) and clip.actions.dtype == np.int64
    assert set(clip.actions.tolist()) <= set(range(len(Action)))


def test_the_stream_is_reproducible_from_its_seed():
    a = take(clip_stream(seed=3, num_bots=4, max_episode_frames=200), 10)
    b = take(clip_stream(seed=3, num_bots=4, max_episode_frames=200), 10)
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x.frames, y.frames) and np.array_equal(x.actions, y.actions)


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_the_frames_are_what_the_keys_make(share):
    """Replaying a clip's keys from where it started reproduces its frames exactly,
    for the bot's own clips and for random-key clips alike."""
    bot = Bot(np.random.default_rng(0), max_episode_frames=10_000, random_keys=share,
              mean_hold=8.0)
    bot.fast_forward(100)
    start = bot.game.clone()
    clip = bot.record(24)
    assert clip.random == (share == 1.0)
    replay = [start.render()] + [start.step(int(k)) for k in clip.actions]
    assert np.array_equal(np.stack(replay), clip.frames)


def test_a_random_key_clip_leaves_the_bots_own_game_going():
    bot = Bot(np.random.default_rng(1), max_episode_frames=10_000, random_keys=1.0,
              mean_hold=8.0)
    bot.fast_forward(50)
    tick, explored = bot.game.tick, bot.game.explored_count
    for _ in range(5):
        bot.record(16)
    assert bot.game.tick == tick + 5 * 16
    assert bot.game.explored_count > explored, "the Explorer kept exploring meanwhile"


def test_random_keys_ignore_the_screen_and_are_held():
    keys = random_keys(np.random.default_rng(0), 8000, mean_hold=8.0)
    counts = np.bincount(keys, minlength=len(Action)) / len(keys)
    assert np.all(np.abs(counts - 0.2) < 0.03)
    runs = np.diff(np.flatnonzero(np.diff(keys)))
    assert runs.mean() > 6


def test_the_bot_holds_its_key_through_a_step_like_a_person():
    clip = next(clip_stream(seed=2, num_bots=4, max_episode_frames=500, random_keys=0.0))
    assert (clip.actions != Action.NOOP).mean() > 0.9


def test_a_new_map_after_max_episode_frames():
    bot = Bot(np.random.default_rng(4), max_episode_frames=40, random_keys=0.0, mean_hold=8.0)
    seed = bot.game.seed
    bot.fast_forward(60)
    assert bot.game.seed != seed and bot.game.tick == 20


torch = pytest.importorskip("torch")


def test_loader_batches():
    from torch.utils.data import DataLoader

    from games.explore.dataset import ExploreClips

    loader = DataLoader(ExploreClips(seed=0, clip_len=8, num_bots=4, max_episode_frames=200),
                        batch_size=4)
    batch = next(iter(loader))
    assert batch["frames"].shape == (4, 9, 64, 96) and batch["frames"].dtype == torch.uint8
    assert batch["actions"].shape == (4, 8)
    assert batch["explored"].shape == (4,) and batch["random"].dtype == torch.bool


def test_each_worker_explores_its_own_maps():
    from torch.utils.data import DataLoader

    from games.explore.dataset import ExploreClips

    loader = DataLoader(ExploreClips(seed=0, clip_len=8, num_bots=4, max_episode_frames=200),
                        batch_size=4, num_workers=2)
    a, b = take(iter(loader), 2)  # batches alternate between the two workers
    for x in a["frames"]:
        for y in b["frames"]:
            assert not torch.equal(x, y), "two workers produced the same clip"
