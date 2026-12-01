"""Explorer clips: a new map each time, a random amount explored, and the keys."""

import itertools

import numpy as np
import pytest

from games.explore.bots import Explorer
from games.explore.game import Action, ExploreGame
from games.explore.rollout import clip_stream, random_keys, record, walk


def take(stream, n):
    return list(itertools.islice(stream, n))


def test_clip_shapes_and_types():
    clip = next(clip_stream(seed=0, clip_len=16, max_walk=50))
    assert clip.frames.shape == (17, 64, 96) and clip.frames.dtype == np.uint8
    assert clip.actions.shape == (16,) and clip.actions.dtype == np.int64
    assert set(clip.actions.tolist()) <= set(range(len(Action)))


def test_the_stream_is_reproducible_from_its_seed():
    a, b = take(clip_stream(seed=3, max_walk=100), 8), take(clip_stream(seed=3, max_walk=100), 8)
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x.frames, y.frames) and np.array_equal(x.actions, y.actions)


def test_every_clip_is_a_new_map_with_its_own_amount_explored():
    clips = take(clip_stream(seed=1), 40)
    assert len({c.map_seed for c in clips}) == 40
    explored = [c.explored for c in clips]
    assert max(explored) - min(explored) > 500


def test_clips_per_map_records_several_clips_from_each_map():
    clips = take(clip_stream(seed=1, clips_per_map=4), 8)
    assert len({c.map_seed for c in clips}) == 2
    # It walks on between clips: never less explored, more by the map's last clip. (A
    # walk can be short or cross known ground, so two neighbours may tie.)
    first = [c.explored for c in clips[:4]]
    assert first == sorted(first) and first[-1] > first[0], first


@pytest.mark.parametrize("share", [0.0, 1.0])
def test_the_frames_are_what_the_keys_make(share):
    """Replaying a clip's keys from where it started reproduces its frames exactly,
    for the Explorer's clips and random-key clips alike."""
    game, rng = ExploreGame(seed=4), np.random.default_rng(4)
    walk(game, rng, 120)
    start = game.clone()
    clip = record(game, Explorer(np.random.default_rng(0)), rng, 24, share, 8.0)
    assert clip.random == (share == 1.0)
    replay = [start.render()] + [start.step(int(k)) for k in clip.actions]
    assert np.array_equal(np.stack(replay), clip.frames)


def test_walking_explores_without_drawing_and_collects_what_it_crosses():
    game, rng = ExploreGame(seed=6), np.random.default_rng(6)
    first = game.explored_count
    walk(game, rng, 300)
    assert game.explored_count > 3 * first
    assert game.tick > 0 and game.tick % 4 == 0  # each walked tile counts as a step's 4 frames
    same, rng2 = ExploreGame(seed=6), np.random.default_rng(6)
    walk(same, rng2, 300)
    assert same.explored == game.explored and same.found == game.found


def test_random_keys_ignore_the_screen_and_are_held():
    keys = random_keys(np.random.default_rng(0), 8000, mean_hold=8.0)
    counts = np.bincount(keys, minlength=len(Action)) / len(keys)
    assert np.all(np.abs(counts - 0.2) < 0.03)
    assert np.diff(np.flatnonzero(np.diff(keys))).mean() > 6


def test_the_explorer_holds_its_key_through_a_step_like_a_person():
    clip = next(clip_stream(seed=2, max_walk=100, random_keys=0.0))
    assert (clip.actions != Action.NOOP).mean() > 0.9


torch = pytest.importorskip("torch")


def test_loader_batches():
    from torch.utils.data import DataLoader

    from games.explore.dataset import ExploreClips

    loader = DataLoader(ExploreClips(seed=0, clip_len=8, max_walk=50), batch_size=4)
    batch = next(iter(loader))
    assert batch["frames"].shape == (4, 9, 64, 96) and batch["frames"].dtype == torch.uint8
    assert batch["actions"].shape == (4, 8)
    assert batch["explored"].shape == (4,) and batch["random"].dtype == torch.bool


def test_each_worker_explores_its_own_maps():
    from torch.utils.data import DataLoader

    from games.explore.dataset import ExploreClips

    loader = DataLoader(ExploreClips(seed=0, clip_len=8, max_walk=50), batch_size=4,
                        num_workers=2)
    a, b = take(iter(loader), 2)  # batches alternate between the two workers
    assert not set(a["map_seed"].tolist()) & set(b["map_seed"].tolist())


def test_keys_change_once_per_tubelet():
    for share in (0.0, 1.0):
        clip = next(clip_stream(seed=3, max_walk=100, random_keys=share))
        assert np.array_equal(clip.actions[1:-1:2], clip.actions[2::2])


def test_the_explorer_follows_its_plan_with_keys_per_tubelet():
    """Its keys hold for two frames now; it lets go on a step's last frame, so a held key
    never starts a step it didn't plan. It explores as far as it does choosing every frame."""
    def explored(key_frames):
        game, rng = ExploreGame(seed=8), np.random.default_rng(8)
        player = Explorer(np.random.default_rng(8))
        before = game.explored_count
        for _ in range(8):
            record(game, player, rng, 32, 0.0, 8.0, key_frames)
        return game.explored_count - before
    assert explored(2) >= 0.8 * explored(1)
