import itertools

import numpy as np

from games import coverage
from games import mixed as M


def test_watching_does_not_change_the_clips():
    """The coverage numbers describe the training stream only if watching leaves it
    as it is: same clips, frame for frame, and one set of events per recorded step."""
    for name in ("gunner", "crossing"):  # crossing's bot clones the game to look ahead
        plain = list(itertools.islice(M.game_clips(name, 3), 4))
        watched = coverage.game_events(name, seed=3, clips=4)
        assert all(len(log) == 32 for _, log in watched)
        for a, (b, _) in zip(plain, watched, strict=True):
            assert a.random == b.random
            np.testing.assert_array_equal(a.actions, b.actions)
            np.testing.assert_array_equal(a.frames, b.frames)


def test_events_are_read_off_the_state():
    rows = coverage.summarise("gunner", coverage.game_events("gunner", seed=0, clips=40))
    seen = {r["event"]: r for r in rows}
    assert seen["you fire"]["clips"] > 0.3
    assert seen["B pressed"]["clips"] >= seen["you fire"]["clips"]
    assert all(0 <= r["clips"] <= 1 for r in rows)
