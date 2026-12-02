import itertools

import numpy as np

from games import coverage, events
from games import mixed as M


def test_watching_does_not_change_the_clips():
    """The coverage numbers describe the training stream only if watching leaves it
    as it is: same clips, frame for frame, and one set of events per recorded step."""
    # (watching is now part of `record`; this still checks it changes nothing)
    for name in ("gunner", "crossing", "dungeon"):  # crossing's bot clones the game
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


def test_dungeon_mechanics_are_read_off_positions_and_keys():
    """The dungeon's benchmark mechanics that are no counter: a walk, a strafe (A held,
    moved, facing kept), a wall stopping you, a doorway, and back into the room left."""
    from games import controller as C
    from games.dungeon import Dungeon

    g = Dungeon(seed=0, look="classic")  # the first room: no doorway up
    assert not g.doors(0, 0)[C.UP] and g.doors(0, 0)[C.RIGHT]
    g.invulnerable = 10**6  # nothing in the room may end the walk

    def hold(key, until, most=300):
        seen = set()
        for _ in range(most):
            a = events.snapshot(g)
            g.step(key)
            ev = events.step_events(a, events.snapshot(g), key, key)
            seen |= ev
            if until in ev:
                return seen
        raise AssertionError(f"no {until!r} in {most} steps: {sorted(seen)}")

    seen = hold(C.key(C.RIGHT, a=True), "strafe")  # facing down, A held, walk right
    assert {"walk right", "A held"} <= seen and g.facing == C.DOWN
    seen = hold(C.key(C.RIGHT), "doorway right")
    assert "back" not in seen and (g.rx, g.ry) == (1, 0)
    for _ in range(20):  # let the room finish sliding in
        g.step(C.key())
    seen = hold(C.key(C.LEFT), "doorway left")
    assert "back" in seen and (g.rx, g.ry) == (0, 0)
    for _ in range(20):
        g.step(C.key())
    hold(C.key(C.UP), "wall stops you")
    log = events.clip_events([{"room~"}, set(), {"room~", "back"}])
    assert "back in clip" in log[2]
    assert "back in clip" not in events.clip_events([{"room~", "back"}])[0]

    run = [{"strafe"}] * events.STRAFE_HELD
    assert "strafe held" in events.clip_events([set(x) for x in run])[-1]
    assert "strafe held" not in events.clip_events([set(x) for x in run[1:]])[-1]


def test_keep_favours_clips_with_the_event_and_keeps_the_key_split():
    """`keep` with nothing but kills kept gives only clips with a kill, from bots and
    random keys alike (whose keys is drawn before the retries); off, the stream is
    the one it always was."""
    stream = M.game_clips("dungeon", 5, look="classic", keep={"other": 0.0, "kill": 1.0})
    clips = list(itertools.islice(stream, 12))
    assert all("kill" in events.named(c.log) for c in clips)
    assert {c.random for c in clips} == {True, False}
    plain = list(itertools.islice(M.game_clips("dungeon", 5, look="classic"), 3))
    same = list(itertools.islice(M.game_clips("dungeon", 5, look="classic", keep=None,
                                              hold_a=0.0), 3))
    for a, b in zip(plain, same, strict=True):
        np.testing.assert_array_equal(a.frames, b.frames)
    assert M.kept(clips[0], {"other": 0.2, "kill": 0.7, "GAME OVER": 1.0}) == 0.7
    assert M.kept(clips[0], {"other": 0.2}) == 0.2


def test_hold_a_holds_a_through_whole_dpad_holds():
    from games import controller as C

    rng = lambda: np.random.default_rng(4)  # noqa: E731
    np.testing.assert_array_equal(C.random_keys(rng(), 400, 3.0),
                                  C.random_keys(rng(), 400, 3.0, hold_a=0.0))
    keys = C.random_keys(rng(), 400, 3.0, hold_a=1.0)
    parts = [C.parts(int(k)) for k in keys]
    assert all(a for d, a, _ in parts if d != C.NONE)  # every walk with A down
    base = C.random_keys(rng(), 400, 3.0)
    assert [C.parts(int(k))[0] for k in base] == [d for d, _, _ in parts]  # same d-pad
