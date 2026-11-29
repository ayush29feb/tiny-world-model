"""Reading the dino's state back out of a rendered frame.

These are what an action-adherence check rests on: if the model's clip says the
dino jumped, it has to be measurable the same way the engine's is.
"""

import numpy as np

from games.dino import measure
from games.dino.game import Action, DinoConfig, DinoGame

JUMP_AND_LAND = [Action.NOOP] * 5 + [Action.JUMP] * 12 + [Action.NOOP] * 10


def engine_altitudes(actions, seed: int = 0) -> np.ndarray:
    """What the game itself says the altitude was, frame by frame."""
    game = DinoGame(seed=seed)
    game.render()
    heights = [round(game.altitude)]
    for action in actions:
        game.step(int(action))
        heights.append(round(game.altitude))
    return np.array(heights)


def test_altitude_read_from_the_frame_matches_the_engine():
    frames = measure.play(JUMP_AND_LAND, seed=0)
    assert np.array_equal(measure.altitude_trace(frames), engine_altitudes(JUMP_AND_LAND))


def test_a_jump_leaves_the_ground_and_comes_back():
    trace = measure.altitude_trace(measure.play(JUMP_AND_LAND, seed=0))
    assert trace[0] == 0, "starts on the ground"
    assert trace.max() > 15, f"should clear a rock, peaked at {trace.max()}"
    assert trace[5] == 0, "the jump has not taken effect yet on the frame it is pressed"
    assert trace[8] > 0, "and has by three frames later"


def test_standing_still_never_leaves_the_ground():
    trace = measure.altitude_trace(measure.play([Action.NOOP] * 20, seed=0))
    assert np.array_equal(trace, np.zeros(21, dtype=int))


def test_ducking_shows_up_as_a_shorter_sprite():
    standing = measure.height_trace(measure.play([Action.NOOP] * 4, seed=0))
    ducking = measure.height_trace(measure.play([Action.DUCK] * 4, seed=0))
    assert set(standing.tolist()) == {12}
    assert set(ducking[1:].tolist()) == {7}, "the first frame is before any action"


def test_the_ground_and_its_dots_are_not_mistaken_for_the_dino():
    """Everything is drawn into the frame, including a ground line right under the
    dino's feet; altitude 0 means resting on it, not standing on nothing."""
    frame = measure.play([Action.NOOP], seed=0)[0]
    assert frame[DinoConfig.ground_y].all(), "the ground line is drawn"
    assert measure.altitude(frame) == 0


def test_an_empty_band_reads_as_empty_rather_than_as_an_altitude():
    assert measure.altitude(np.zeros((48, 128), dtype=bool)) == measure.EMPTY
    assert measure.sprite_height(np.zeros((48, 128), dtype=bool)) == measure.EMPTY


def test_play_is_deterministic():
    assert np.array_equal(measure.play(JUMP_AND_LAND, seed=3), measure.play(JUMP_AND_LAND, seed=3))


def test_one_changed_action_gives_an_exact_counterfactual():
    """The same seed replayed with one key press changed is the ground truth a
    model's answer to that same change gets held against."""
    without = [Action.NOOP] * 20
    with_jump = list(without)
    with_jump[5] = Action.JUMP
    a, b = measure.play(without, seed=1), measure.play(with_jump, seed=1)
    assert np.array_equal(a[:6], b[:6]), "identical up to the frame the press changes"
    assert not np.array_equal(a[6:], b[6:])
    assert measure.altitude_trace(b).max() > 15
    assert measure.altitude_trace(a).max() == 0


def _crash_frame():
    game = DinoGame(seed=0)
    for _ in range(5000):
        frame = game.step(0)  # run into the first obstacle
        if game.done:
            return frame
    raise AssertionError("never crashed")


def test_game_over_is_seen_on_a_real_crash_frame_and_nowhere_else():
    assert measure.shows_game_over(_crash_frame())
    game = DinoGame(seed=0)
    frames = [game.step(0) for _ in range(40)]
    assert not any(measure.shows_game_over(f) for f in frames)
    assert not measure.shows_game_over(np.zeros_like(frames[0]))


def test_game_over_survives_a_slightly_wrong_drawing():
    """Generated frames get the odd pixel wrong; that should not hide a crash."""
    frame = _crash_frame().copy()
    rows, cols = np.nonzero(frame[10:24, 30:100])
    frame[rows[::10] + 10, cols[::10] + 30] = False  # knock out a tenth of the pixels
    assert measure.shows_game_over(frame)


def test_the_score_reads_back_exactly_from_real_frames():
    game = DinoGame(seed=3)
    for _ in range(400):
        frame = game.step(Action.JUMP)  # jumping keeps it alive past a rock or two
        if game.done:
            break
        assert measure.read_score(frame) == game.score


def test_a_smudged_score_reads_as_unreadable_not_as_a_guess():
    game = DinoGame(seed=3)
    for _ in range(40):
        frame = game.step(0).copy()
    frame[1:6, 108:128] = ~frame[1:6, 108:128]  # invert the whole score
    assert measure.read_score(frame) is None
