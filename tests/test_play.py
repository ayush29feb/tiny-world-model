"""The model player: its frame-reading bot, its pictures, and a whole recorded run."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

from games.dino import Action, DinoGame  # noqa: E402
from tiny_world_model.dit import DiT, DiTConfig  # noqa: E402
from tiny_world_model.play import Watcher, picture, record, scripted_keys  # noqa: E402


def test_the_watcher_survives_the_real_game_from_pixels_alone():
    """Long model runs are only a test of the model if the player isn't what ends
    them. It decides once per two frames, as it does when playing the model."""
    for seed in range(3):
        game, watcher = DinoGame(seed=seed), Watcher()
        frame = game.render()
        for i in range(1500):
            if i % 2 == 0:
                key = watcher.key(frame)
            frame = game.step(key)
            assert not game.done, f"seed {seed}: crashed at frame {i}"


def test_scripted_keys_are_mostly_nothing_with_held_jumps_and_ducks():
    keys = scripted_keys(np.random.default_rng(0), 3000)
    assert (keys == Action.NOOP).mean() > 0.6
    runs = np.split(keys, np.flatnonzero(np.diff(keys)) + 1)
    jumps = [len(r) for r in runs if r[0] == Action.JUMP]
    ducks = [len(r) for r in runs if r[0] == Action.DUCK]
    assert jumps and ducks
    assert min(jumps) >= 8 and min(ducks) >= 12


def test_a_picture_is_the_frame_enlarged_over_a_key_bar():
    frame = DinoGame(seed=0).render()
    rgb = picture(frame, [(Action.JUMP, True), (Action.NOOP, False)], "note", scale=3)
    assert rgb.shape == (48 * 3 + 12 * 3, 128 * 3, 3) and rgb.dtype == np.uint8


def test_a_recorded_run_writes_its_gif_and_timeline(tmp_path):
    pytest.importorskip("matplotlib")
    config = DiTConfig(frames=32, dim=32, depth=1, heads=2, causal=True, actions=len(Action))
    record(DiT(config).eval(), tmp_path / "run", frames=8, steps=1, seed=0, scale=1)
    assert (tmp_path / "run.gif").stat().st_size > 0
    assert (tmp_path / "run_timeline.png").stat().st_size > 0


def test_the_explorer_gets_its_own_keys_prompts_and_colours():
    from tiny_world_model.play import DINO, EXPLORE, ExplorePrompts, game_for

    colour = DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=1, heads=2,
                       causal=True, actions=5)
    assert game_for(DiT(colour)) is EXPLORE
    assert game_for(DiT(DiTConfig(frames=8, dim=32, depth=1, heads=2, causal=True,
                                  actions=3))) is DINO
    frames, actions = ExplorePrompts(np.random.default_rng(0)).next()
    assert frames.shape == (8, 64, 96) and frames.dtype == np.uint8 and actions.shape == (7,)
    rgb = picture(frames[-1], [(4, False)], "note", scale=2, spec=EXPLORE)
    assert rgb.shape == (64 * 2 + 12 * 2, 96 * 2, 3)


def test_a_model_can_be_prompted_with_another_games_frames():
    """The explorer model on run-and-gun frames: the keys must land in its 5."""
    import numpy as np

    from tiny_world_model.play import EXPLORE, GUNNER, borrowed_prompts

    frames, keys = borrowed_prompts(GUNNER, EXPLORE)(np.random.default_rng(0)).next()
    assert frames.shape == (8, 64, 96) and keys.shape == (7,)
    assert keys.min() >= 0 and keys.max() < len(EXPLORE.keys)
    frames, keys = borrowed_prompts(EXPLORE, GUNNER)(np.random.default_rng(0)).next()
    assert keys.max() < len(GUNNER.keys)


# --- painting the reference -------------------------------------------------------

def test_painting_paints_fills_picks_and_undoes():
    from tiny_world_model.play import Painting

    image = np.zeros((8, 12), np.uint8)
    image[:, 6:] = 4
    p = Painting(image)
    p.colour, p.brush = 13, 3
    p.begin_stroke()
    p.paint(2, 2)
    assert (p.image[1:4, 1:4] == 13).all() and p.image[0, 0] == 0
    p.colour = 7
    p.begin_stroke()
    p.fill(10, 5)  # the right half, 4-connected
    assert (p.image[:, 6:] == 7).all() and p.image[0, 0] == 0
    p.pick(2, 2)
    assert p.colour == 13
    p.undo()
    assert (p.image[:, 6:] == 4).all() and p.image[2, 2] == 13
    p.reset()
    assert np.array_equal(p.image, image) and (image[:, 6:] == 4).all()


def test_a_stream_can_start_from_a_painted_reference():
    from dataclasses import replace

    from tiny_world_model.flow import Stream
    from tiny_world_model.play import start_stream, still_prompt

    config = DiTConfig(frames=10, height=64, width=96, channels=4, dim=32, depth=1, heads=2,
                       actions=12, buttons="gunner", causal=True, predict="data", reference=True)
    torch.manual_seed(0)
    model = DiT(config).eval()
    torch.nn.init.normal_(model.out.weight, std=0.1)
    painted = np.random.default_rng(0).integers(0, 16, (64, 96)).astype(np.uint8)
    frames, keys = still_prompt(painted, 4)
    assert frames.shape == (4, 64, 96) and keys.tolist() == [0, 0, 0]
    got = start_stream(model, frames, keys, steps=2, seed=3, reference=painted)
    by_hand = Stream(model, torch.from_numpy(np.concatenate([[painted, painted], frames]))[None],
                     torch.from_numpy(np.concatenate([[12, 12], keys]))[None], steps=2,
                     generator=torch.Generator().manual_seed(3))
    step = torch.zeros(1, 2, dtype=torch.long)
    assert torch.equal(got.step(step), by_hand.step(step))
    alone = start_stream(model, None, None, steps=2, seed=3, reference=painted)
    assert alone.position == 0 and alone.step(step).shape == (1, 2, 64, 96)
    # Without a reference model, the reference is ignored and the prompt is as before.
    plain = DiT(replace(config, reference=False, frames=8)).eval()
    assert start_stream(plain, frames, keys, steps=2, seed=3, reference=painted).position == 2


def test_the_window_paints_then_plays_then_edits_again(monkeypatch):
    """Headless: the editor opens first, a click paints, Enter plays, E reopens the
    editor with the painting kept, Enter plays again, Esc quits."""
    import os

    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame = pytest.importorskip("pygame")
    import tiny_world_model.play as play

    config = DiTConfig(frames=10, height=64, width=96, channels=4, dim=32, depth=1, heads=2,
                       actions=12, buttons="gunner", causal=True, predict="data", reference=True)
    model = DiT(config).eval()
    model.trained_look = "jungle"
    seen = []
    real_edit = play.edit_reference

    def watched_edit(pg, painting):
        seen.append(painting.image.copy())
        return real_edit(pg, painting)

    monkeypatch.setattr(play, "edit_reference", watched_edit)
    z = play.EDIT_ZOOM
    swatch = 96 * z // 16
    script = iter([  # pick colour 13 from the palette, then paint with it
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(13 * swatch + 5, 64 * z + 5), button=1)],
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(10 * z, 10 * z), button=1)],
        [pygame.event.Event(pygame.MOUSEBUTTONUP, pos=(10 * z, 10 * z), button=1)],
        [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0)],
    ] + [[]] * 30 + [
        [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_e, mod=0)],
        [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0)],
    ] + [[]] * 10 + [[pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0)]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(script, []))
    play.interactive(model, steps=1, scale=1, fps=1000, seed=0,
                     spec=play.game_for(model, None, "jungle"))
    assert len(seen) == 2  # opened at the start, and again on E
    assert not np.array_equal(seen[0], seen[1])  # the stroke made the first time was kept


def test_a_dungeon_model_starts_on_dungeon_frames_and_plays(monkeypatch):
    """A 20-key model trained on the dungeon alone starts there by itself (from the
    games saved in its checkpoint): real classic frames of the bot, keys changing once
    per tubelet; --game picks any controller game; the window runs it headless."""
    import os

    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame = pytest.importorskip("pygame")
    import tiny_world_model.play as play
    from games import controller as C
    from games.dungeon import Dungeon

    config = DiTConfig(frames=8, height=64, width=96, channels=4, dim=32, depth=1, heads=2,
                       actions=C.NUM_KEYS, buttons="controller", causal=True, predict="data")
    model = DiT(config).eval()
    model.trained_games, model.trained_look = ["dungeon"], "classic"
    spec = play.game_for(model, None, "classic")
    assert spec.name.startswith("dungeon") and spec.keys == C.KEY_NAMES
    frames, keys = spec.prompts(np.random.default_rng(0)).next()
    assert frames.shape == (play.PROMPT_FRAMES, 64, 96) and frames.dtype == np.uint8
    assert len(keys) == play.PROMPT_FRAMES - 1 and keys.max() < C.NUM_KEYS
    assert np.array_equal(keys[1::2], keys[2::2])  # once per tubelet
    wall = Dungeon(seed=1, look="classic").render()[-8:, :8]  # the classic stone wall
    assert np.array_equal(frames[-1][-8:, :8], wall)
    assert play.game_for(model, "skyraid", "classic").name.startswith("skyraid")
    model.trained_games = ["explore", "gunner"]
    assert play.game_for(model, None, "classic").name.startswith("explore")
    model.trained_games = ["dungeon"]

    right = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT, mod=0)
    script = iter([[right]] + [[]] * 12 + [[pygame.event.Event(pygame.KEYDOWN,
                                                                 key=pygame.K_ESCAPE, mod=0)]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(script, []))
    play.interactive(model, steps=1, scale=1, fps=1000, seed=0, spec=spec)
