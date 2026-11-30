"""The controller games (Sky Raid, Glide, Crossing, Ascent, Cavern, Dungeon), the
registry and the launcher."""

import itertools

import numpy as np
import pytest

from games import controller as C
from games.arcade import shows_game_over
from games.registry import GAMES, MIX

ARCADE = ("skyraid", "glide", "crossing", "ascent", "cavern", "dungeon")


@pytest.mark.parametrize("name", ARCADE)
def test_frames_are_palette_indices_and_deterministic(name):
    e = GAMES[name]
    keys = C.random_keys(np.random.default_rng(0), 200, 6.0)
    runs = []
    for _ in range(2):
        g = e.make(7, "random")
        runs.append(np.stack([g.render()] + [g.step(int(k)) for k in keys]))
    assert runs[0].shape == (201, 64, 96) and runs[0].dtype == np.uint8 and runs[0].max() < 16
    assert np.array_equal(*runs)
    looks = {e.make(s, "random").render().tobytes() for s in range(12)}
    assert len(looks) == 12  # every seed its own world


@pytest.mark.parametrize("name", ARCADE)
def test_game_over_freezes_the_frame_with_the_banner(name):
    g = GAMES[name].make(3, "random")
    g.lives = 1
    g.die(40, 30)
    for _ in range(g.dying_frames + 2):
        frame = g.step(C.key())
    assert g.done and shows_game_over(frame)
    assert np.array_equal(g.step(C.key(C.RIGHT, True, True)), frame)


@pytest.mark.parametrize("name", ARCADE)
def test_a_lost_life_comes_back_blinking(name):
    g = GAMES[name].make(4, "random")
    g.die(40, 30)
    for _ in range(g.dying_frames):
        g.step(C.key())
    assert g.lives == 2 and not g.done and g.invulnerable > 0


def test_only_controller_keys_are_accepted():
    g = GAMES["glide"].make(1, "random")
    with pytest.raises(ValueError):
        g.step(20)


@pytest.mark.parametrize("name", ARCADE)
def test_the_bot_plays_and_scores(name):
    e = GAMES[name]
    scores = []
    for seed in range(4):
        g = e.make(seed, "random")
        bot = e.bot(np.random.default_rng(seed))
        for _ in range(1000):  # Ascent and Dungeon score slowly: gems, rooms
            if g.done:
                break
            g.step(e.bot_key(bot, g), render=False)
        scores.append(g.tally)
    assert np.mean(scores) > 3, scores


def test_glide_flaps_and_gravity_wins():
    g = GAMES["glide"].make(2, "random")
    y0 = g.y
    for _ in range(10):
        g.step(C.key(), render=False)
    assert g.y > y0  # falls
    y1 = g.y
    g.step(C.key(a=True), render=False)
    g.step(C.key(), render=False)
    assert g.y < y1  # a flap lifts


def test_every_glide_gap_can_be_flown():
    from games.glide import Glide

    for s in range(40):
        w = Glide(seed=s).theme
        assert w.flap ** 2 / (2 * w.gravity) < 0.6 * w.gap  # one flap stays inside a gap


def test_crossing_traffic_is_a_function_of_time():
    g = GAMES["crossing"].make(5, "random")
    lane = next(i for i in range(2, 50) if g.lane(i)[0] != 0)
    before = g.objects(lane)
    h = g.clone()
    for _ in range(10):
        h.step(C.key(), render=False)
    h2 = GAMES["crossing"].make(5, "random")
    h2.tick = h.tick
    assert h.objects(lane) == h2.objects(lane) != before


@pytest.mark.parametrize("name", list(GAMES))
def test_every_registry_knob_turns_and_turns_back(name):
    e = GAMES[name]
    g = e.make(9, e.looks[0])
    drawn = dict(e.params(g))
    assert drawn, "every game shows some numbers to tune"
    k, v = next(iter(drawn.items()))
    e.set_param(g, k, v * 2 if isinstance(v, float) else v + 1)
    assert e.params(g)[k] != v
    e.set_param(g, k, v)
    assert e.params(g)[k] == v
    g.step(e.to_game(C.key(C.RIGHT, True, True)))


def test_mixes_name_any_colour_games():
    from games.mixed import mixed_stream, parse

    assert parse("all") == MIX and parse("glide+crossing") == ("glide", "crossing")
    with pytest.raises(ValueError):
        parse("explore+dino")
    clips = list(itertools.islice(mixed_stream(0, games=("skyraid", "glide", "crossing")), 30))
    assert {c.game for c in clips} == {"skyraid", "glide", "crossing"}
    assert all(c.frames.shape == (33, 64, 96) and c.actions.max() < C.NUM_KEYS for c in clips)


def test_training_accepts_any_mix():
    pytest.importorskip("torch")
    from hydra.utils import instantiate

    from tiny_world_model.config import compose

    for games in ("[explore,gunner]", "[skyraid,glide,crossing]"):
        cfg = compose(["game=mix", f"data.dataset.games={games}"])
        instantiate(cfg.data.dataset)(seed=0, clip_len=31)
    cfg = compose(["game=mix", "data.dataset.games=[glide,chess]"])
    with pytest.raises(ValueError, match="chess"):
        instantiate(cfg.data.dataset)(seed=0, clip_len=31)


def test_the_launcher_drives_every_game(monkeypatch):
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from games.launcher import Launcher

    pygame.init()
    screen = pygame.display.set_mode((960, 560))
    font = pygame.font.SysFont("menlo", 14)
    launcher = Launcher("dino")
    for i, name in enumerate(launcher.names):
        launcher.game_i, launcher.look_i = i, 0
        launcher.new_world()
        launcher.sel = 5  # the first of the world's own numbers
        launcher.change(1)
        launcher.reset_params()
        frame = launcher.game.step(GAMES[name].to_game(C.key(C.RIGHT)))
        launcher.draw(screen, frame, font, font, 576, 384)
    pygame.quit()


def busyness(frame: np.ndarray) -> float:
    """Share of neighbouring pixel pairs that differ: high reads as noise."""
    return float(((frame[:, 1:] != frame[:, :-1]).mean() + (frame[1:] != frame[:-1]).mean()) / 2)


@pytest.mark.parametrize("name", MIX)
def test_random_worlds_are_about_as_calm_as_hand_made_ones(name):
    """The first random worlds were 2-3x busier than the classic looks (neighbouring
    pixels differing 27-38% of the time against 11-13%) and hard to read. Curated art
    directions, calm textures and drawn sprites brought them back; keep them there."""
    e = GAMES[name]
    busy = []
    for s in range(12):
        g = e.make(300 + s, "random")
        for _ in range(30):
            g.step(e.to_game(C.key(C.RIGHT)))
        busy.append(busyness(g.render()))
    assert np.median(busy) < 0.22, busy


def test_colours_come_from_a_real_art_direction():
    from games import theme as K

    for s in range(200):
        r = K.roles(np.random.default_rng(s))
        st = K.STYLES[r["style"]]
        for part in ("sky", "far", "mid", "ground", "lip", "floor", "liquid"):
            assert r[part] in st[part], (s, part)
        for base, detail in (("floor", "floor2"), ("ground", "ground2"), ("liquid", "liquid2")):
            assert K._DIST[r[base], r[detail]] <= 110  # detail is a shade, not a contrast
        assert K.distinct(r["hero"], r["sky"], 60) and K.distinct(r["hero"], r["floor"], 60)


def _same_theme(a, b) -> bool:
    import dataclasses

    def eq(x, y):
        if isinstance(x, np.ndarray):
            return np.array_equal(x, y)
        if isinstance(x, (list, tuple)):
            return len(x) == len(y) and all(eq(p, q) for p, q in zip(x, y, strict=True))
        if isinstance(x, dict):
            return x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
        if dataclasses.is_dataclass(x) or hasattr(x, "__dict__"):
            return eq(vars(x), vars(y))
        return x == y

    return eq(a, b)


@pytest.mark.parametrize("name", ARCADE)
def test_the_classic_look_is_the_default_and_the_same_in_every_world(name):
    """Every game opens on a hand-made look (first in `looks`, so the launcher starts
    there); only the layout changes with the seed."""
    e = GAMES[name]
    assert e.looks[0] == "classic"
    a, b = e.make(1, "classic"), e.make(2, "classic")
    assert _same_theme(a.theme, b.theme)
    if name != "glide":  # glide's first pillar starts off screen
        assert not np.array_equal(a.render(), b.render())


def test_some_random_worlds_get_the_classic_look():
    e = GAMES["dungeon"]
    classic = e.make(0, "classic").theme
    share = np.mean([_same_theme(e.make(s, "random").theme, classic) for s in range(200)])
    assert 0.03 < share < 0.2


def test_detail_is_a_natural_shade():
    """Detail picked as any colour at the right distance put red specks on brown rock;
    it comes from each colour's own shades now."""
    from games import theme as K

    rng = np.random.default_rng(0)
    for c in range(16):
        for _ in range(20):
            assert K.near(rng, c, 20, 100) in K.SHADES[c]
