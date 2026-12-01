"""The run-and-gun: engine rules, the level, the bot and the clip stream."""

import itertools

import numpy as np
import pytest

from games.gunner import LEFT, NONE, NUM_ACTIONS, RIGHT, GunnerGame, action, level, parts
from games.gunner.bots import Gunner
from games.gunner.game import NO_GROUND, GunnerConfig, Soldier, shows_game_over
from games.gunner.rollout import clip_stream, random_keys


def flat_start(min_columns: int = 12, config=None) -> GunnerGame:
    """A game whose first `min_columns` columns are one height, with no ledge over them."""
    for seed in range(200):
        g = GunnerGame(seed=seed, config=config)
        cols = range(min_columns)
        if len({g.ground_top(c) for c in cols}) == 1 and all(g.ledge_top(c) < 0 for c in cols):
            return g
    raise AssertionError("no flat start in 200 seeds")


def test_actions_are_the_twelve_key_combinations():
    combos = {parts(a) for a in range(NUM_ACTIONS)}
    assert len(combos) == NUM_ACTIONS
    assert action(RIGHT, jump=True, shoot=True) == 11 and parts(11) == (RIGHT, True, True)
    assert action() == 0 and parts(action(LEFT, shoot=True)) == (LEFT, False, True)


def test_frames_are_palette_indices_and_deterministic():
    keys = random_keys(np.random.default_rng(0), 300, 6.0)
    runs = []
    for _ in range(2):
        g = GunnerGame(seed=3)
        runs.append(np.stack([g.render()] + [g.step(int(k)) for k in keys]))
    assert runs[0].shape == (301, 64, 96) and runs[0].dtype == np.uint8
    assert runs[0].max() < 16
    assert np.array_equal(*runs)


def test_the_level_is_a_pure_function_of_seed_and_column():
    a = level(5, np.arange(-300, 300))
    b = level(5, np.arange(100, 200))
    for key in a:
        assert np.array_equal(a[key][400:500], b[key])
    g = GunnerGame(seed=0)
    h = int(level(g.seed, [630])["height"][0])  # far away: the cached window is refilled
    assert g.ground_top(630) == (64 - 8 * h if h else NO_GROUND)  # from the same function


def test_pits_are_two_columns_with_banks_of_one_height():
    cols = np.arange(-4000, 4000)
    h = level(9, cols)["height"]
    starts = np.flatnonzero((h[1:] == 0) & (h[:-1] > 0)) + 1
    assert len(starts) > 50
    for s in starts:
        assert h[s + 1] == 0 and h[s + 2] > 0  # two wide
        assert h[s - 1] == h[s + 2]  # both banks the same height: every pit can be jumped


def test_a_jump_clears_two_tiles_and_lands():
    g = flat_start()
    floor = g.y
    peak = floor
    g.step(action(NONE, jump=True), render=False)
    for _ in range(40):
        g.step(action(), render=False)
        peak = min(peak, g.y)
    assert floor - peak >= 16  # two tiles: up onto a ledge
    assert g.on_ground and g.y == floor


def test_a_shot_kills_a_soldier_and_counts_it():
    g = flat_start()
    g.soldiers = [Soldier(g.x + 40, g.y, -1)]
    g.sent.update(range(-50, 50))  # no others
    for _ in range(12):
        g.step(action(NONE, shoot=True))
    assert g.soldiers == [] and g.kills == 1 and g.lives == 3


def test_buttons_act_on_the_press_not_while_held():
    """Holding fire fires once; each new press fires again, with no cooldown, up to
    three shots out. Holding jump jumps once and doesn't hop again on landing."""
    g = flat_start()
    g.sent.update(range(-50, 50))
    for _ in range(10):
        g.step(action(NONE, shoot=True), render=False)
    assert len(g.bullets) == 1
    for _ in range(3):
        g.step(action(), render=False)
        g.step(action(NONE, shoot=True), render=False)
        assert g.fired
    assert len(g.bullets) == 3  # the fourth press finds three out
    g = flat_start()
    airborne = []
    for _ in range(80):
        g.step(action(NONE, jump=True), render=False)
        airborne.append(not g.on_ground)
    assert airborne[0] and not airborne[-1]
    take_offs = [a and not b for a, b in zip(airborne[1:], airborne[:-1], strict=True)]
    assert sum(take_offs) == 0  # one take-off, the first frame


def test_the_old_rule_held_fire_repeats_after_the_cooldown():
    g = flat_start(config=GunnerConfig(buttons_on_press=False))
    g.sent.update(range(-50, 50))
    g.step(action(NONE, shoot=True), render=False)
    g.step(action(NONE, shoot=True), render=False)
    assert len(g.bullets) == 1
    for _ in range(g.config.shot_cooldown):
        g.step(action(NONE, shoot=True), render=False)
    assert len(g.bullets) == 2


def test_random_keys_tap_the_buttons_and_hold_the_direction():
    keys = random_keys(np.random.default_rng(0), 4000, 6.0)
    move, jump, shoot = keys // 4, (keys // 2) % 2, keys % 2
    for b, (lo, hi) in ((jump, (100, 250)), (shoot, (300, 700))):  # every ~25 / ~9 frames
        presses = np.flatnonzero(np.diff(np.r_[0, b]) == 1)
        assert lo < len(presses) < hi
        assert max(np.sum(b[p:p + 3]) for p in presses) <= 2  # held 1-2 frames
    assert np.mean(move[1:] == move[:-1]) > 0.75  # the direction is held
    assert set(np.unique(keys)) == set(range(12))


def test_falling_in_a_pit_costs_a_life_then_game_over_freezes_the_frame():
    g = GunnerGame(seed=11)
    cols = np.arange(10, 2000)
    pit = int(cols[level(g.seed, cols)["height"] == 0][0])
    g.lives = 1
    g.x, g.y, g.on_ground = pit * 8 + 2, 10.0, False
    for _ in range(g.config.dying_frames + 30):
        frame = g.step(action())
    assert g.done and g.lives == 0
    assert shows_game_over(frame)
    assert np.array_equal(g.step(action(RIGHT, jump=True, shoot=True)), frame)


def test_a_lost_life_respawns_where_you_last_stood():
    g = GunnerGame(seed=11)
    cols = np.arange(10, 2000)
    pit = int(cols[level(g.seed, cols)["height"] == 0][0])
    g.safe = (pit * 8 - 16, float(g.ground_top(pit - 2) - 10))
    g.x, g.y, g.on_ground = pit * 8 + 2, 10.0, False
    for _ in range(40):
        g.step(action(), render=False)
        if g.lives < 3 and not g.dying:
            break
    assert g.lives == 2 and not g.done and g.invulnerable > 0
    assert g.x == pit * 8 - 16


def test_a_ledge_is_one_way():
    for seed in range(100):
        g = GunnerGame(seed=seed)
        cols = [c for c in range(12, 600) if g.ledge_top(c) >= 0 and g.ground_top(c) < NO_GROUND
                and g.ledge_top(c + 1) >= 0 and g.ground_top(c + 1) == g.ground_top(c)]
        if cols:
            break
    c = cols[0]
    g.soldiers, g.enemy_bullets = [], []
    g.sent.update(range(c - 40, c + 40))
    g.turret_hits.update({k: 9 for k in range(c - 40, c + 40)})
    g.x, g.y, g.on_ground, g.vy = c * 8, float(g.ground_top(c) - 10), True, 0.0
    g.step(action(NONE, jump=True), render=False)  # up through it from below ...
    for _ in range(40):
        g.step(action(), render=False)
    assert g.on_ground and g.y == g.ledge_top(c) - 10  # ... and lands on top


def test_clone_is_independent():
    g = flat_start()
    h = g.clone()
    g.step(action(RIGHT), render=False)
    assert h.x != g.x and h.tick == 0


def test_the_bot_runs_shoots_and_survives_a_while():
    lasted, kills = [], []
    for seed in range(8):
        g = GunnerGame(seed=seed)
        bot = Gunner(np.random.default_rng(seed))
        n = 0
        while not g.done and n < 2000:
            g.step(bot.act(g), render=False)
            n += 1
        lasted.append(n)
        kills.append(g.kills)
    assert np.median(lasted) > 300 and np.mean(kills) > 2


def test_clips_have_the_documented_shapes_and_mix():
    clips = list(itertools.islice(clip_stream(0), 60))
    c = clips[0]
    assert c.frames.shape == (33, 64, 96) and c.frames.dtype == np.uint8
    assert c.actions.shape == (32,) and c.actions.dtype == np.int64
    assert all(cl.actions.min() >= 0 and cl.actions.max() < NUM_ACTIONS for cl in clips)
    share = np.mean([cl.random for cl in clips])
    assert 0.3 < share < 0.7
    again = list(itertools.islice(clip_stream(0), 3))
    assert all(np.array_equal(a.frames, b.frames) for a, b in zip(clips, again, strict=False))


def test_the_level_runs_through_zones_of_four_biomes():
    from games.gunner.game import CLASSIC_BIOMES as BIOMES

    cfg = GunnerGame(seed=0).config
    cols = np.arange(0, cfg.zone * 200)
    lv = level(4, cols)
    zones = lv["biome"].reshape(200, cfg.zone)
    assert (zones == zones[:, :1]).all()  # one biome per zone
    assert set(zones[:, 0].tolist()) == set(range(len(BIOMES)))  # all four come up
    desert = lv["biome"] == [b.name for b in BIOMES].index("desert")
    assert lv["height"][desert].max() <= 2  # dunes: flatter ground


def test_each_biome_draws_its_own_ground():
    from games.gunner.game import CLASSIC_BIOMES as BIOMES

    g = GunnerGame(seed=4, theme="classic")
    zones = level(g.seed, np.arange(0, g.config.zone * 60))["biome"][:: g.config.zone]
    seen = set()
    for i, b in enumerate(BIOMES):
        z = int(np.flatnonzero(zones == i)[1])
        h = g.clone()
        h.soldiers, h._frame = [], None
        h.x = z * g.config.zone * 8 + 200
        frame = h.render()
        assert (frame[:, 48] == b.sky).any()
        seen.add(frame[-8:, :].tobytes())
    assert len(seen) == len(BIOMES)


def test_clips_show_every_state_of_the_hud():
    """The bot alone never passes ~22 kills; the tally's second row starts at 24."""
    from games.gunner.rollout import random_hud

    rng = np.random.default_rng(0)
    games = [GunnerGame(seed=i, theme="classic") for i in range(200)]
    for g in games:
        random_hud(g, rng)
    kills = np.array([g.kills for g in games])
    assert (kills >= 24).mean() > 0.15 and kills.max() >= 48
    assert {g.lives for g in games} == {1, 2, 3}
    frame = games[int(np.argmax(kills))].render()
    assert (frame[4, 70:94] == 14).sum() == 12  # the second row of the tally, drawn


def test_every_world_has_its_own_look_and_physics_from_its_seed():
    from games.gunner.theme import gunner_theme

    a, b = GunnerGame(seed=5), GunnerGame(seed=5)
    assert np.array_equal(a.render(), b.render())  # the same seed, the same world
    frames = {GunnerGame(seed=s).render().tobytes() for s in range(30)}
    assert len(frames) == 30
    physics = {round(gunner_theme(s).physics.get("gravity", 0), 3) for s in range(30)}
    assert len(physics) > 10
    for s in range(30):  # every world can clear two tiles
        t = gunner_theme(s)
        g = t.physics.get("gravity", 0.35)
        v = t.physics.get("jump_speed", 3.9)
        assert v * v / (2 * g) >= 18


def test_the_cast_stands_out_in_every_zone():
    from games.theme import distinct

    for s in range(60):
        t = GunnerGame(seed=s).theme
        if t.name == "classic":
            continue
        for look in t.looks:
            for who in ("hero", "enemy", "shot", "enemy_shot"):
                assert distinct(t.colours[who], look.sky, 50), (s, look.name, who)


def test_classic_keeps_the_hand_made_look():
    g = GunnerGame(seed=3, theme="classic")
    assert g.theme.name == "classic" and len(g.theme.looks) == 4


def test_clip_keys_change_once_per_tubelet():
    """actions[0] alone, then (actions[2k - 1], actions[2k]) equal: the two actions a
    model adds up for one tubelet are always the same key."""
    for clip in itertools.islice(clip_stream(5, clip_len=32, look="classic"), 40):
        a = clip.actions
        assert all(a[2 * k - 1] == a[2 * k] for k in range(1, 16))


def test_replaying_a_clips_keys_gives_its_frames():
    """The keys recorded are the keys played, for the bot and random keys alike."""
    import games.gunner.rollout as R

    checks, original = [], R.record

    def record(game, *args, **kw):
        twin = game.clone()
        twin.jump_held = twin.shoot_held = False  # recording clears them too
        clip = original(game, *args, **kw)
        replay = np.stack([twin.render()] + [twin.step(int(a)) for a in clip.actions])
        checks.append((clip.random, np.array_equal(replay, clip.frames)))
        return clip

    R.record = record
    try:
        list(itertools.islice(R.clip_stream(3, random_keys=0.5, look="classic"), 30))
    finally:
        R.record = original
    assert all(ok for _, ok in checks) and {r for r, _ in checks} == {True, False}


def test_a_one_biome_world_is_that_biome_everywhere_with_the_classic_cast():
    from games.gunner.theme import classic_theme

    g = GunnerGame(seed=4, theme="jungle")
    assert [lk.name for lk in g.theme.looks] == ["jungle"]
    assert set(level(g.seed, np.arange(-500, 500), g.config, g._table)["biome"]) == {0}
    assert g.theme.cast.hero == classic_theme().cast.hero and g.config == GunnerConfig()
    with pytest.raises(ValueError):
        GunnerGame(seed=0, theme="moon")


def test_styles_change_only_the_drawing():
    """One art style a level, no zones; the jungle's physics and level mix in every one."""
    from games.gunner.theme import classic_theme, style_theme

    jungle = classic_theme(only=("jungle",))
    frames, names = set(), set()
    for s in range(40):
        t = style_theme(s)
        names.add(t.name)
        assert len(t.looks) == 1 and t.physics == {}
        assert t.looks[0].params == jungle.looks[0].params
        g = GunnerGame(seed=s, theme="styles")
        assert g.config == GunnerConfig()
        assert set(level(g.seed, np.arange(0, 400), g.config, g._table)["biome"]) == {0}
        frames.add(g.render().tobytes())
    assert len(frames) == 40 and 1 <= sum(n == "jungle" for n in names) <= 10


def test_held_out_styles_never_come_up_unless_asked_for():
    from games import theme as K
    from games.gunner.theme import style_theme

    seen = {K.roles(np.random.default_rng(s))["style"] for s in range(600)}
    assert seen == set(K.STYLES) and not seen & set(K.HELDOUT_STYLES)
    frames = {GunnerGame(seed=s, theme="styles-heldout").render().tobytes() for s in range(20)}
    assert len(frames) == 20 and all(style_theme(s, held_out=True).name.startswith("style")
                                     for s in range(20))
    g = GunnerGame(seed=3, theme="styles-heldout")
    assert g.config == GunnerConfig() and len(g.theme.looks) == 1


def test_a_reference_clip_starts_with_another_moment_of_its_game_twice():
    from games.gunner.rollout import NULL, reference_frame

    clip = next(clip_stream(seed=3, clip_len=33, look="styles", reference=True))
    assert clip.frames.shape == (34, 64, 96) and clip.actions.shape == (33,)
    assert np.array_equal(clip.frames[0], clip.frames[1])
    assert list(clip.actions[:2]) == [NULL, NULL] and clip.actions[2:].max() < NULL
    again = next(clip_stream(seed=3, clip_len=33, look="styles", reference=True))
    assert np.array_equal(clip.frames, again.frames)  # deterministic from the seed
    # Taking one leaves the game where it was.
    game = GunnerGame(seed=5, theme="styles")
    for _ in range(40):
        game.step(action(RIGHT))
    before = (game.x, game.tick, game.render().copy())
    reference_frame(game, np.random.default_rng(0), 300)
    assert (game.x, game.tick) == before[:2] and np.array_equal(game.render(), before[2])


def test_a_sprite_sheet_reference_changes_only_the_reference():
    """reference="sheet" puts the world's sprite sheet in front of the very clips a
    reference frame would have, so runs with either see the same clips and validate
    on the same set."""
    from itertools import islice

    for look in ("styles", "random"):
        frames = list(islice(clip_stream(seed=4, look=look, reference=True), 6))
        sheets = list(islice(clip_stream(seed=4, look=look, reference="sheet"), 6))
        for f, s in zip(frames, sheets, strict=True):
            assert np.array_equal(f.frames[2:], s.frames[2:])
            assert np.array_equal(f.actions, s.actions) and f.map_seed == s.map_seed
            assert np.array_equal(s.frames[0], s.frames[1])
            assert not np.array_equal(f.frames[0], s.frames[0])


def test_the_sprite_sheet_shows_every_sprite_in_fixed_cells():
    from games.gunner.sheet import CAST_ROWS, sprite_sheet
    from games.palette import TRANSPARENT

    for theme in ("styles", "random", "classic"):
        for seed in range(8):
            game = GunnerGame(seed=seed, theme=theme)
            before = game.render().copy()
            sheet = sprite_sheet(game)
            assert sheet.shape == (64, 96) and sheet.dtype == np.uint8 and sheet.max() < 16
            assert np.array_equal(game.render(), before)  # the game is untouched
            assert np.array_equal(sheet, sprite_sheet(GunnerGame(seed=seed, theme=theme)))
            # The hero standing, facing right, in the first cell, on its bottom row.
            hero = game._art.hero[("stand", 1)]
            h, w = hero.shape
            cell = sheet[CAST_ROWS - h : CAST_ROWS, (8 - w) // 2 : (8 - w) // 2 + w]
            on = hero != TRANSPARENT
            assert np.array_equal(cell[on], hero[on])
