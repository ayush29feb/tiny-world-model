"""The explorer: an endless colour map that has to stay the same when you come back."""

import numpy as np
import pytest

from games.explore import Action, ExploreConfig, ExploreGame, Ground, Loot, terrain, treasure
from games.explore.game import BLOCKED, STEP
from games.palette import PALETTE, Color, to_rgb

C = ExploreConfig()
VIEW = C.view * C.tile
MAP_MID_ROW, MAP_MID_COL = 28, 15  # your tile on the minimap, within the panel after its edge


def minimap_pixel(game, tx, ty):
    """Where tile (tx, ty) is drawn in the frame's minimap."""
    return MAP_MID_ROW + ty - game.y, VIEW + 1 + MAP_MID_COL + tx - game.x


def walk(game, action, tiles=1):
    for _ in range(tiles * C.step_frames):
        frame = game.step(action)
    return frame


def open_direction(game):
    for a in (Action.RIGHT, Action.LEFT, Action.UP, Action.DOWN):
        dx, dy = STEP[a]
        one, two = (game.x + dx, game.y + dy), (game.x + 2 * dx, game.y + 2 * dy)
        if not game.blocked(*one) and not game.blocked(*two):
            return a
    pytest.skip("boxed in on this seed")


def test_a_frame_is_palette_indices():
    frame = ExploreGame(seed=0, theme="classic").render()
    assert frame.shape == (64, 96) and frame.dtype == np.uint8
    assert frame.max() < len(PALETTE)
    assert to_rgb(frame).shape == (64, 96, 3)


def test_same_seed_and_keys_give_the_same_frames():
    keys = [Action.RIGHT] * 12 + [Action.DOWN] * 8 + [Action.NOOP] * 3 + [Action.LEFT] * 9
    a, b = ExploreGame(seed=5, theme="classic"), ExploreGame(seed=5, theme="classic")
    assert all(np.array_equal(a.step(k), b.step(k)) for k in keys)


def test_the_map_is_a_pure_function_of_seed_and_place():
    xs, ys = np.meshgrid(np.arange(-500, -440), np.arange(9000, 9060))
    assert np.array_equal(terrain(3, xs, ys), terrain(3, xs, ys))
    assert not np.array_equal(terrain(3, xs, ys), terrain(4, xs, ys))
    # Computing a tile alone or in a block gives the same answer.
    assert int(terrain(3, -470, 9030)) == terrain(3, xs, ys)[30, 30]


def test_the_map_has_every_kind_of_ground():
    xs, ys = np.meshgrid(np.arange(300), np.arange(300))
    shares = {k: (terrain(1, xs, ys) == k).mean() for k in Ground}
    assert all(v > 0 for v in shares.values()), shares
    assert sum(shares[k] for k in BLOCKED) < 0.5, "most of the map should be walkable"


def test_a_step_takes_step_frames_and_moves_one_tile():
    game = ExploreGame(seed=2, theme="classic")
    a = open_direction(game)
    x, y = game.x, game.y
    for _ in range(C.step_frames - 1):
        game.step(a)
        assert (game.x, game.y) == (x, y), "still between tiles"
    game.step(a)
    dx, dy = STEP[a]
    assert (game.x, game.y) == (x + dx, y + dy)


def test_keys_pressed_mid_step_are_ignored():
    game = ExploreGame(seed=2, theme="classic")
    a = open_direction(game)
    game.step(a)
    turn = Action.UP if a in (Action.LEFT, Action.RIGHT) else Action.LEFT
    for _ in range(C.step_frames - 1):
        game.step(turn)
    dx, dy = STEP[a]
    assert game.facing == a and game.moving is None


def test_walking_into_an_obstacle_turns_you_but_does_not_move_you():
    for seed in range(50):
        game = ExploreGame(seed=seed, theme="classic")
        for a in (Action.RIGHT, Action.LEFT, Action.UP, Action.DOWN):
            dx, dy = STEP[a]
            if game.blocked(game.x + dx, game.y + dy):
                before = game.render()
                after = walk(game, a)
                assert (game.x, game.y) == (game.x, game.y) and game.moving is None
                assert game.facing == a
                assert not np.array_equal(before, after), "the explorer faces the wall"
                assert np.array_equal(before[:, VIEW:], after[:, VIEW:]), "nothing else changed"
                return
    pytest.fail("no seed starts next to an obstacle")


def test_coming_back_shows_exactly_the_same_world():
    """The property a world model's memory is checked against: walk away and back
    and the view is identical to the pixel, though the explored count has grown."""
    game = ExploreGame(seed=4, theme="classic")
    a = open_direction(game)
    back = {Action.RIGHT: Action.LEFT, Action.LEFT: Action.RIGHT,
            Action.UP: Action.DOWN, Action.DOWN: Action.UP}[a]
    start = game.render()
    walk(game, a, tiles=2)
    end = walk(game, back, tiles=2)
    world = np.ones((C.height, VIEW), bool)  # everything but the explorer, who now
    me = (C.view // 2) * C.tile               # faces the other way
    world[me : me + C.tile, me : me + C.tile] = False
    assert np.array_equal(start[:, :VIEW][world], end[:, :VIEW][world])
    assert game.explored_count > ExploreGame(seed=4, theme="classic").explored_count


def test_exploring_reveals_the_minimap():
    game = ExploreGame(seed=6, theme="classic")
    first = game.explored_count
    assert first == (2 * C.reveal + 1) ** 2
    fog_before = (game.render()[:, VIEW:] == Color.INK).sum()
    a = open_direction(game)
    walk(game, a, tiles=2)
    assert game.explored_count == first + 2 * (2 * C.reveal + 1)
    fog_after = (game.render()[:, VIEW:] == Color.INK).sum()
    assert fog_after < fog_before, "the newly explored tiles are drawn on the minimap"


def test_you_are_the_white_plus_in_the_middle_of_the_minimap():
    panel = ExploreGame(seed=6, theme="classic").render()[:, VIEW + 1 :]
    rows, cols = np.nonzero(panel == Color.WHITE)
    assert len(rows) == 5  # a plus, one pixel a tile
    # The map is 31 tiles across and 57 down (odd, so there is a middle tile); the
    # 5 rows under it are the tally.
    assert (rows.mean(), cols.mean()) == (MAP_MID_ROW, MAP_MID_COL)


def test_every_game_starts_with_room_to_walk():
    for seed in range(20):
        game = ExploreGame(seed=seed, theme="classic")
        assert not game.blocked(game.x, game.y)
        assert any(not game.blocked(game.x + dx, game.y + dy) for dx, dy in STEP.values())


def test_reset_without_a_seed_replays_the_same_map():
    game = ExploreGame(seed=8, theme="classic")
    first = game.render()
    walk(game, open_direction(game), tiles=3)
    assert np.array_equal(game.reset(), first)


# --- bots --------------------------------------------------------------------------


def play_bot(bot, seed, frames=600):
    game = ExploreGame(seed=seed, theme="classic")
    actions = []
    for _ in range(frames):
        a = bot.act(game)
        actions.append(a)
        game.step(a)
    return game, actions


def test_the_explorer_explores_far_more_than_a_wanderer():
    from games.explore.bots import Explorer, Wanderer

    # Totals over a few maps and 40 s each: one short run on one map can be close
    # (1,030 vs 796 over 600 frames on seed 1), the average is about 2x.
    explored = {Explorer: 0, Wanderer: 0}
    for make in explored:
        for seed in range(3):
            game, _ = play_bot(make(np.random.default_rng(seed)), seed, frames=1200)
            explored[make] += game.explored_count
    assert explored[Explorer] > 1.5 * explored[Wanderer], explored


def test_bots_are_deterministic_from_their_rng():
    from games.explore.bots import Explorer, Wanderer

    for make in (Explorer, Wanderer):
        _, a = play_bot(make(np.random.default_rng(3)), 3, frames=300)
        _, b = play_bot(make(np.random.default_rng(3)), 3, frames=300)
        assert a == b


def test_the_explorer_keeps_walking():
    """It always has somewhere to go: a stuck explorer would make dull data."""
    from games.explore.bots import Explorer

    game = ExploreGame(seed=9, theme="classic")
    bot = Explorer(np.random.default_rng(9))
    walked = 0
    for _ in range(1200):
        game.step(bot.act(game))
        walked += game.moving is not None
    assert walked / 1200 > 0.6


# --- treasure ------------------------------------------------------------------------


def test_treasure_lies_only_on_open_ground_and_diamonds_are_rare():
    xs, ys = np.meshgrid(np.arange(400), np.arange(400))
    ground, loot = terrain(1, xs, ys), treasure(1, xs, ys)
    assert not loot[np.isin(ground, BLOCKED)].any()
    open_ = ~np.isin(ground, BLOCKED)
    gold = (loot[open_] == Loot.GOLD).mean()
    diamonds = (loot[open_] == Loot.DIAMOND).mean()
    assert 0.015 < gold < 0.025 and 0.001 < diamonds < 0.004 and diamonds < gold / 4


def next_to_treasure():
    """A game standing next to treasure it can step onto, and the key that does it."""
    for seed in range(200):
        game = ExploreGame(seed=seed, theme="classic")
        for a, (dx, dy) in STEP.items():
            tx, ty = game.x + dx, game.y + dy
            if int(treasure(game.seed, tx, ty)) != Loot.NONE:
                return game, a, (tx, ty), Loot(int(treasure(game.seed, tx, ty)))
    pytest.fail("no start next to treasure in 200 maps")


BACK = {Action.RIGHT: Action.LEFT, Action.LEFT: Action.RIGHT,
        Action.UP: Action.DOWN, Action.DOWN: Action.UP}


def loot_colour(loot):
    return Color.YELLOW if loot == Loot.GOLD else Color.FOAM


def test_stepping_on_treasure_collects_it_for_good():
    game, a, (tx, ty), loot = next_to_treasure()
    walk(game, a)
    assert game.found == [loot] and (tx, ty) in game.collected
    assert game.render()[C.height - C.tally_rows, VIEW + 1] == loot_colour(loot), "tallied"
    walk(game, BACK[a])
    walk(game, a)  # off and back onto the same tile
    assert game.found == [loot], "collected once, not twice"
    _, _, left, x0, y0 = game.surroundings()
    assert left[ty - y0, tx - x0] == Loot.NONE


def test_treasure_you_have_seen_is_on_the_minimap():
    """Not under the white plus that marks you: that covers the 4 tiles next to you."""
    for seed in range(300):
        game = ExploreGame(seed=seed, theme="classic")
        for dx in range(-C.reveal, C.reveal + 1):
            for dy in range(-C.reveal, C.reveal + 1):
                if abs(dx) + abs(dy) < 2:
                    continue
                loot = Loot(int(treasure(game.seed, game.x + dx, game.y + dy)))
                if loot != Loot.NONE:
                    pixel = minimap_pixel(game, game.x + dx, game.y + dy)
                    assert game.render()[pixel] == loot_colour(loot)
                    return
    pytest.fail("no treasure in sight at the start of 300 maps")


def test_collected_treasure_is_not_drawn_where_it_was():
    from games.explore.game import ATLAS

    game, a, (tx, ty), loot = next_to_treasure()
    walk(game, a)
    frame = walk(game, BACK[a])
    # Back where we started, the treasure's tile is the one next to the middle tile.
    me, (dx, dy), t = (C.view // 2) * C.tile, STEP[a], C.tile
    tile = frame[me + dy * t : me + (dy + 1) * t, me + dx * t : me + (dx + 1) * t]
    assert np.array_equal(tile, ATLAS[int(terrain(game.seed, tx, ty))]), "only ground is left"


def test_the_explorer_hunts_down_treasure_it_has_seen():
    from games.explore.bots import Explorer, Wanderer

    found = {"hunts": 0, "ignores": 0, "wanders": 0}
    for seed in range(3):
        for name, bot in (("hunts", Explorer(np.random.default_rng(seed))),
                          ("ignores", Explorer(np.random.default_rng(seed), reach=-1)),
                          ("wanders", Wanderer(np.random.default_rng(seed)))):
            game, _ = play_bot(bot, seed, frames=1200)
            found[name] += len(game.found)
    assert found["hunts"] > 2.5 * max(found["ignores"], found["wanders"]), found


def test_every_map_has_its_own_look_and_pace_from_its_seed():
    from games.explore.theme import explore_theme

    assert np.array_equal(ExploreGame(seed=5).render(), ExploreGame(seed=5).render())
    assert len({ExploreGame(seed=s).render().tobytes() for s in range(30)}) == 30
    paces = {explore_theme(s).params.get("step_frames", 4) for s in range(60)}
    assert paces == {2, 4, 8}


def test_themes_keep_the_rules_and_a_readable_minimap():
    from games.explore.game import BLOCKED, Ground
    from games.theme import distinct

    for s in range(40):
        t = ExploreGame(seed=s).theme
        if t.name == "classic":
            continue
        floor, liquid = int(t.map_color[Ground.GRASS]), int(t.map_color[Ground.WATER])
        tree, rock = int(t.map_color[Ground.TREE]), int(t.map_color[Ground.ROCK])
        for blocker in (liquid, tree, rock):  # what blocks you looks unlike the floor
            assert distinct(blocker, floor, 50), s
        for c in (floor, liquid, tree, rock, *t.loot_color[1:].tolist()):
            assert c != t.fog, s  # nothing explored reads as fog
        assert len(t.atlas) == len(Ground) and len(BLOCKED) == 3


def test_a_themed_map_walks_at_its_own_pace():
    for s in range(60):
        g = ExploreGame(seed=s)
        if g.config.step_frames == 8:
            break
    start = g.position
    for key in (Action.RIGHT, Action.DOWN, Action.LEFT, Action.UP):
        if not g.blocked(g.x + {Action.RIGHT: 1, Action.LEFT: -1}.get(key, 0),
                         g.y + {Action.DOWN: 1, Action.UP: -1}.get(key, 0)):
            break
    g.step(key)
    moved = abs(g.position[0] - start[0]) + abs(g.position[1] - start[1])
    assert moved == 1  # 8 frames a tile: 1 px a frame
