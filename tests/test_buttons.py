"""Per-button action embeddings (DiTConfig.buttons)."""

import pytest
import torch

from tiny_world_model.dit import DiT, DiTConfig


def test_button_layouts_match_each_games_own_key_encoding():
    from games import controller as C
    from games.dino.game import Action as DinoAction
    from games.explore.game import Action as ExploreAction
    from games.gunner.game import LEFT, RIGHT, parts
    from tiny_world_model.dit import BUTTON_LAYOUTS

    gunner = BUTTON_LAYOUTS["gunner"][1]
    for a in range(12):
        move, jump, fire = parts(a)
        want = {n for n, on in (("left", move == LEFT), ("right", move == RIGHT),
                                ("jump", jump), ("fire", fire)) if on}
        assert set(gunner[a]) == want
    pad = {1: "up", 2: "down", 3: "left", 4: "right"}
    for k in range(C.NUM_KEYS):
        d, a, b = C.parts(k)
        want = ({pad[d]} if d else set()) | ({"A"} if a else set()) | ({"B"} if b else set())
        assert set(BUTTON_LAYOUTS["controller"][1][k]) == want
    for act in ExploreAction:
        assert BUTTON_LAYOUTS["explore"][1][act] == (() if act == 0 else (act.name.lower(),))
    for act in DinoAction:
        assert BUTTON_LAYOUTS["dino"][1][act] == (() if act == 0 else (act.name.lower(),))


def test_buttons_add_up_and_nothing_pressed_is_not_the_null_action():
    torch.manual_seed(0)
    model = DiT(DiTConfig(frames=4, dim=32, depth=1, heads=2, actions=12, buttons="gunner"))
    v = model.action_embed(torch.arange(13))  # 12 key combinations, then the null
    noop, fire, jump, right, rjs, null = v[0], v[1], v[2], v[8], v[11], v[12]
    torch.testing.assert_close(rjs - noop, (right - noop) + (jump - noop) + (fire - noop))
    assert not torch.allclose(noop, null)
    assert model.action_embed.weight.shape == (4 + 2, 32)  # 4 buttons, known, null


def test_a_layout_must_fit_the_models_actions():
    with pytest.raises(ValueError, match="12 actions"):
        DiT(DiTConfig(frames=4, dim=32, depth=1, heads=2, actions=5, buttons="gunner"))
