"""The run-and-gun's sprites, as colour letter art (letters in games/palette.py).

Everything faces right; the engine mirrors a sprite to face left. '_' is
transparent. Tiles are 8 x 8 like the explorer's, people 8 x 10.
"""

from __future__ import annotations

import numpy as np

from games.palette import color_sprite


def _stack(*parts: str) -> np.ndarray:
    """One sprite from letter art given in pieces, top to bottom."""
    return color_sprite("\n".join(part.strip("\n") for part in parts))

# --- the player: red bandana, red shirt, light-blue trousers, a grey rifle --------

_HEAD = """
__ttt___
_xxxxx__
__sss___
__ssk___
_xxxxRRR
_xxxx___
__ww____
"""

PLAYER_STAND = _stack(_HEAD, """
_ww_w___
_w__w___
kk__kk__
""")
PLAYER_RUN = (
    _stack(_HEAD, """
__w_w___
_w___w__
k_____k_
"""),
    _stack(_HEAD, """
__ww____
__ww____
__kk____
"""),
)
PLAYER_JUMP = color_sprite("""
__ttt___
_xxxxx__
__sss___
__ssk___
_xxxxRRR
_xxxx___
_wwww___
_w__w___
_k__k___
________
""")

# --- the enemies ----------------------------------------------------------------

_SOLDIER_HEAD = """
___rrr__
__rrrrr_
___ssk__
___sss__
_RRGGGG_
__GGGG__
__tttt__
"""
SOLDIER_RUN = (
    _stack(_SOLDIER_HEAD, """
__t__t__
_t____t_
kk____kk
"""),
    _stack(_SOLDIER_HEAD, """
___tt___
___tt___
___kk___
"""),
)

# A bunker with a barrel on the left; mirrored to aim right. Its lamp is red when
# whole, yellow once hit.
_BUNKER = """
__RRRR__
_RrrrrR_
kkkr{}rr_
_rrrrrr_
rrrrrrrr
rRrrrRrr
rrrrrrrr
kkkkkkkk
"""
TURRET = color_sprite(_BUNKER.format("x"))
TURRET_HIT = color_sprite(_BUNKER.format("y"))
RUBBLE = color_sprite("""
________
________
________
________
__k__r__
_rkr_kr_
rrkrrkrr
kkkkkkkk
""")

# --- shots and blasts -----------------------------------------------------------

BULLET = color_sprite("yyW")  # the player's, 3 x 1
ENEMY_BULLET = color_sprite("""
xW
Wx
""")
BLAST = (
    color_sprite("""
___y____
_y_yy_y_
__yWWy__
_yWWWWy_
yyWWWxy_
__yxxy__
_y_yy_y_
____y___
"""),
    color_sprite("""
________
___x____
__xyy___
_xyWyx__
__yyx___
___x____
________
________
"""),
)

# --- the level -----------------------------------------------------------------

GROUND_TOP = color_sprite("""
gGgggGgg
GgGgGgGG
tGttGttG
ttStttSt
tttttttt
tSttSttt
tttttttt
ttStttSt
""")
GROUND = color_sprite("""
tttttttt
ttSttttS
tttttttt
tttStttt
tttttttt
tStttStt
tttttttt
ttttSttt
""")
LEDGE = color_sprite("""
RRRRRRRR
rrrrrrrr
rkrrrkrr
_k___k__
""")
BUSH = color_sprite("""
__FF____
_FFFF_F_
FFGFFFFF
FFFFGFFF
""")
WATER_TOP = color_sprite("""
fwwwfwww
wwdwwwdw
""")

LIFE = color_sprite("""
yyy
yxy
yyy
_y_
""")


def mirrored(sprite: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(sprite[:, ::-1])


# --- biomes: each has its own ground, ledges, decoration and pits ----------------

SAND_TOP = color_sprite("""
ssssSsss
sSssssss
ssssssSs
sssSssss
Ssssssss
sssssSss
ssSsssss
sssssssS
""")
SAND_BODY = color_sprite("""
SsSSSSsS
SSSsSSSS
SSSSSSsS
sSSSSSSS
SSSSsSSS
SSsSSSSS
SSSSSSSs
SsSSSsSS
""")
PLANK = color_sprite("""
tttttttt
SStSStSS
tttttttt
_t____t_
""")
CACTUS = color_sprite("""
___G____
___G__G_
G__G__G_
G__GGGG_
GGGG____
___G____
___G____
___G____
""")

SNOW_TOP = color_sprite("""
WWWWWWWW
WfWWWfWW
fWfffWff
rRrrRrrR
rrrrrrrr
rRrrrRrr
rrrrrrrr
rrRrrrrR
""")
SNOW_BODY = color_sprite("""
rrrrrrrr
rRrrrRrr
rrrrrrrr
rrrRrrrR
rrrrrrrr
RrrrrRrr
rrrrrrrr
rrRrrrrr
""")
ICE = color_sprite("""
ffffffff
wwfwwwfw
wwwwwwww
_w____w_
""")
PINE = color_sprite("""
___W____
__FWF___
__FFF___
_WFFFW__
_FFFFF__
WFFFFFW_
___t____
___t____
""")

STONE_TOP = color_sprite("""
RRRRRRRR
RrrrkRrr
RrrrkRrr
kkkkkkkk
rrkRrrrr
rrkRrrrr
kkkkkkkk
RrrrkRrr
""")
STONE_BODY = color_sprite("""
rrkRrrrr
rrkRrrrr
kkkkkkkk
RrrrkRrr
RrrrkRrr
kkkkkkkk
rrkRrrrr
rrkRrrrr
""")
STONE_LEDGE = color_sprite("""
RRRRRRRR
rrkrrrkr
kkkkkkkk
_k____k_
""")
TORCH = color_sprite("""
___y____
__yxy___
__xxx___
___t____
___t____
___t____
""")

ICY_WATER = color_sprite("""
fffwffff
wwwwwfww
""")
FIRE = color_sprite("""
xyxxxyxx
yxxyxxxy
""")
CHASM = color_sprite("""
SkSkkSkS
kkkkkkkk
""")
