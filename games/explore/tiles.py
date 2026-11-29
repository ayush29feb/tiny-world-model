"""Tiles and the explorer, as colour sprites (see games/palette.py for the letters).

Every tile is 8 x 8 and fills its square; the explorer is 8 x 8 with '_' for
transparent, so it stands on whatever ground is under it. Letters used here:
g/G grass, s/S sand, w/f/d water, F forest, t trunk and hair, r/R rock, k ink,
x red, y yellow, n navy, W white.
"""

from games.palette import color_sprite

GRASS = color_sprite("""
gggggggg
ggGggggg
gggggggg
gggggGgg
gggggggg
gGgggggg
ggggggGg
gggggggg
""")

FLOWERS = color_sprite("""
gggggggg
ggyggggg
gyxygggg
ggyggggg
gggggWgg
ggggWyWg
gggggWgg
gggggggg
""")

SAND = color_sprite("""
ssssssss
ssSsssss
ssssssSs
ssssssss
sSssssss
sssssSss
ssssssss
ssSsssSs
""")

WATER = color_sprite("""
wwwwwwww
wffwwwww
wwwfwwww
wwwwwwww
wwwwwwww
wwwwwffw
wwwwwwwf
dwwwwwww
""")

TREE = color_sprite("""
ggFFFFgg
gFFGFFFg
FFGGFFFF
FFFFFGFF
gFFFFFFg
ggFFFFgg
gggttggg
ggGttGgg
""")

ROCK = color_sprite("""
gggggggg
gggrrrgg
ggrRRrrg
grRRrrrr
grrrrrrr
grrrrrrk
ggkkkkkg
gggggggg
""")

# The explorer: brown hair, a face that shows which way they look, a red shirt
# that stands out on every kind of ground. A key pressed against a wall changes only
# the facing, so the facing has to read at a glance.
EXPLORER = {
    "down": color_sprite("""
__tttt__
_tttttt_
_skssks_
_ssssss_
_xxxxxx_
sxxxxxxs
_nnnnnn_
_nn__nn_
"""),
    "up": color_sprite("""
__tttt__
_tttttt_
_tttttt_
_tttttt_
_xxxxxx_
sxxxxxxs
_nnnnnn_
_nn__nn_
"""),
    "right": color_sprite("""
__tttt__
_tttttt_
_ttssks_
_tsssss_
__xxxx__
__xxxxs_
__nnnn__
__nn_nn_
"""),
    "left": color_sprite("""
__tttt__
_tttttt_
_skssst_
_ssssst_
__xxxx__
_sxxxx__
__nnnn__
_nn_nn__
"""),
}

# Treasure, drawn over the ground. Gold is common, diamonds are rare; both
# disappear for good once you step on them.
GOLD = color_sprite("""
________
________
__yyy___
_yWyyy__
_yyyyyS_
__ySyS__
________
________
""")

DIAMOND = color_sprite("""
________
__wfff__
_wfWffw_
wwffffww
_wwffww_
__wwww__
___ww___
________
""")
