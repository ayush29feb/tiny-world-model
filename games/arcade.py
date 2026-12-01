"""What every controller game shares: lives, a tally, respawns, GAME OVER, a theme.

A game here takes controller keys directly (games/controller.py: d-pad, A, B -- 20
keys), so the same press is the same action in every game and nothing translates.
`ArcadeGame` is the common base: a 64 x 96 frame of palette indices; a world drawn
from the seed (`make_theme`); lives as icons in one top corner and a tally of
points (kills, gates, lanes) as pixels in the other; losing a life plays a short
blast, then you come back blinking; at zero lives the frame shows GAME OVER and
freezes. Subclasses supply `_update(key)` (the rules) and `_draw(frame)` (the scene).

Rules every game here keeps (as dino's and the explorer's do): headless, pure numpy,
deterministic from the seed, everything that matters drawn in the frame, and
`step(key, render=False)` to skip frames cheaply.

**Buttons act on the press** (as the run-and-gun's do, FINDINGS 37): a shot, a jump, a
flap or a turn happens on the frame its button goes down (`pressed`, against
`last_key`), and holding it does nothing more. There are no hidden cooldowns: what
limits firing is what's on screen (how many shots are out). So whether a key does
anything follows from the frame and the key before it, both of which a model sees.
Held buttons that steer continuously -- the d-pad walking, thrust, a dive, strafing --
still act every frame they are held.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np

from games import bitmap
from games import controller as C
from games.palette import Color, stamp

H, W = 64, 96
LOOKS = ("classic", "random")
CLASSIC_SHARE = 0.1  # of random worlds that get the classic look, as in the older games


def draw_game_over(frame: np.ndarray) -> None:
    """The GAME OVER banner every colour game uses: white text in a dark box."""
    text = np.zeros(frame.shape, bool)
    w = bitmap.text_width("GAME OVER", 2)
    frame[22:38, (W - w) // 2 - 3 : (W + w) // 2 + 3] = Color.INK
    bitmap.draw_text(text, "GAME OVER", (W - w) // 2, 25, scale=2)
    frame[text] = Color.WHITE


def shows_game_over(frame: np.ndarray) -> bool:
    """True if a frame shows the GAME OVER banner (read off pixels, for model frames)."""
    box = frame[22:38, 12:84]
    return (box == Color.INK).mean() > 0.6 and (box == Color.WHITE).sum() > 60


class ArcadeGame:
    """Base for controller games. See the module docstring."""

    name = "arcade"
    lives_start = 3
    dying_frames = 16
    invulnerable_frames = 45

    def __init__(self, seed: int | None = None, look: str = "random") -> None:
        if look not in LOOKS:
            raise ValueError(f"look must be one of {LOOKS}, got {look!r}")
        self.look = look
        self.reset(seed)

    # --- to fill in ----------------------------------------------------------------

    def make_theme(self, rng: np.random.Generator):
        """The world's look and parameters, from an rng seeded by the game's seed."""
        raise NotImplementedError

    def classic_theme(self):
        """The game's default look: hand-picked colours and middling numbers, the same
        in every world (the layout still comes from the seed)."""
        raise NotImplementedError

    def _start(self) -> None:
        """Set up the world's state (after the theme exists)."""
        raise NotImplementedError

    def _update(self, key: int) -> None:
        """One frame of rules while alive; call `self.die()` to lose a life."""
        raise NotImplementedError

    def _respawn(self) -> None:
        """Put the player back after a lost life."""
        raise NotImplementedError

    def _draw(self, frame: np.ndarray) -> None:
        """Draw the scene (the HUD and banner are added after)."""
        raise NotImplementedError

    def _world_tick(self) -> None:
        """What moves even while you're dying (enemies, traffic); optional."""

    # --- shared --------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None or not hasattr(self, "seed"):
            self.seed = int(np.random.default_rng(seed).integers(2**31))
            rng = np.random.default_rng([self.seed, 17])
            classic = self.look == "classic" or rng.random() < CLASSIC_SHARE
            self.theme = self.classic_theme() if classic else self.make_theme(rng)
        self.rng = np.random.default_rng(self.seed)
        self.tick = 0
        self.done = False
        self.lives = self.lives_start
        self.tally = 0
        self.dying = 0
        self.invulnerable = 0
        self.blasts: list[list[int]] = []  # [x, y, frames left], screen coordinates
        self._frame = None
        self.last_key = C.key()  # what was held last frame: a press is a change from it
        self._start()
        return self.render()

    def clone(self) -> ArcadeGame:
        """An independent copy; the theme (read-only) is shared."""
        return copy.deepcopy(self, {id(self.theme): self.theme})

    def pressed(self, key: int, held: Callable[[int, bool, bool], bool]) -> bool:
        """True on the frame `held(dpad, a, b)` becomes true: a button (or a d-pad
        direction acting as one) going down. Holding it is not a new press."""
        return held(*C.parts(key)) and not held(*C.parts(self.last_key))

    def release_buttons(self) -> None:
        """Forget what was held, so the next key held counts as a press. Recording a
        clip does this: the model never saw the keys of the unrecorded lead-in."""
        self.last_key = C.key()

    def die(self, x: int, y: int) -> None:
        if self.dying or self.invulnerable:
            return
        self.blasts.append([x, y, self.dying_frames])
        self.dying = self.dying_frames
        self.lives -= 1

    def step(self, key: int, render: bool = True) -> np.ndarray | None:
        """Advance one frame with controller key `key` (0..19). Frozen after GAME OVER."""
        if not 0 <= int(key) < C.NUM_KEYS:
            raise ValueError(f"key must be a controller key 0..{C.NUM_KEYS - 1}, got {key}")
        if self.done:
            return self.render() if render else None
        self.tick += 1
        self._frame = None
        if self.dying:
            self.dying -= 1
            if self.dying == 0:
                if self.lives <= 0:
                    self.done = True
                else:
                    self._respawn()
                    self.invulnerable = self.invulnerable_frames
        else:
            self._update(int(key))
        self.last_key = int(key)  # also while dying: a button held through it is no press
        self._world_tick()
        self.invulnerable = max(0, self.invulnerable - 1)
        self.blasts = [[x, y, n - 1] for x, y, n in self.blasts if n > 1]
        return self.render() if render else None

    @property
    def player_visible(self) -> bool:
        return not self.dying and not self.done and not (
            self.invulnerable and (self.invulnerable // 3) % 2)

    def render(self) -> np.ndarray:
        if self._frame is not None:
            return self._frame
        frame = np.zeros((H, W), np.uint8)
        self._draw(frame)
        hud = self.theme.hud
        for x, y, n in self.blasts:
            stamp(frame, hud.blast[0] if n > self.dying_frames // 2 else hud.blast[1], x, y)
        for i in range(self.lives):
            stamp(frame, hud.life, W - 5 - 4 * i if hud.lives_right else 2 + 4 * i, 2)
        for k in range(min(self.tally, 48)):
            x = 2 + 2 * (k % 24) if hud.lives_right else W - 3 - 2 * (k % 24)
            frame[2 + 2 * (k // 24), x] = hud.tally
        if self.done:
            draw_game_over(frame)
        self._frame = frame
        return frame


class Hud:
    """A world's HUD style: lives icon, which corner, tally colour, blast sprites."""

    def __init__(self, rng: np.random.Generator, r: dict[str, int]) -> None:
        from games import theme as K
        from games.gunner import sprites as S

        self.life = K.icon(K.ICONS[int(rng.integers(len(K.ICONS)))], r["ui"], r["ui2"])
        self.lives_right = bool(rng.random() < 0.3)
        self.tally = K.pick(rng, [r["sky"]], 90)
        mapping = {Color.YELLOW: r["shot"], Color.WHITE: r["ui"], Color.RED: r["hazard"]}
        self.blast = []
        for b in S.BLAST:
            out = b.copy()
            for a, c in mapping.items():
                out[b == a] = c
            self.blast.append(out)

    @classmethod
    def classic(cls, life: int = Color.RED, tally: int = Color.YELLOW) -> Hud:
        """The default HUD: hearts top left, the tally top right, a yellow-red blast."""
        from games import theme as K

        hud = cls(np.random.default_rng(0), {"ui": 15, "ui2": 15, "sky": 0, "shot": 14,
                                             "hazard": 13})
        hud.life = K.icon("heart", life, life)
        hud.lives_right = False
        hud.tally = tally
        return hud


def random_hud(game: ArcadeGame, rng: np.random.Generator, share: float = 0.5,
               most: int = 60) -> None:
    """With chance `share`, start with 0..`most` on the tally and 1..3 lives, so clips
    show every state of the HUD, not only what a bot reaches."""
    if rng.random() < share:
        game.tally = int(rng.integers(0, most + 1))
        game.lives = int(rng.integers(1, game.lives_start + 1))
        game._frame = None
