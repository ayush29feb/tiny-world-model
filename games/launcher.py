"""One window for every game: pick a game, a world, its look and its numbers, and play.

    python -m games.launcher            # opens on the first game
    python -m games.launcher glide      # or on a given one

Two modes, Tab switches between them:

- PLAY: the keyboard is the controller -- arrows or WASD the d-pad, Z or Space is A,
  X or J is B -- the same keys in every game (what they do is up to the game).
- SETTINGS: up/down picks a line on the right, left/right changes it:
    game    which game
    look    a new world from each seed, or the classic hand-made look (where there is one)
    seed    the world: every seed is a different one; N draws a new seed at random
    bot     let the game's bot play
    speed   frames a second
    ...     then the world's own numbers (gravity, speeds, gap sizes, how busy it is):
            left/right nudges one by 10% (or 1); the world restarts with it.
            Backspace puts them all back to what the seed drew.

In either mode: N new world, R restart, P pause, Esc quit.
"""

from __future__ import annotations

import sys

import numpy as np

try:
    import pygame
except ImportError:
    sys.exit("The launcher needs pygame-ce. Install it with:  pip install -e '.[play]'")

from games import controller as C
from games.palette import to_rgb
from games.registry import GAMES

SCALE = 6
PANEL = 380
SPEEDS = (10, 15, 30, 45, 60)


def keyboard(pressed, tapped: set[int]) -> int:
    """The controller key the keyboard is holding, plus any tapped since last frame."""
    dpad = {pygame.K_UP: C.UP, pygame.K_w: C.UP, pygame.K_DOWN: C.DOWN, pygame.K_s: C.DOWN,
            pygame.K_LEFT: C.LEFT, pygame.K_a: C.LEFT, pygame.K_RIGHT: C.RIGHT,
            pygame.K_d: C.RIGHT}
    d = next((v for k, v in dpad.items() if pressed[k]), C.NONE)
    for k in tapped:
        if d == C.NONE and k in dpad:
            d = dpad[k]
    a = pressed[pygame.K_z] or pressed[pygame.K_SPACE] or pygame.K_z in tapped or \
        pygame.K_SPACE in tapped
    b = pressed[pygame.K_x] or pressed[pygame.K_j] or pygame.K_x in tapped or \
        pygame.K_j in tapped
    return C.key(d, a, b)


class Launcher:
    def __init__(self, first: str) -> None:
        self.names = list(GAMES)
        self.game_i = self.names.index(first)
        self.look_i = 0
        self.seed = int(np.random.default_rng().integers(2**31))
        self.bot_on = False
        self.speed_i = 2
        self.sel = 0
        self.mode = "PLAY"
        self.paused = False
        self.message = ""
        self.new_world()

    @property
    def entry(self):
        return GAMES[self.names[self.game_i]]

    def new_world(self) -> None:
        e = self.entry
        self.look_i %= len(e.looks)
        self.game = e.make(self.seed, e.looks[self.look_i])
        self.drawn = dict(e.params(self.game))  # what the seed chose, to go back to
        self.bot = e.bot(np.random.default_rng(self.seed)) if e.bot else None

    def lines(self) -> list[tuple[str, str]]:
        e = self.entry
        rows = [("game", e.title), ("look", e.looks[self.look_i]), ("seed", str(self.seed)),
                ("bot", "on" if self.bot_on else "off" if e.bot else "none"),
                ("speed", f"{SPEEDS[self.speed_i]} fps")]
        for k, v in e.params(self.game).items():
            mark = "" if np.isclose(v, self.drawn.get(k, v)) else " *"
            rows.append((k, (f"{v:.3f}" if isinstance(v, float) else str(v)) + mark))
        return rows

    def change(self, step: int) -> None:
        name = self.lines()[self.sel][0]
        e = self.entry
        if name == "game":
            self.game_i = (self.game_i + step) % len(self.names)
            self.look_i = 0
            self.new_world()
        elif name == "look":
            self.look_i = (self.look_i + step) % len(e.looks)
            self.new_world()
        elif name == "seed":
            self.seed = max(0, self.seed + step)
            self.new_world()
        elif name == "bot":
            self.bot_on = not self.bot_on and e.bot is not None
        elif name == "speed":
            self.speed_i = int(np.clip(self.speed_i + step, 0, len(SPEEDS) - 1))
        else:
            v = e.params(self.game)[name]
            if isinstance(v, int):
                new = max(1, v + step) if v >= 1 else max(0, v + step)
            else:
                new = v * (1.1 if step > 0 else 1 / 1.1) if v else 0.01 * step
            try:
                e.set_param(self.game, name, new)
                self.message = f"{name} -> {new:.3g}; world restarted"
            except Exception as err:  # a value the world can't take: say so, keep going
                e.set_param(self.game, name, v)
                self.message = f"{name}: {err}"[:60]

    def reset_params(self) -> None:
        for k, v in self.drawn.items():
            self.entry.set_param(self.game, k, v)
        self.message = "back to the numbers this seed drew"

    def frame_rgb(self, frame: np.ndarray) -> np.ndarray:
        if self.entry.colour:
            return to_rgb(frame)
        return np.where(frame[..., None], 83, 247).astype(np.uint8).repeat(3, axis=-1)

    def run(self) -> None:
        pygame.init()
        frame = self.game.render()
        gw, gh = 96 * SCALE, 64 * SCALE
        screen = pygame.display.set_mode((gw + PANEL, max(gh + 120, 560)))
        pygame.display.set_caption("tiny-world-model: games")
        font = pygame.font.SysFont("menlo,monaco,courier", 15)
        small = pygame.font.SysFont("menlo,monaco,courier", 13)
        clock = pygame.time.Clock()
        tapped: set[int] = set()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    k = event.key
                    if k == pygame.K_ESCAPE:
                        running = False
                    elif k == pygame.K_TAB:
                        self.mode = "SETTINGS" if self.mode == "PLAY" else "PLAY"
                    elif k == pygame.K_n:
                        self.seed = int(np.random.default_rng().integers(2**31))
                        self.new_world()
                    elif k == pygame.K_r:
                        self.new_world()
                    elif k == pygame.K_p:
                        self.paused = not self.paused
                    elif self.mode == "SETTINGS":
                        n = len(self.lines())
                        if k in (pygame.K_UP, pygame.K_w):
                            self.sel = (self.sel - 1) % n
                        elif k in (pygame.K_DOWN, pygame.K_s):
                            self.sel = (self.sel + 1) % n
                        elif k in (pygame.K_LEFT, pygame.K_a):
                            self.change(-1)
                        elif k in (pygame.K_RIGHT, pygame.K_d):
                            self.change(1)
                        elif k == pygame.K_BACKSPACE:
                            self.reset_params()
                    else:
                        tapped.add(k)
            e = self.entry
            if not self.paused:
                if self.bot_on and self.bot is not None:
                    key = e.bot_key(self.bot, self.game)
                elif self.mode == "PLAY":
                    key = keyboard(pygame.key.get_pressed(), tapped)
                else:
                    key = C.key()
                tapped.clear()
                frame = self.game.step(e.to_game(key))
            self.draw(screen, frame, font, small, gw, gh)
            clock.tick(SPEEDS[self.speed_i])
        pygame.quit()

    def draw(self, screen, frame, font, small, gw, gh) -> None:
        screen.fill((24, 24, 22))
        rgb = self.frame_rgb(frame)
        surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
        screen.blit(pygame.transform.scale(surf, (gw, gh)), (0, 0))
        x0 = gw + 16
        head = f"{self.mode}" + ("  (paused)" if self.paused else "")
        screen.blit(font.render(head, True, (92, 201, 141)), (x0, 10))
        y = 38
        for i, (k, v) in enumerate(self.lines()):
            on = self.mode == "SETTINGS" and i == self.sel
            colour = (236, 235, 229) if on else (189, 188, 179)
            if on:
                pygame.draw.rect(screen, (50, 50, 46), (x0 - 6, y - 2, PANEL - 20, 20))
            screen.blit(font.render(f"{k:<24}", True, (141, 139, 131)), (x0, y))
            screen.blit(font.render(f"< {v} >" if on else v, True, colour), (x0 + 200, y))
            y += 22
            if i == 4:
                y += 8
                screen.blit(small.render("the world's own numbers:", True, (141, 139, 131)),
                            (x0, y))
                y += 20
        help_lines = [
            f"{self.entry.title}: {self.entry.controls}",
            "PLAY: arrows/WASD = d-pad, Z/Space = A, X/J = B",
            "Tab: settings   N: new world   R: restart   P: pause   Esc: quit",
            "SETTINGS: up/down pick, left/right change, Backspace: drawn numbers",
            self.message,
        ]
        for j, line in enumerate(help_lines):
            screen.blit(small.render(line, True, (189, 188, 179)), (12, gh + 12 + 20 * j))
        pygame.display.flip()


def main() -> None:
    first = sys.argv[1] if len(sys.argv) > 1 else "gunner"
    if first not in GAMES:
        sys.exit(f"unknown game {first!r}; one of: {', '.join(GAMES)}")
    Launcher(first).run()


if __name__ == "__main__":
    main()
