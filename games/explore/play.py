"""Walk the explorer's endless map in a window.

    python -m games.explore.play               # you play
    python -m games.explore.play --bot explorer  # watch a bot (or --bot wanderer)

Arrow keys walk (or WASD), N starts a new map -- a new world, its own look, terrain
mix and pace (--classic keeps the first look) -- Esc or Q quits. Find gold and
diamonds: step on them to collect them. The panel on the right is the minimap: it
fills in as you explore, and the tally under it counts what you've collected.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

try:
    import pygame
except ImportError:
    sys.exit("Playing needs pygame-ce. Install it with:  pip install -e '.[play]'")

from games.explore import Action, ExploreGame
from games.explore.bots import Explorer, Wanderer
from games.palette import to_rgb

BOTS = {"explorer": Explorer, "wanderer": Wanderer}

KEYS = {
    pygame.K_UP: Action.UP, pygame.K_w: Action.UP,
    pygame.K_DOWN: Action.DOWN, pygame.K_s: Action.DOWN,
    pygame.K_LEFT: Action.LEFT, pygame.K_a: Action.LEFT,
    pygame.K_RIGHT: Action.RIGHT, pygame.K_d: Action.RIGHT,
}


def to_surface(frame: np.ndarray, scale: int) -> pygame.Surface:
    surface = pygame.surfarray.make_surface(to_rgb(frame).swapaxes(0, 1))  # pygame wants (x, y)
    height, width = frame.shape
    return pygame.transform.scale(surface, (width * scale, height * scale))


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk the explorer's map.")
    parser.add_argument("--scale", type=int, default=6, help="screen pixels per game pixel")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=None, help="make the first map repeatable")
    parser.add_argument("--bot", choices=sorted(BOTS), help="watch a bot play instead")
    parser.add_argument("--classic", action="store_true",
                        help="the first look, not a new world each map")
    args = parser.parse_args()
    bot = BOTS[args.bot](np.random.default_rng(args.seed)) if args.bot else None

    game = ExploreGame(seed=args.seed, theme="classic" if args.classic else "random")
    frame = game.render()
    pygame.init()
    height, width = frame.shape
    screen = pygame.display.set_mode((width * args.scale, height * args.scale))
    pygame.display.set_caption("explore")
    clock = pygame.time.Clock()

    tapped: Action | None = None  # a key pressed and let go between two frames
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_n:
                    frame = game.reset(seed=int(np.random.default_rng().integers(2**31)))
                    if bot is not None:
                        bot = type(bot)(np.random.default_rng())
                elif event.key in KEYS:
                    tapped = KEYS[event.key]
        held = pygame.key.get_pressed()
        action = next((a for k, a in KEYS.items() if held[k]), tapped or Action.NOOP)
        tapped = None
        if bot is not None:
            action = bot.act(game)
        frame = game.step(action)
        screen.blit(to_surface(frame, args.scale), (0, 0))
        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()


if __name__ == "__main__":
    main()
