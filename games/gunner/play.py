"""Play the run-and-gun in a window.

    python -m games.gunner.play            # you play
    python -m games.gunner.play --bot      # watch the bot

Left/Right (or A/D) run, Z, Space or Up jumps, X or J shoots -- hold them together
to run, jump and shoot at once. R restarts the level, N starts a new one -- a new
world, with its own look and physics -- Esc or Q quits. Your lives are in one top
corner, your kills counted as dots in the other. --classic keeps the hand-made look.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

try:
    import pygame
except ImportError:
    sys.exit("Playing needs pygame-ce. Install it with:  pip install -e '.[play]'")

from games.gunner.game import LEFT, NONE, RIGHT, GunnerGame, action
from games.palette import to_rgb


def keys(pygame):
    """Which keys mean what: (left, right, jump, shoot)."""
    return ((pygame.K_LEFT, pygame.K_a), (pygame.K_RIGHT, pygame.K_d),
            (pygame.K_z, pygame.K_SPACE, pygame.K_UP, pygame.K_w), (pygame.K_x, pygame.K_j))


def read(pygame, pressed, tapped: set[str]) -> int:
    """The action for the keys held now, plus a jump or shot tapped since the last
    frame and already let go -- a quick tap must not be lost between two frames."""
    left, right, jump, shoot = keys(pygame)
    held = lambda ks: any(pressed[k] for k in ks)  # noqa: E731
    move = LEFT if held(left) else RIGHT if held(right) else NONE
    return action(move, held(jump) or "jump" in tapped, held(shoot) or "shoot" in tapped)


def taps(pygame, key) -> str | None:
    _, _, jump, shoot = keys(pygame)
    return "jump" if key in jump else "shoot" if key in shoot else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Play the run-and-gun.")
    parser.add_argument("--scale", type=int, default=7, help="screen pixels per game pixel")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=None, help="make the first level repeatable")
    parser.add_argument("--bot", action="store_true", help="watch the bot play instead")
    parser.add_argument("--classic", action="store_true",
                        help="the hand-made four biomes, not a new world each level")
    args = parser.parse_args()

    game = GunnerGame(seed=args.seed, theme="classic" if args.classic else "random")
    bot = None
    if args.bot:
        from games.gunner.bots import Gunner
        bot = Gunner(np.random.default_rng(args.seed))
    frame = game.render()
    pygame.init()
    height, width = frame.shape
    screen = pygame.display.set_mode((width * args.scale, height * args.scale))
    pygame.display.set_caption(f"gunner: {game.theme.name}")
    clock = pygame.time.Clock()

    tapped: set[str] = set()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_r:
                    game.reset()
                elif event.key == pygame.K_n:
                    game.reset(seed=int(np.random.default_rng().integers(2**31)))
                    pygame.display.set_caption(f"gunner: {game.theme.name}")
                elif taps(pygame, event.key):
                    tapped.add(taps(pygame, event.key))
        a = bot.act(game) if bot is not None else read(pygame, pygame.key.get_pressed(), tapped)
        tapped.clear()
        frame = game.step(a)
        surface = pygame.surfarray.make_surface(to_rgb(frame).swapaxes(0, 1))
        screen.blit(pygame.transform.scale(surface, (width * args.scale, height * args.scale)),
                    (0, 0))
        pygame.display.flip()
        clock.tick(args.fps)
    pygame.quit()


if __name__ == "__main__":
    main()
