"""A scripted player for the run-and-gun.

`Gunner` reads the game's state, not the frame: it runs (mostly right, now and then
back left for a while), shoots soldiers and bunkers in front of it, turns to shoot a
soldier closing in from behind, and jumps walls, pits and incoming shots. Its keys
follow the screen, so a model trained on it alone would learn its habits along with
the game; the random-key clips (games/gunner/rollout.py) are what separate the two.
"""

from __future__ import annotations

import numpy as np

from games.gunner.game import LEFT, NO_GROUND, NONE, RIGHT, GunnerGame, action


class Gunner:
    def __init__(self, rng: np.random.Generator, noise: float = 0.03,
                 left_share: float = 0.15, mean_stretch: float = 90.0) -> None:
        self.rng = rng
        self.noise = noise  # chance a frame's keys are random instead
        self.left_share = left_share  # share of stretches spent running left
        self.mean_stretch = mean_stretch  # frames before it reconsiders its direction
        self.direction = 1
        self.stretch = 0
        self.last_shot = -99  # game.tick when it last pressed fire
        self.tap_every = 6  # frames: it taps fire at most this often (a held button
        # fires once). Counted in game frames, so it means the same whether it is asked
        # for a key every frame or once per tubelet.

    def act(self, game: GunnerGame) -> int:
        if self.rng.random() < self.noise:
            return int(self.rng.integers(12))
        if game.done or game.dying:
            return action()
        self.stretch -= 1
        if self.stretch <= 0:
            self.direction = -1 if self.rng.random() < self.left_share else 1
            self.stretch = int(self.rng.geometric(1 / self.mean_stretch))
        d = self.direction
        x, y, feet = game.x, game.y, game.y + 10
        gun_y = int(y) + 4

        # A soldier closing in from behind: face it (and shoot, below).
        for s in game.soldiers:
            closing = s.direction == (1 if s.x < x else -1)
            if (s.x - x) * d < 0 and abs(s.x - x) < 28 and closing and abs(s.y - y) < 8:
                d = -d
                break

        shoot = any(0 < (s.x - x) * d < 72 and abs(s.y + 4 - gun_y) < 6 for s in game.soldiers)
        shoot = shoot or any(
            game.turret_alive(col) and 0 < (tx - x) * d < 72 and abs(top - 6 - gun_y) < 7
            for col, tx, top in game.turrets_near())
        shoot = shoot and game.tick - self.last_shot >= self.tap_every
        if shoot:
            self.last_shot = game.tick

        jump = False
        if game.on_ground:
            t = game.config.tile
            lead = x + 6 if d > 0 else x + 1
            drop = False  # a step down between here and a pit eats the run-up
            for dx in range(1, 17):
                col = (lead + d * dx) // t
                ground = game.ground_top(col)
                if ground < feet - 0.5 and dx <= 5:  # a wall
                    jump = True
                if ground == NO_GROUND and game.ledge_top(col) < 0:  # a pit
                    if dx <= 3 or drop:
                        jump = True
                    break
                drop = drop or ground > feet + 0.5
            for s in game.soldiers:  # too close to shoot in time: hop over it
                if 0 < (s.x - x) * d < 12 and abs(s.y - y) < 4:
                    jump = True
            for bx, by, bd in game.enemy_bullets:
                coming = (x - bx) * bd > 0 and abs(bx - x) < 26
                if coming and y - 1 <= by <= feet:
                    jump = True
        return action(RIGHT if d > 0 else LEFT, jump, shoot) if d else action(NONE, jump, shoot)
