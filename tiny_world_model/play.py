"""Play a world model: the game as the model imagines it, driven by your keys.

The game -- dino or the explorer -- comes from the checkpoint. In the explorer, arrows
or WASD walk and R or N starts over from a new real prompt; the rest of this page
describes dino.

    python -m tiny_world_model.play                            # released weights, a window
    python -m tiny_world_model.play CHECKPOINT                 # your own checkpoint
    python -m tiny_world_model.play --record out               # scripted keys, no window

With no CHECKPOINT it plays the released weights, downloaded once (29 MB) and checked
against a pinned SHA-256 (`weights.RELEASED`). CHECKPOINT can be a training checkpoint,
a file from `python -m tiny_world_model.weights`, or a URL.

Space or Up jumps, Down ducks, R starts over from a new real prompt (as does Space
after a crash), Esc or Q quits.
Needs a block-causal model trained with actions (`--causal --actions 3`), ideally
with `--context-prob` and `--random-keys` too: see CLAUDE.md, "Rolling forward".

Every run starts from 8 real frames played by a bot, then the model takes over and
generates two frames (one tubelet-frame) at a time from the key held -- or tapped --
when it starts them (`flow.Stream`). In the window each block is started just after
the previous block's first frame is shown and made while that block's two frames are
on screen, so play keeps the game's 30 fps as long as a block takes under ~60 ms
(about 50 on an M-series Mac at 4 sampling steps). A key shows up 2-4 frames (67-133
ms) after it is pressed, against 1-2 in the real game.

Under the picture is a key bar: the key held now, and a tape of the last 128 frames'
keys (JUMP green, DUCK blue, a red mark where a new real prompt began).

`--record` plays without a window, restarting from a new prompt a little after each
crash, and writes `<out>.gif` with the key bar and `<out>_timeline.png`: the keys,
the dino's altitude and height as read from the generated frames against what the
real engine does with the same keys and no obstacles, and the score read off the
frames. `--keys script` (the default) presses keys on a timetable that ignores the
screen -- the test of whether the keys are followed. `--keys bot` uses `Watcher`, a
player that looks only at the generated frames, so the dino survives and long runs
show whether the world stays coherent.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from games.dino import Action, Bot
from games.dino.game import DinoConfig
from games.dino.measure import (
    REST_ROW,
    altitude,
    altitude_trace,
    height_trace,
    play,
    read_score,
    shows_game_over,
)
from games.palette import PALETTE
from tiny_world_model.dit import DiT, DiTConfig
from tiny_world_model.flow import Stream, with_reference
from tiny_world_model.tokenizer import Patching
from tiny_world_model.weights import resolve

FOREGROUND = (83, 83, 83)
BACKGROUND = (247, 247, 247)
KEY_COLORS = {
    Action.NOOP: (215, 215, 215),
    Action.JUMP: (60, 170, 90),
    Action.DUCK: (70, 120, 220),
}
RESTART_COLOR = (220, 60, 60)
PROMPT_FRAMES = 8  # real frames each run starts from: 4 tubelet-frames
# The engine with nothing to run into: what the keys alone make the dino do.
NO_OBSTACLES = dataclasses.replace(DinoConfig(), first_obstacle_frame=10**9)
FROZEN_BEFORE_RESTART = 16  # frames to keep showing GAME OVER before a new prompt
# Start a model pass (~9-10 ms on an M-series Mac) only if at least this long remains
# before the next frame is due. Below the pass time on purpose: a frame a couple of ms
# late is invisible, while refusing to start wastes enough time to miss the next block.
PASS_HEADROOM = 0.005


def load(checkpoint: str | Path | None, device: str) -> DiT:
    """The EMA weights, ready to roll out, in float32 whatever they were stored in.

    `checkpoint`: a training checkpoint, an exported weights file, a URL, or None for
    the released weights (see `weights.resolve`). Loaded with weights_only=True, so
    the file can carry tensors and settings but not code.
    """
    if checkpoint is not None:
        checkpoint = str(checkpoint)
    state = torch.load(resolve(checkpoint), map_location="cpu", weights_only=True)
    settings = state["config"]["model"]
    config = DiTConfig(**{**settings, "patching": Patching(**settings["patching"])})
    if not (config.causal and config.actions):
        raise SystemExit(f"{checkpoint} is not a block-causal model with actions")
    model = DiT(config)
    model.load_state_dict(state["ema"])
    # The look it trained on, so the window starts it in that world; and, for a model
    # of controller games, which games (one game alone is where it starts).
    saved = state["config"]
    model.trained_look = saved.get("data", {}).get("look", saved.get("look"))
    dataset = saved.get("data", {}).get("dataset")
    model.trained_games = list(dataset.get("games") or []) if isinstance(dataset, dict) else []
    return model.to(device).eval()


class Prompts:
    """Real starting points: 8 frames of a bot's game, the dino on the ground."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.bots = [Bot(rng, max_noise=0.02, max_episode_frames=3000) for _ in range(8)]
        for bot in self.bots:
            bot.fast_forward(int(rng.integers(3000)))

    def next(self, clear: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """`clear`: pixels in front of the dino that must be empty in the last frame, so
        a person has time to react before the first obstacle arrives."""
        while True:
            bot = self.bots[int(self.rng.integers(len(self.bots)))]
            bot.fast_forward(int(self.rng.integers(30, 300)))
            clip = bot.record(PROMPT_FRAMES - 1)
            on_ground = (altitude_trace(clip.frames) == 0).all()
            runway = not clip.frames[-1][10 : Watcher.GROUND_Y, 26 : 26 + clear].any()
            if (on_ground and runway and not clip.done.any()
                    and not (clip.actions == Action.JUMP).any()):
                return clip.frames, clip.actions


class ExplorePrompts:
    """Real starting points for the explorer, made like its training clips: a new map,
    a random amount already explored, then 8 frames of the Explorer bot walking.
    `theme`: "classic" (what every model so far trained on) or "random" new worlds."""

    def __init__(self, rng: np.random.Generator, theme: str = "classic") -> None:
        self.rng, self.theme = rng, theme

    def next(self, clear: int = 0) -> tuple[np.ndarray, np.ndarray]:
        from games.explore.bots import Explorer
        from games.explore.game import ExploreGame
        from games.explore.rollout import walk

        game = ExploreGame(seed=int(self.rng.integers(2**31)), theme=self.theme)
        walk(game, self.rng, int(self.rng.integers(0, 601)))
        player = Explorer(np.random.default_rng(int(self.rng.integers(2**31))))
        frames, keys = [game.render()], []
        for _ in range(PROMPT_FRAMES - 1):
            key = int(player.act(game))
            frames.append(game.step(key))
            keys.append(key)
        return np.stack(frames), np.array(keys, np.int64)


@dataclasses.dataclass(frozen=True)
class GameSpec:
    """What the window needs to know about a game: its keys and their colours, how to
    make a real prompt, how to read the keyboard, how to colour a frame, and what a
    crash looks like."""

    name: str
    keys: tuple[str, ...]  # one name per action index
    colours: tuple[tuple[int, int, int], ...]
    prompts: type
    to_rgb: object  # frame -> (H, W, 3) uint8
    crashed: object  # frame -> bool
    held: object  # (pygame, pressed) -> action or None
    tapped: object  # (pygame, key) -> action or None
    clear: int = 0  # px of open ground ahead a window prompt needs (dino only)
    # How held keys and keys tapped since the last block make one action, for games
    # whose actions are key combinations; None: what's held wins, else what was tapped.
    combine: object = None  # (held or None, tapped or None) -> action


def _dino_rgb(frame):
    return np.where(frame[..., None], FOREGROUND, BACKGROUND).astype(np.uint8)


def _dino_held(pygame, pressed):
    if pressed[pygame.K_DOWN]:
        return Action.DUCK
    return Action.JUMP if pressed[pygame.K_SPACE] or pressed[pygame.K_UP] else None


def _dino_tapped(pygame, key):
    return Action.JUMP if key in (pygame.K_SPACE, pygame.K_UP) else None


def _explore_keys(pygame):
    return {pygame.K_UP: 1, pygame.K_w: 1, pygame.K_DOWN: 2, pygame.K_s: 2,
            pygame.K_LEFT: 3, pygame.K_a: 3, pygame.K_RIGHT: 4, pygame.K_d: 4}


def _explore_held(pygame, pressed):
    return next((a for k, a in _explore_keys(pygame).items() if pressed[k]), None)


def _explore_tapped(pygame, key):
    return _explore_keys(pygame).get(key)


def _explore_rgb(frame):
    from games.palette import to_rgb

    return to_rgb(frame)


DINO = GameSpec(
    name="dino", keys=("NOOP", "JUMP", "DUCK"),
    colours=(KEY_COLORS[Action.NOOP], KEY_COLORS[Action.JUMP], KEY_COLORS[Action.DUCK]),
    prompts=Prompts, to_rgb=_dino_rgb, crashed=shows_game_over,
    held=_dino_held, tapped=_dino_tapped, clear=64,
)
class GunnerPrompts:
    """Real starting points for the run-and-gun, made like its training clips: a new
    level, the bot playing a random way in, then 8 frames of it playing on.
    `theme`: "classic" or "random" new worlds."""

    def __init__(self, rng: np.random.Generator, theme: str = "classic") -> None:
        self.rng, self.theme = rng, theme

    def next(self, clear: int = 0) -> tuple[np.ndarray, np.ndarray]:
        from games.gunner.bots import Gunner
        from games.gunner.game import GunnerGame
        from games.gunner.rollout import skip

        while True:
            game = GunnerGame(seed=int(self.rng.integers(2**31)), theme=self.theme)
            player = Gunner(np.random.default_rng(int(self.rng.integers(2**31))))
            skip(game, player, int(self.rng.integers(0, 301)))
            if game.done or game.dying:
                continue
            from games.gunner.rollout import decides

            # Keys change once per tubelet and held buttons are cleared, as in the
            # training clips (games/gunner/rollout.py).
            game.release_buttons()
            frames, keys, key = [game.render()], [], 0
            for t in range(PROMPT_FRAMES - 1):
                if decides(t, 2):
                    key = int(player.act(game))
                frames.append(game.step(key))
                keys.append(key)
            if not game.dying:
                return np.stack(frames), np.array(keys, np.int64)


def _gunner_held(pygame, pressed):
    from games.gunner.game import LEFT, NONE, RIGHT, action

    left, right, jump, shoot = _gunner_keys(pygame)
    held = lambda ks: any(pressed[k] for k in ks)  # noqa: E731
    move = LEFT if held(left) else RIGHT if held(right) else NONE
    a = action(move, held(jump), held(shoot))
    return a or None


def _gunner_keys(pygame):
    return ((pygame.K_LEFT, pygame.K_a), (pygame.K_RIGHT, pygame.K_d),
            (pygame.K_z, pygame.K_SPACE, pygame.K_UP, pygame.K_w), (pygame.K_x, pygame.K_j))


def _gunner_tapped(pygame, key):
    _, _, jump, shoot = _gunner_keys(pygame)
    return 2 if key in jump else 1 if key in shoot else None  # the jump and shoot bits


def _gunner_combine(held, tapped):
    return (held or 0) | (tapped or 0)  # move from what's held, jump/shoot from either


def _gunner_colours():
    from games.gunner.game import LEFT, NONE, NUM_ACTIONS, RIGHT, parts

    base = {NONE: (130, 130, 125), LEFT: (208, 138, 44), RIGHT: (176, 79, 176)}
    out = []
    for a in range(NUM_ACTIONS):
        move, jump, shoot = parts(a)
        c = np.array(base[move], float)
        if jump:
            c = 0.5 * c + 0.5 * np.array((60, 170, 90))
        if shoot:
            c = 0.6 * c + 0.4 * np.array((242, 209, 74))
        out.append(tuple(int(v) for v in c))
    return tuple(out)


def _gunner_crashed(frame):
    from games.gunner.game import shows_game_over

    return shows_game_over(frame)


EXPLORE = GameSpec(
    name="explore", keys=("NOOP", "UP", "DOWN", "LEFT", "RIGHT"),
    colours=((215, 215, 215), (60, 170, 90), (70, 120, 220), (230, 150, 50), (170, 90, 200)),
    prompts=ExplorePrompts, to_rgb=_explore_rgb, crashed=lambda frame: False,
    held=_explore_held, tapped=_explore_tapped,
)


GUNNER = GameSpec(
    name="gunner",
    keys=("NOOP", "S", "J", "JS", "L", "LS", "LJ", "LJS", "R", "RS", "RJ", "RJS"),
    colours=_gunner_colours(), prompts=GunnerPrompts, to_rgb=_explore_rgb,
    crashed=_gunner_crashed, held=_gunner_held, tapped=_gunner_tapped,
    combine=_gunner_combine,
)


def _gunner_to_explore(key: int) -> int:
    from games.gunner.game import LEFT, RIGHT, parts

    move, jump, _ = parts(key)
    return 3 if move == LEFT else 4 if move == RIGHT else 1 if jump else 0


def _explore_to_gunner(key: int) -> int:
    from games.gunner.game import LEFT, NONE, RIGHT, action

    return {0: action(), 1: action(NONE, jump=True), 2: action(), 3: action(LEFT),
            4: action(RIGHT)}[key]


# How one game's keys read as another's, for prompting a model with a game it wasn't
# trained on (the frames must be the same size).
KEY_TRANSLATIONS = {("gunner", "explore"): _gunner_to_explore,
                    ("explore", "gunner"): _explore_to_gunner}


def borrowed_prompts(source: GameSpec, target: GameSpec) -> type:
    """A prompt source giving `source`'s real frames with keys translated into
    `target`'s, so a model can be started on a game it never saw."""
    translate = KEY_TRANSLATIONS[(source.name, target.name)]

    class Borrowed:
        def __init__(self, rng: np.random.Generator) -> None:
            self.inner = source.prompts(rng)

        def next(self, clear: int = 0) -> tuple[np.ndarray, np.ndarray]:
            frames, keys = self.inner.next(clear)
            return frames, np.array([translate(int(k)) for k in keys], np.int64)

    return Borrowed


def _pad_keys(pygame):
    """The controller on the keyboard: d-pad, A, B (games/controller.py)."""
    from games import controller as C

    dpad = {pygame.K_UP: C.UP, pygame.K_w: C.UP, pygame.K_DOWN: C.DOWN, pygame.K_s: C.DOWN,
            pygame.K_LEFT: C.LEFT, pygame.K_a: C.LEFT, pygame.K_RIGHT: C.RIGHT,
            pygame.K_d: C.RIGHT}
    return dpad, (pygame.K_z, pygame.K_SPACE), (pygame.K_x, pygame.K_j)


def _pad_held(pygame, pressed):
    from games import controller as C

    dpad, a, b = _pad_keys(pygame)
    d = next((v for k, v in dpad.items() if pressed[k]), C.NONE)
    k = C.key(d, any(pressed[x] for x in a), any(pressed[x] for x in b))
    return k or None


def _pad_tapped(pygame, key):
    from games import controller as C

    dpad, a, b = _pad_keys(pygame)
    if key in dpad:
        return C.key(dpad[key])
    return C.key(a=True) if key in a else C.key(b=True) if key in b else None


def _pad_combine(held, tapped):
    """The d-pad held, else one tapped; a button held or tapped."""
    from games import controller as C

    hd, ha, hb = C.parts(held or 0)
    td, ta, tb = C.parts(tapped or 0)
    return C.key(hd or td, ha or ta, hb or tb)


def _pad_colours():
    from games import controller as C

    base = ((130, 130, 125), (60, 170, 90), (70, 120, 220), (208, 138, 44), (176, 79, 176))
    out = []
    for k in range(C.NUM_KEYS):
        d, a, b = C.parts(k)
        c = np.array(base[d], float)
        if a:
            c = 0.55 * c + 0.45 * np.array((235, 235, 230))
        if b:
            c = 0.6 * c + 0.4 * np.array((242, 209, 74))
        out.append(tuple(int(v) for v in c))
    return tuple(out)


class ArcadePrompts:
    """Real starting points for a controller game (games/arcade.py: the dungeon, Sky
    Raid, ...), made like its training clips (games/mixed.py): a new world in `theme`,
    entered as the registry's warmup does, then 8 frames of its bot, keys changing once
    per tubelet with the lead-in's buttons let go. Keys are controller keys already."""

    def __init__(self, rng: np.random.Generator, game: str, theme: str = "classic") -> None:
        from games.registry import GAMES

        self.rng, self.entry = rng, GAMES[game]
        self.theme = theme if theme in self.entry.looks else "classic"

    def next(self, clear: int = 0) -> tuple[np.ndarray, np.ndarray]:
        from games import controller as C

        e = self.entry
        while True:
            game = e.make(int(self.rng.integers(2**31)), self.theme)
            bot = e.bot(np.random.default_rng(int(self.rng.integers(2**31))))
            e.warmup(game, bot, self.rng)
            if getattr(game, "done", False) or getattr(game, "dying", 0):
                continue
            game.release_buttons()
            frames, keys, key = [game.render()], [], C.key()
            for t in range(PROMPT_FRAMES - 1):
                if C.decides(t, 2):
                    key = int(e.bot_key(bot, game))
                frames.append(game.step(e.to_game(key)))
                keys.append(key)
            if not (game.done or game.dying):
                return np.stack(frames), np.array(keys, np.int64)


def _arcade_crashed(frame):
    from games.arcade import shows_game_over

    return shows_game_over(frame)


def controller_spec(game: str, theme: str = "classic") -> GameSpec:
    """A model of several games (games.mixed) reads the shared controller: the same
    keyboard keys in every game. `game` picks the real frames it starts from."""
    from games import controller as C

    if game not in ("explore", "gunner"):  # a controller game: its own keys already
        return GameSpec(
            name=f"{game} (controller model)", keys=C.KEY_NAMES, colours=_pad_colours(),
            prompts=lambda rng: ArcadePrompts(rng, game, theme), to_rgb=_explore_rgb,
            crashed=_arcade_crashed, held=_pad_held, tapped=_pad_tapped, combine=_pad_combine)
    source = {"explore": EXPLORE, "gunner": GUNNER}[game]
    translate = {"explore": C.from_explore, "gunner": C.from_gunner}[game]

    class Prompts:
        def __init__(self, rng: np.random.Generator) -> None:
            self.inner = source.prompts(rng, theme)

        def next(self, clear: int = 0) -> tuple[np.ndarray, np.ndarray]:
            frames, keys = self.inner.next(clear)
            return frames, np.array([translate(int(k)) for k in keys], np.int64)

    return GameSpec(
        name=f"{game} (one model of both games)", keys=C.KEY_NAMES, colours=_pad_colours(),
        prompts=Prompts, to_rgb=_explore_rgb, crashed=_gunner_crashed, held=_pad_held,
        tapped=_pad_tapped, combine=_pad_combine,
    )


def game_for(model: DiT, choice: str | None = None, theme: str = "classic") -> GameSpec:
    """Which game a model plays, from its frame shape and how many keys it has. A
    model of several games (20 controller keys) starts on `choice`, the explorer by
    default."""
    from games.controller import NUM_KEYS

    c = model.config
    if c.channels > 1 and c.actions == NUM_KEYS:
        trained = getattr(model, "trained_games", None) or []
        if choice is None and len(trained) == 1:  # a model of one game starts on it
            choice = trained[0]
        return controller_spec(choice or "explore", theme)
    if choice is not None:
        raise SystemExit("--game is for a model trained on several games")
    if c.channels > 1:  # 16 colours, as bit planes or RGB
        spec = GUNNER if c.actions == len(GUNNER.keys) else EXPLORE
        if theme != "classic":
            prompts = spec.prompts
            spec = dataclasses.replace(spec, prompts=lambda rng: prompts(rng, theme))
        return spec
    return DINO


def scripted_keys(rng: np.random.Generator, n: int) -> np.ndarray:
    """Mostly nothing, with jumps (held 8-14 frames) and ducks (held 12-30) between."""
    keys = np.zeros(n, dtype=np.int64)
    i = int(rng.integers(6, 20))
    while i < n:
        if rng.random() < 0.65:
            hold, key = int(rng.integers(8, 15)), Action.JUMP
        else:
            hold, key = int(rng.integers(12, 31)), Action.DUCK
        keys[i : i + hold] = key
        i += hold + int(rng.integers(18, 50))
    return keys


class Watcher:
    """A player that only looks at the screen -- here, the generated frames.

    It jumps what comes along the ground and ducks birds flying at head height,
    deciding once per tubelet-frame from the last frame shown, as a person at the
    keyboard would. Because it reads the model's frames, it plays the model's world,
    which keeps the dino alive for long runs. It is not a test of following: a model
    could predict its presses from the screen without reading the keys (the bot
    confound), which is what `scripted_keys` is for.
    """

    FRONT = 26  # the first column in front of the dino, even when it ducks
    GROUND_Y = DinoConfig().ground_y

    def __init__(self) -> None:
        self.ducking = 0
        self.last_gap: int | None = None
        self.speed = 2.0  # px per frame, re-estimated from how far obstacles move

    def key(self, frame: np.ndarray, frames_since_last: int = 2) -> int:
        """The key for the next frames, from the latest one. Like the engine's own bot
        it times jumps by speed -- jump at 4 frames out, duck at 6 -- but it has to
        measure the speed off the screen."""
        ahead = frame[10 : self.GROUND_Y, self.FRONT :]  # below the score, ahead of the dino
        cols = np.flatnonzero(ahead.any(axis=0))
        gap = int(cols[0]) if len(cols) else None
        if gap is not None and self.last_gap is not None:
            moved = (self.last_gap - gap) / frames_since_last
            if 1 <= moved <= 6:  # the same obstacle, a plausible speed
                self.speed = moved
        self.last_gap = gap
        if self.ducking:
            self.ducking -= 1
            return Action.DUCK
        if gap is None or altitude(frame) > 0:
            return Action.NOOP  # nothing coming, or already in the air
        bottom = 10 + int(np.flatnonzero(ahead[:, gap : gap + 16].any(axis=1))[-1])
        if bottom <= REST_ROW - 6:  # a bird high enough to duck under
            if gap <= self.speed * 6:
                self.ducking = 8  # decisions: long enough for it to pass over
                return Action.DUCK
            return Action.NOOP
        # One decision covers two frames, so allow for the second: jump a frame early.
        return Action.JUMP if gap <= self.speed * 5 else Action.NOOP


def picture(
    frame: np.ndarray, tape: list[tuple[int, bool]], note: str, scale: int = 4,
    spec: GameSpec | None = None,
) -> np.ndarray:
    """The frame, enlarged, over a key bar. tape: (key, restart here) per frame so far."""
    spec = spec or DINO
    h, w = frame.shape
    game = spec.to_rgb(frame).repeat(scale, axis=0).repeat(scale, axis=1)
    bar = Image.new("RGB", (w * scale, 12 * scale), BACKGROUND)
    draw = ImageDraw.Draw(bar)
    font = ImageFont.load_default()
    key = tape[-1][0] if tape else 0
    chip = 16 if len(spec.keys) <= 3 else 14
    if len(spec.keys) * chip > w:  # too many to show: just the one held, named
        draw.rectangle((4, scale, 4 + 22 * scale, 6 * scale), fill=spec.colours[key])
        draw.text((4 + 2 * scale, 2 * scale), spec.keys[key], fill=FOREGROUND, font=font)
        chip, shown = 24, 1
    else:
        shown = len(spec.keys)
        for i, name in enumerate(spec.keys):
            x0, y0 = 4 + i * chip * scale, scale
            box = (x0, y0, x0 + (chip - 2) * scale, y0 + 5 * scale)
            lit = i == key
            draw.rectangle(box, fill=spec.colours[i] if lit else BACKGROUND,
                           outline=spec.colours[i] if not lit else FOREGROUND)
            draw.text((x0 + 2 * scale, y0 + scale), name, fill=FOREGROUND, font=font)
    draw.text(((shown * chip + 4) * scale, 2 * scale), note, fill=FOREGROUND, font=font)
    top = 7 * scale
    recent = tape[-w:]
    for i, (k, restart) in enumerate(recent):
        x = (w - len(recent) + i) * scale
        draw.rectangle((x, top, x + scale - 1, top + 4 * scale), fill=spec.colours[k])
        if restart:
            draw.rectangle((x, top - scale, x + scale - 1, top + 4 * scale), fill=RESTART_COLOR)
    return np.concatenate([game, np.asarray(bar)], axis=0)


def new_stream(
    model: DiT, prompts: Prompts, steps: int, seed: int, clear: int = 0
) -> tuple[Stream, np.ndarray]:
    frames, actions = prompts.next(clear)
    return start_stream(model, frames, actions, steps, seed), frames


def start_stream(model: DiT, frames: np.ndarray | None, actions: np.ndarray | None, steps: int,
                 seed: int, reference: np.ndarray | None = None) -> Stream:
    """A Stream from prompt frames (F, H, W) and the keys between them (F - 1). A model
    with a reference (DiTConfig.reference) gets `reference` (H, W) as its picture of
    the world, or the prompt's first frame if none is given; with a reference, frames
    None starts from the picture alone, nothing else given."""
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    if model.config.reference and reference is not None:
        pt = model.config.patching.patch_t
        ref = torch.from_numpy(np.ascontiguousarray(reference))[None, None].expand(1, pt, -1, -1)
        null = model.config.actions
        if frames is None:  # the picture alone: its frames, the null key between them
            return Stream(model, ref, torch.full((1, pt - 1), null, dtype=torch.long),
                          steps=steps, generator=gen)
        shown, keys = torch.from_numpy(frames)[None], torch.from_numpy(actions)[None]
        nulls = torch.full((1, pt), null, dtype=keys.dtype)
        shown, keys = torch.cat([ref, shown], dim=1), torch.cat([nulls, keys], dim=1)
    else:
        shown, keys = torch.from_numpy(frames)[None], torch.from_numpy(actions)[None]
        shown, keys = with_reference(model, shown, keys)  # the prompt's first frame
    return Stream(model, shown, keys, steps=steps, generator=gen)


def still_prompt(picture: np.ndarray, frames: int = PROMPT_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """A prompt that is one picture held still, nothing pressed: to start the world
    from a painted reference rather than from the real frames it was taken from."""
    return np.stack([picture] * frames), np.zeros(frames - 1, np.int64)


class Painting:
    """The reference editor's state, without a window (so it can be tested): an image
    of palette indices, the colour and brush in hand, an undo history, and whether
    the game starts from the painted picture or from the real frames."""

    def __init__(self, image: np.ndarray, colours: int = 16) -> None:
        self.original = image.copy()
        self.image = image.copy()
        self.colours = colours
        self.colour = int(np.bincount(image.ravel(), minlength=colours).argmax())
        self.brush = 1
        self.history: list[np.ndarray] = []
        self.from_picture = True

    def begin_stroke(self) -> None:
        self.history.append(self.image.copy())
        del self.history[:-50]

    def paint(self, x: int, y: int) -> None:
        h, w = self.image.shape
        r = self.brush // 2
        self.image[max(0, y - r):min(h, y - r + self.brush),
                   max(0, x - r):min(w, x - r + self.brush)] = self.colour

    def fill(self, x: int, y: int) -> None:
        """Flood the region of one colour around (x, y), 4-connected."""
        old = int(self.image[y, x])
        if old == self.colour:
            return
        h, w = self.image.shape
        todo = [(y, x)]
        while todo:
            yy, xx = todo.pop()
            if 0 <= yy < h and 0 <= xx < w and self.image[yy, xx] == old:
                self.image[yy, xx] = self.colour
                todo += [(yy + 1, xx), (yy - 1, xx), (yy, xx + 1), (yy, xx - 1)]

    def pick(self, x: int, y: int) -> None:
        self.colour = int(self.image[y, x])

    def undo(self) -> None:
        if self.history:
            self.image = self.history.pop()

    def reset(self) -> None:
        self.begin_stroke()
        self.image = self.original.copy()


EDIT_ZOOM = 6  # screen pixels per game pixel in the editor
EDIT_HELP = ("left: paint   right: pick colour   F+click: fill   [ ]: brush   U: undo   "
             "O: original",
             "T: start from {}   Enter: play   N: another world   Esc: quit")


def edit_reference(pygame, painting: Painting) -> str:
    """The paint window. Returns "play", "new" or "quit"."""
    h, w = painting.image.shape
    z = EDIT_ZOOM
    swatch = w * z // painting.colours
    size = (w * z, h * z + swatch + 44)
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption("Paint the reference: the picture of the world the model is shown")
    font = pygame.font.SysFont(None, 18)
    painting_down = False

    def at(pos):
        x, y = pos[0] // z, pos[1] // z
        return (x, y) if 0 <= x < w and 0 <= y < h else None

    def draw():
        screen.fill(BACKGROUND)
        rgb = PALETTE[painting.image].repeat(z, 0).repeat(z, 1)
        screen.blit(pygame.surfarray.make_surface(rgb.swapaxes(0, 1)), (0, 0))
        for i in range(painting.colours):
            box = pygame.Rect(i * swatch, h * z, swatch, swatch)
            pygame.draw.rect(screen, tuple(int(c) for c in PALETTE[i]), box)
            if i == painting.colour:
                pygame.draw.rect(screen, (255, 255, 255), box, 3)
                pygame.draw.rect(screen, (0, 0, 0), box, 1)
        start = "the painted picture" if painting.from_picture else "the real frames"
        lines = [EDIT_HELP[0], EDIT_HELP[1].format(start) + f"   brush {painting.brush}px"]
        for i, line in enumerate(lines):
            screen.blit(font.render(line, True, FOREGROUND), (6, h * z + swatch + 6 + 18 * i))
        pygame.display.flip()

    draw()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return "quit"
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return "quit"
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_p):
                    return "play"
                if event.key == pygame.K_n:
                    return "new"
                command = event.mod & (pygame.KMOD_CTRL | pygame.KMOD_META)
                if event.key == pygame.K_u or (event.key == pygame.K_z and command):
                    painting.undo()
                elif event.key == pygame.K_o:
                    painting.reset()
                elif event.key == pygame.K_t:
                    painting.from_picture = not painting.from_picture
                elif event.key == pygame.K_LEFTBRACKET:
                    painting.brush = max(1, painting.brush - 1)
                elif event.key == pygame.K_RIGHTBRACKET:
                    painting.brush = min(8, painting.brush + 1)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                x, y = event.pos
                if y >= h * z and y < h * z + swatch:  # the palette
                    painting.colour = min(x // swatch, painting.colours - 1)
                elif (p := at(event.pos)) is not None:
                    if event.button == 3:
                        painting.pick(*p)
                    elif event.button == 1:
                        painting.begin_stroke()
                        if pygame.key.get_pressed()[pygame.K_f]:
                            painting.fill(*p)
                        else:
                            painting.paint(*p)
                            painting_down = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                painting_down = False
            elif (event.type == pygame.MOUSEMOTION and painting_down
                  and (p := at(event.pos)) is not None):
                painting.paint(*p)
            draw()
        time.sleep(0.01)


def timed_step(stream: Stream, keys: np.ndarray) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    frames = stream.step(torch.from_numpy(keys)[None]).cpu().numpy()[0]  # .cpu() waits
    return frames, (time.perf_counter() - t0) * 1000


# --- record: a long scripted rollout ----------------------------------------------


def record(
    model: DiT, out: Path, frames: int, steps: int, seed: int, keys: str = "script",
    scale: int = 4,
) -> None:
    rng = np.random.default_rng(seed)
    prompts = Prompts(rng)
    script = scripted_keys(rng, frames)
    watcher = Watcher()
    pictures, tape, ms = [], [], []
    generated, keys_used, segment_of = [], [], []  # per generated frame
    segment, restarts = 0, [0]
    stream, prompt = new_stream(model, prompts, steps, seed)
    for f in prompt:
        tape.append((Action.NOOP, len(tape) == 0))
        pictures.append(picture(f, tape, "real prompt", scale))
    last = prompt[-1]
    frozen = 0
    i = 0
    while i < frames:
        if keys == "bot":
            pressed = np.full(2, watcher.key(last))
        else:
            pressed = np.pad(script[i : i + 2], (0, max(0, i + 2 - frames)))
        block, took = timed_step(stream, pressed)
        last = block[-1]
        ms.append(took)
        for f, k in zip(block, pressed, strict=True):
            tape.append((int(k), False))
            generated.append(f)
            keys_used.append(int(k))
            segment_of.append(segment)
            pictures.append(picture(f, tape, f"model  frame {i}  {took:.0f} ms/2 frames", scale))
            frozen = frozen + 1 if shows_game_over(f) else 0
        i += 2
        if frozen >= FROZEN_BEFORE_RESTART and i < frames:
            segment += 1
            restarts.append(len(generated))
            stream, prompt = new_stream(model, prompts, steps, seed + segment)
            watcher, last, frozen = Watcher(), prompt[-1], 0
            for j, f in enumerate(prompt):
                tape.append((Action.NOOP, j == 0))
                pictures.append(picture(f, tape, "crashed: new real prompt", scale))

    gif = out.with_suffix(".gif")
    images = [Image.fromarray(p).convert("P", palette=Image.ADAPTIVE, colors=16) for p in pictures]
    images[0].save(gif, save_all=True, append_images=images[1:], duration=33, loop=0)

    generated = np.stack(generated)
    keys_used = np.array(keys_used)
    segment_of = np.array(segment_of)
    # What the engine does with the same keys from the end of each prompt, no obstacles.
    want_alt, want_height = np.empty(len(generated), int), np.empty(len(generated), int)
    for s in np.unique(segment_of):
        idx = np.flatnonzero(segment_of == s)
        engine = play(keys_used[idx], config=NO_OBSTACLES)[1:]
        want_alt[idx], want_height[idx] = altitude_trace(engine), height_trace(engine)
    alt, height = altitude_trace(generated), height_trace(generated)
    crashes = [j for j in range(1, len(generated)) if shows_game_over(generated[j])
               and not shows_game_over(generated[j - 1])]
    summary = follow_summary(want_alt, alt, want_height, height, segment_of, crashes)
    scores = np.array([read_score(f) if read_score(f) is not None else -1 for f in generated])
    summary += "\n" + score_summary(scores, segment_of, crashes)
    timeline(out, keys_used, alt, want_alt, height, want_height, scores, restarts, crashes,
             summary)
    print(f"{len(generated)} generated frames, {segment + 1} runs, {len(crashes)} crashes; "
          f"{np.median(ms):.0f} ms per 2-frame block (median), "
          f"{2000 / np.median(ms):.0f} fps possible")
    print(summary)
    print(f"wrote {gif} and {out.with_name(out.stem + '_timeline.png')}")


def follow_summary(want_alt, alt, want_height, height, segment_of, crashes) -> str:
    """How many jumps and ducks the keys asked for, and how many the model made.

    A jump counts as followed if the model is 4 px up within a frame of when the
    engine is; a duck if the sprite is duck-height within a frame. Requests after a
    crash in the same run are skipped: a crashed dino rightly ignores the keys.
    """
    crash_seg = {segment_of[c]: c for c in crashes}
    jumps = [j for j in range(1, len(alt)) if want_alt[j] >= 4 > want_alt[j - 1]]
    ducks = [j for j in range(1, len(alt)) if want_height[j] < 10 <= want_height[j - 1]]

    def live(j):
        return j < crash_seg.get(segment_of[j], len(alt))

    def near(trace, j, ok):
        return any(ok(trace[k]) for k in range(max(0, j - 1), min(len(trace), j + 2)))

    jumps, ducks = [j for j in jumps if live(j)], [j for j in ducks if live(j)]
    jumped = sum(near(alt, j, lambda a: a >= 4) for j in jumps)
    ducked = sum(near(height, j, lambda h: 0 < h < 10) for j in ducks)
    return (f"jumps asked for {len(jumps)}, made within a frame {jumped}; "
            f"ducks asked for {len(ducks)}, made within a frame {ducked}")


def score_summary(scores, segment_of, crashes) -> str:
    """How the score read off the frames behaves: it should only ever rise."""
    crash_seg = {segment_of[c]: c for c in crashes}
    live = np.array([j < crash_seg.get(segment_of[j], len(scores)) for j in range(len(scores))])
    readable = (scores >= 0) & live
    pairs = [(scores[j - 1], scores[j]) for j in range(1, len(scores))
             if readable[j] and readable[j - 1] and segment_of[j] == segment_of[j - 1]]
    back = sum(b < a for a, b in pairs)
    leaps = sum(b - a > 3 for a, b in pairs)
    return (f"score: readable in {readable.sum() / max(live.sum(), 1):.0%} of live frames; "
            f"of {len(pairs)} consecutive readings, went backwards {back}, leapt by more than "
            f"3 {leaps}")


def timeline(out, keys, alt, want_alt, height, want_height, scores, restarts, crashes,
             summary) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(keys)
    fig, axes = plt.subplots(4, 1, figsize=(max(12, n / 40), 8), sharex=True,
                             gridspec_kw={"height_ratios": [1, 3, 2, 2]})
    for k, name in ((Action.JUMP, "JUMP"), (Action.DUCK, "DUCK")):
        axes[0].fill_between(range(n), 0, keys == k, step="mid", label=name,
                             color=np.array(KEY_COLORS[k]) / 255)
    axes[0].set_yticks([])
    axes[0].legend(loc="upper right", ncol=2, fontsize=8)
    axes[0].set_title(summary, fontsize=9)
    axes[1].plot(want_alt, "--", color="0.6", label="engine, same keys, no obstacles")
    axes[1].plot(np.where(alt < 0, np.nan, alt), color="black", label="model (read from frames)")
    axes[1].set_ylabel("altitude, px")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].plot(want_height, "--", color="0.6")
    axes[2].plot(np.where(height < 0, np.nan, height), color="black")
    axes[2].set_ylabel("sprite height, px\n12 stand / 7 duck")
    axes[3].plot(np.where(scores < 0, np.nan, scores), ".", ms=2, color="black")
    axes[3].set_ylabel("score read\nfrom frames")
    axes[3].set_xlabel("generated frame (30 per second)")
    for ax in axes:
        for r in restarts[1:]:
            ax.axvline(r, color=np.array(RESTART_COLOR) / 255, lw=1)
        for c in crashes:
            ax.axvline(c, color="black", lw=0.8, ls=":")
    fig.tight_layout()
    fig.savefig(out.with_name(out.stem + "_timeline.png"), dpi=110)
    plt.close(fig)


# --- the window -------------------------------------------------------------------


RESTART_DELAY_FRAMES = 12  # as in games.dino.play: a jump held as you die won't restart
CLEAR_RUNWAY = 64  # px in front of the dino a window prompt starts empty: ~1 s at speed 2


def interactive(model: DiT, steps: int, scale: int, fps: int, seed: int,
                spec: GameSpec | None = None, prompt_frames: int = PROMPT_FRAMES) -> None:
    """The window, in one thread.

    Each block is started just after the previous block's first frame goes up, with
    the key held then -- or tapped since the last block started -- and made a model
    pass at a time (`Stream.work`) between frame deadlines while that block's two
    frames are on screen. Starting any earlier would run ahead of the screen: blocks
    take ~50 ms and show for 67, so frames would pile up and every key would land later
    the longer you played (measured: 0.9 s behind after 15 s). A worker thread was
    also tried and lost: woken by the drawing loop every frame, it took 63 ms a block
    instead of 50.
    """
    import sys

    try:
        import pygame
    except ImportError:
        sys.exit("Playing needs pygame-ce. Install it with:  pip install -e '.[play]'")

    spec = spec or game_for(model)
    tapped = None  # a key pressed since the last block began, even if already let go

    def read_key() -> int:
        nonlocal tapped
        key = spec.held(pygame, pygame.key.get_pressed())
        if spec.combine is not None:
            key = int(spec.combine(key, tapped))
        else:
            key = int(key if key is not None else tapped if tapped is not None else 0)
        tapped = None
        return key

    rng = np.random.default_rng(seed)
    prompts = spec.prompts(rng)
    pygame.init()
    clock = pygame.time.Clock()
    runs = 0
    # A model with a reference is shown a picture of its world. It starts as a real
    # frame of the level and can be painted over in the editor (E) before playing.
    has_reference = model.config.reference
    pt = model.config.patching.patch_t
    if not (pt <= prompt_frames <= PROMPT_FRAMES and prompt_frames % pt == 0):
        raise SystemExit(f"--prompt-frames must be a multiple of {pt} up to {PROMPT_FRAMES}")
    real = prompts.next(spec.clear)  # (frames, keys) of a real start
    painting: Painting | None = None

    def build() -> tuple[Stream, np.ndarray]:
        if not has_reference:
            return start_stream(model, *real, steps, seed + runs), real[0]
        if painting.from_picture:  # the painted picture alone: nothing else given
            return (start_stream(model, None, None, steps, seed + runs, painting.image),
                    painting.image[None])
        f, a = real[0][:prompt_frames], real[1][:prompt_frames - 1]
        return start_stream(model, f, a, steps, seed + runs, painting.image), f

    def edit() -> bool:
        """The paint window until Enter (True) or quit (False); N swaps the world."""
        nonlocal real, painting
        while True:
            if painting is None:
                painting = Painting(real[0][0])
            choice = edit_reference(pygame, painting)
            if choice == "new":
                real, painting = prompts.next(spec.clear), None
                continue
            return choice == "play"

    if has_reference and not edit():
        pygame.quit()
        return
    stream, prompt = build()
    tape: list[tuple[int, bool]] = []
    first = picture(prompt[-1], [(0, False)], "", scale, spec)
    play_size = (first.shape[1], first.shape[0])
    screen = pygame.display.set_mode(play_size)
    pygame.display.set_caption(f"{spec.name}, as the model imagines it")
    help_note = "R: restart  E: edit picture  N: new world" if has_reference else "R: restart"

    def show(rgb):
        screen.blit(pygame.surfarray.make_surface(rgb.swapaxes(0, 1)), (0, 0))
        pygame.display.flip()

    def play_prompt():
        for i, f in enumerate(prompt):
            tape.append((0, i == 0))
            show(picture(f, tape, "real prompt" if len(prompt) > 1 else "your picture", scale,
                         spec))
            clock.tick(fps)

    frame_time = 1 / fps
    play_prompt()
    queue: list[tuple[np.ndarray, int]] = []  # frames made, waiting for their moment
    job = None
    job_key, job_start, took = 0, 0.0, 0.0
    over = 0  # frames of GAME OVER shown in a row
    next_show = time.perf_counter()
    running = True
    while running:
        restart = editing = new_world = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_e and has_reference:
                    editing = True
                elif event.key == pygame.K_n:
                    new_world = True
                elif event.key == pygame.K_r or (
                        over >= RESTART_DELAY_FRAMES
                        and event.key in (pygame.K_SPACE, pygame.K_UP, pygame.K_RETURN)):
                    restart = True
                elif spec.tapped(pygame, event.key) is not None:
                    new = spec.tapped(pygame, event.key)
                    tapped = spec.combine(tapped, new) if spec.combine and tapped else new
        if not running:
            break
        if restart or editing or new_world:
            runs += 1
            if not has_reference:
                stream, prompt = new_stream(model, prompts, steps, seed + runs, spec.clear)
            else:
                if new_world:
                    real, painting = prompts.next(spec.clear), None
                if (new_world or editing) and not edit():
                    break
                stream, prompt = build()
                screen = pygame.display.set_mode(play_size)
            play_prompt()
            queue.clear()
            job, over, tapped = None, 0, None
            next_show = time.perf_counter()
            continue
        now = time.perf_counter()
        if queue and now >= next_show:
            frame, key = queue.pop(0)
            tape.append((key, False))
            over = over + 1 if spec.crashed(frame) else 0
            note = ("GAME OVER: Space to restart" if over >= RESTART_DELAY_FRAMES
                    else f"{took:.0f} ms / 2 frames   {help_note}")
            show(picture(frame, tape, note, scale, spec))
            next_show = max(next_show + frame_time, now)
            continue
        if job is None and len(queue) <= 1:
            job_key, job_start = read_key(), now
            job = stream.work(torch.tensor([[job_key, job_key]]))
        if job is not None and (not queue or next_show - now > PASS_HEADROOM):
            try:
                frames = next(job)
            except StopIteration:
                job = None  # the cache pass is done; the next block can start
            else:
                if frames is not None:  # final, before the cache pass: show them now
                    took = (time.perf_counter() - job_start) * 1000
                    queue.extend((f, job_key) for f in frames.cpu().numpy()[0])
            continue
        time.sleep(max(0.0, min(next_show - now, 0.002)))
    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a world model: dino, the explorer or "
                                                 "the run-and-gun.")
    parser.add_argument("checkpoint", nargs="?", default=None,
                        help="a checkpoint, exported weights or URL; default: the released weights")
    parser.add_argument("--record", type=Path, help="write <name>.gif and a timeline; no window")
    parser.add_argument("--frames", type=int, default=600, help="frames to generate with --record")
    parser.add_argument("--keys", choices=("script", "bot"), default="script",
                        help="with --record: a fixed timetable, or a player watching the frames")
    parser.add_argument("--steps", type=int, default=4, help="sampling steps per two frames")
    default_device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--scale", type=int, default=4, help="screen pixels per game pixel")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    from games.registry import MIX

    parser.add_argument("--game", choices=MIX,
                        help="which game to play, for a 20-key controller model (default: "
                             "the one it trained on, if one, else the explorer)")
    parser.add_argument("--theme", default=None,
                        help="classic, random, or one run-and-gun biome (jungle); default: "
                             "the look the model trained on, else classic")
    parser.add_argument("--prompt-frames", type=int, default=PROMPT_FRAMES,
                        help="real frames a game starts from (2-8, even); a model with a "
                             "reference started from its painted picture uses that alone")
    parser.add_argument("--prompts", choices=("explore", "gunner"),
                        help="start from another game's real frames (keys translated): "
                             "e.g. an explorer model on the run-and-gun")
    args = parser.parse_args()

    model = load(args.checkpoint, args.device)
    if args.record:
        if game_for(model) is not DINO:
            raise SystemExit("--record measures dino; for the explorer use "
                             "python -m tiny_world_model.explore_eval")
        record(model, args.record, args.frames, args.steps, args.seed, args.keys, args.scale)
    else:
        theme = args.theme or getattr(model, "trained_look", None)
        theme = "classic" if theme in (None, "random") and args.theme is None else theme
        spec = game_for(model, args.game, theme)
        if args.prompts and args.prompts != spec.name:
            source = {"explore": EXPLORE, "gunner": GUNNER}[args.prompts]
            if (source.name, spec.name) not in KEY_TRANSLATIONS:
                raise SystemExit(f"can't prompt a {spec.name} model with {source.name} frames")
            spec = dataclasses.replace(spec, prompts=borrowed_prompts(source, spec),
                                       name=f"{spec.name} model on {source.name} frames")
        interactive(model, args.steps, args.scale, args.fps, args.seed, spec, args.prompt_frames)


if __name__ == "__main__":
    main()
