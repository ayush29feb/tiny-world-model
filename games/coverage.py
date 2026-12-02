"""What the training clips actually show: for each game in the mix, how many clips
contain each event (a shot fired, a kill, a life lost, treasure taken, ...).

    python -m games.coverage                      # every game in the mix, 600 clips each
    python -m games.coverage --games gunner --clips 2000 --json out.json
    python -m games.coverage --games dungeon --look classic --clips 3000

    python -m games.coverage --games dungeon --look classic --hold-a 0.5 \
        --keep "other=0.15,kill=0.5,gem taken=1,life lost=1,GAME OVER=1,come back=1"

The clips are `games.mixed.game_clips`' own stream, unchanged (same seed, same clips),
recorded with `watch`: the game's state is compared before and after each of the 32
recorded steps, and `games.events` names what changed. `--keep` and `--hold-a` measure
the stream as a run that sets them trains on. Pure numpy, like the rest of games/.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import get_context

from games import mixed as M
from games.events import NAMES


def game_events(name: str, seed: int = 0, clips: int = 600, clip_len: int = 32,
                random_keys: float = 0.5, look: str = "random",
                keep: dict[str, float] | None = None, hold_a: float = 0.0,
                ) -> list[tuple[M.Clip, tuple[frozenset[str], ...]]]:
    """`clips` clips of `name` exactly as the training stream makes them (in `look`,
    with `keep` and `hold_a` if given), each with one set of events per recorded step."""
    stream = M.game_clips(name, seed, clip_len, random_keys, look=look, keep=keep,
                          hold_a=hold_a, watch=True)
    return [(clip, clip.log) for clip in (next(stream) for _ in range(clips))]


def summarise(name: str, clips: list[tuple[M.Clip, list[set[str]]]]) -> list[dict]:
    """Per event: share of clips with it (all / bot / random keys), and how often."""
    n = len(clips)
    bot = [c for c in clips if not c[0].random]
    rnd = [c for c in clips if c[0].random]
    names = sorted({e for _, log in clips for s in log for e in s})
    rows = []
    for e in names:
        has = lambda cs, e=e: sum(any(e in s for s in log) for _, log in cs)  # noqa: E731
        steps = sum(e in s for _, log in clips for s in log)
        rows.append({
            "game": name, "event": NAMES.get(e, e), "raw": e,
            "clips": has(clips) / n,
            "bot": has(bot) / max(len(bot), 1), "random": has(rnd) / max(len(rnd), 1),
            "per_clip": steps / n,
        })
    rows.sort(key=lambda r: -r["clips"])
    return rows


def _run(args):
    name, seed, clips, look, keep, hold_a = args
    return summarise(name, game_events(name, seed, clips, look=look, keep=keep,
                                       hold_a=hold_a))


def parse_keep(text: str | None) -> dict[str, float] | None:
    """"other=0.15,kill=0.5,gem taken=1" -> {"other": 0.15, "kill": 0.5, ...}"""
    if not text:
        return None
    pairs = (item.rsplit("=", 1) for item in text.split(","))
    return {k.strip(): float(v) for k, v in pairs}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--games", default="all", help='"all" or e.g. "explore+gunner"')
    p.add_argument("--clips", type=int, default=600, help="clips per game")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--look", default="random",
                   help='every world in this look, e.g. "classic" (default: the mix\'s random)')
    p.add_argument("--keep", help='keep rates by event, e.g. "other=0.15,kill=0.5,gem taken=1"')
    p.add_argument("--hold-a", type=float, default=0.0,
                   help="random keys hold A through this share of d-pad holds")
    p.add_argument("--json", help="also write every row here")
    a = p.parse_args()
    names = M.parse(a.games)
    with get_context("spawn").Pool(min(len(names), 8)) as pool:
        keep = parse_keep(a.keep)
        tables = pool.map(_run, [(n, a.seed, a.clips, a.look, keep, a.hold_a) for n in names])
    for name, rows in zip(names, tables, strict=True):
        print(f"\n## {name}, {a.look} look ({a.clips} clips: half bot, half random keys)\n")
        print("| event | clips with it | bot clips | random-key clips | per clip |")
        print("|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['event']} | {r['clips']:.1%} | {r['bot']:.1%} | {r['random']:.1%} "
                  f"| {r['per_clip']:.2f} |")
    if a.json:
        with open(a.json, "w") as f:
            json.dump([r for rows in tables for r in rows], f, indent=1)


if __name__ == "__main__":
    main()
