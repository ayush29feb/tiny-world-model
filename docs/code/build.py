"""Build docs/code/index.html from template.html, filling {{name}} with real source.

Run from the repo root after changing code the walkthrough quotes:

    python docs/code/build.py

Each excerpt is pulled by function name (docstrings dropped), so the page never
holds a hand-copied snippet. [[SHA]] becomes the current commit.
"""

import ast
import html
import inspect
import re
import subprocess
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, ".")

import games.dino.dataset as dd  # noqa: E402
import games.dino.game as dg  # noqa: E402
import games.explore.game as eg  # noqa: E402
import tiny_world_model.dit as dit  # noqa: E402
import tiny_world_model.flow as fl  # noqa: E402
import tiny_world_model.tokenizer as tk  # noqa: E402
import tiny_world_model.train as tr  # noqa: E402
import tiny_world_model.web as web  # noqa: E402


def source(obj) -> str:
    """obj's source without its docstring, everything else exactly as written."""
    src = textwrap.dedent(inspect.getsource(obj))
    body = ast.parse(src).body[0].body
    first = body[0] if body else None
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
            and isinstance(first.value.value, str):
        lines = src.splitlines()
        del lines[first.lineno - 1 : first.end_lineno]
        src = "\n".join(lines)
    return src.rstrip() + "\n"


def lines_of(obj, start: str, end: str | None = None) -> str:
    """obj's source from the first line matching `start` up to, not including, the
    first later line matching `end` (or to the end)."""
    src = textwrap.dedent(inspect.getsource(obj)).splitlines()
    i = next(k for k, line in enumerate(src) if re.search(start, line))
    j = len(src)
    if end is not None:
        j = next(k for k in range(i + 1, len(src)) if re.search(end, src[k]))
    return textwrap.dedent("\n".join(src[i:j])).rstrip() + "\n"


SNIPPETS = {
    "dino_step": source(dg.DinoGame.step),
    "explore_hash": source(eg._mix),
    "dataset_iter": source(dd.DinoClips.__iter__),
    "patchify": source(tk.patchify),
    "encode": lines_of(tk.encode, r"if channels == 1:"),
    "mask": source(dit.block_causal_mask),
    "rope": source(dit.apply_rope),
    "block": source(dit.Block.forward),
    "dit_forward": lines_of(dit.DiT.forward, r"x = self.embed\(tokens\)", r"elif actions is not")
    + "    ...\n"
    + lines_of(dit.DiT.forward, r"mask = self.causal_mask"),
    "to_velocity": source(dit.to_velocity),
    "shift": source(fl.shift_t),
    "vloss": source(fl._velocity_loss),
    "work": lines_of(fl.Stream.work, r"x = torch.randn\("),
    "commit": source(fl.Stream._commit),
    "train_step": lines_of(tr.train, r"for step in range\(start, cfg.steps\):",
                           r"window_loss \+= loss.detach"),
    "ema": source(tr.ema_decay_at) + "\n" + source(tr._update_ema),
    "roll": source(web.RollGraph.forward),
    "blockgraph": lines_of(web.BlockGraph.forward, r"mask = torch.cat", r"new_k.append"),
}


def render(code: str) -> str:
    """HTML-escape, with comments wrapped so the page can grey them out."""
    out = []
    for line in code.splitlines():
        m = re.search(r"(^|\s)#", line)
        if m and line.count('"') % 2 == 0:
            k = m.start() + (1 if m.group(1) else 0)
            comment = html.escape(line[k:], quote=False)
            out.append(html.escape(line[:k], quote=False) + f'<span class="c">{comment}</span>')
        else:
            out.append(html.escape(line, quote=False))
    return "\n".join(out)


def main() -> None:
    here = Path(__file__).parent
    template = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "template.html"
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: render(SNIPPETS[m.group(1)]),
                  template.read_text()).replace("[[SHA]]", sha)
    (here / "index.html").write_text(page)
    print(f"wrote {here / 'index.html'} at {sha}: {len(SNIPPETS)} excerpts")


if __name__ == "__main__":
    main()
