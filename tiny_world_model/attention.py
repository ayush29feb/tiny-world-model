"""Attention maps of a rollout: where the model looks when it makes each block.

    python -m tiny_world_model.attention CHECKPOINT [--keys there-and-back] [--port 8770]
    python -m tiny_world_model.attention CHECKPOINT --export docs/attention

rolls the model forward from a real prompt (`record_rollout`), then serves a viewer
at http://localhost:8770: pick a block, a sampling pass, a layer and a head, click a
token of the frame being made, and see how its attention spreads over the blocks the
model can see.

How the maps are computed. `Stream` makes a block with a KV cache: 4 Euler passes
over the new block's 96 tokens against the cached keys and values of the past, then
one pass at t = 1 to cache it. `record_rollout` runs that same loop (same noise, same
frames -- tested) and keeps each block's own keys and values and each pass's input.
`block_attention` is `DiT.forward_block` with the attention probabilities written
out instead of fused away, run against the cache exactly as it stood. Its velocity
matches the rollout's own (tested), so the maps are the ones the rollout used.

Why not one plain forward over the 16-block window: once the window slides, a cached
block's keys and values from layer 2 up still carry what it saw when it was made,
including blocks that have since left the window. A fresh forward over the window
recomputes them without that and differs (by ~1e-3 in velocity here). Through the
cache, the model's reach is longer than its window.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from tiny_world_model.dit import DiT, apply_rope, gate, modulate, rope_tables, to_velocity
from tiny_world_model.flow import sampling_times
from tiny_world_model.tokenizer import decode, encode, snap

KV = list[tuple[torch.Tensor, torch.Tensor]]  # per layer: (B, heads, tokens, head_dim) x 2


@torch.no_grad()
def block_attention(
    model: DiT, tokens: torch.Tensor, t: torch.Tensor, frame_actions: torch.Tensor | None,
    past: KV | None, position: int,
) -> tuple[torch.Tensor, KV, torch.Tensor]:
    """`DiT.forward_block`, also returning the attention probabilities:
    (B, depth, heads, hw, past + hw), the past's keys first, then the block's own."""
    c = model.config
    if not c.causal or c.attention != "full" or c.positions != "rope":
        raise ValueError("attention maps need a block-causal, full-attention RoPE model")
    _, gh, gw = c.grid
    heads, head_dim = c.heads, c.dim // c.heads
    x = model.embed(tokens)
    b, n, d = x.shape
    if c.actions:
        null = torch.full((b, c.patching.patch_t), c.actions, device=x.device)
        per_frame = null if frame_actions is None else frame_actions.long()
        x = x + model.action_embed(per_frame).sum(dim=1, keepdim=True).to(x.dtype)
    cos, sin = rope_tables((1, gh, gw), head_dim, c.rope_theta, offset=position)
    rope = (cos.to(x.device, x.dtype), sin.to(x.device, x.dtype))
    cond = model.time(t)[:, None]
    new, probs = [], []
    for i, blk in enumerate(model.blocks):
        shift1, scale1, gate1, shift2, scale2, gate2 = blk.modulation(cond).chunk(6, dim=-1)
        h = modulate(blk.norm1(x), shift1, scale1)
        parts = blk.qkv(h).reshape(b, n, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
        qk = apply_rope(parts[:2], *rope)
        q, k, v = qk[0], qk[1], parts[2]
        keys, values = (k, v) if past is None else (
            torch.cat([past[i][0], k], dim=2), torch.cat([past[i][1], v], dim=2))
        p = ((q @ keys.transpose(-1, -2)) / math.sqrt(head_dim)).softmax(dim=-1)
        probs.append(p)
        out = (p @ values).transpose(1, 2).reshape(b, n, d)
        x = x + gate(gate1, blk.proj(out))
        x = x + gate(gate2, blk.mlp(modulate(blk.norm2(x), shift2, scale2)))
        new.append((k, v))
    shift, scale = model.final_modulation(cond).chunk(2, dim=-1)
    out = model.out(modulate(model.final_norm(x), shift, scale))
    if c.predict == "data":
        out = to_velocity(out, tokens, t[:, None, None])
    return out, new, torch.stack(probs, dim=1)


@dataclass
class Rollout:
    """A rollout and everything needed to recompute any of its passes.

    frames: (F, H, W) the prompt then the generated frames. per_frame: (F,) the key
    that produced each frame (the null action for the first). passes[k] lists, for
    tubelet-frame k, the (t, input tokens, velocity) of each model pass that made it:
    the Euler steps, then the caching pass at t = 1 (velocity None). Prompt blocks
    have only the caching pass. kv[k] is tubelet-frame k's own keys and values,
    from its caching pass; the cache any pass saw is the last `window - 1` of them.
    """

    frames: np.ndarray
    per_frame: np.ndarray
    prompt_blocks: int
    window: int
    passes: list[list[tuple[float, torch.Tensor, torch.Tensor | None]]] = field(
        default_factory=list)
    kv: list[KV] = field(default_factory=list)

    def past(self, block: int) -> KV | None:
        """The cache as it stood when tubelet-frame `block` was made."""
        first = max(0, block - (self.window - 1))
        if first == block:
            return None
        return [(torch.cat([self.kv[j][i][0] for j in range(first, block)], dim=2),
                 torch.cat([self.kv[j][i][1] for j in range(first, block)], dim=2))
                for i in range(len(self.kv[first]))]

    def frame_actions(self, block: int, pt: int) -> torch.Tensor:
        return torch.from_numpy(self.per_frame[block * pt : (block + 1) * pt])[None]


@torch.no_grad()
def record_rollout(
    model: DiT, prompt_frames: np.ndarray, prompt_actions: np.ndarray, keys: np.ndarray,
    steps: int = 4, seed: int = 0, shift: float = 3.0,
) -> Rollout:
    """Roll forward exactly as `flow.Stream` does -- same cache, same noise, same
    frames -- keeping each pass's input and each block's keys and values.
    `keys` (2 * blocks,) are the keys for the generated frames."""
    c = model.config
    gt, gh, gw = c.grid
    pt, hw = c.patching.patch_t, gh * gw
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    times = sampling_times(steps, shift, device)
    per_frame = np.array([c.actions, *np.asarray(prompt_actions).tolist(),
                          *np.asarray(keys).tolist()], np.int64)
    rec = Rollout(frames=prompt_frames.copy(), per_frame=per_frame,
                  prompt_blocks=len(prompt_frames) // pt, window=gt)
    ones = torch.ones(1, device=device)

    def commit(x: torch.Tensor, block: int) -> None:
        fa = rec.frame_actions(block, pt).to(device) if c.actions else None
        _, kv = model.forward_block(x, ones, fa, rec.past(block), block)
        rec.kv.append(kv)

    tokens = encode(torch.from_numpy(prompt_frames)[None].to(device), c.patching, c.channels,
                    c.colors)
    for j in range(rec.prompt_blocks):
        x = tokens[:, j * hw : (j + 1) * hw]
        rec.passes.append([(1.0, x.cpu(), None)])
        commit(x, j)
    made = [prompt_frames]
    for block in range(rec.prompt_blocks, rec.prompt_blocks + len(keys) // pt):
        fa = rec.frame_actions(block, pt).to(device) if c.actions else None
        past = rec.past(block)
        x = torch.randn(1, hw, c.token_dim, generator=gen, device=device)
        passes = []
        for t, t_next in zip(times[:-1], times[1:], strict=True):
            v, _ = model.forward_block(x, t.expand(1), fa, past, block)
            passes.append((float(t), x.cpu(), v.cpu()))
            x = x + (t_next - t) * v
        x = snap(x, c.colors)
        passes.append((1.0, x.cpu(), None))
        rec.passes.append(passes)
        made.append(decode(x, pt, c.height, c.width, c.patching, c.channels,
                           c.colors).cpu().numpy()[0])
        commit(x, block)
    rec.frames = np.concatenate(made)
    return rec


@torch.no_grad()
def pass_attention(model: DiT, rec: Rollout, block: int, step: int):
    """Attention of tubelet-frame `block` at its pass `step` (the last is the caching
    pass). Returns (probs (depth, heads, hw, keys), first, velocity): keys cover
    tubelet-frames `first` .. `block` of the cache that pass saw, then its own."""
    device = next(model.parameters()).device
    c = model.config
    t, x, _ = rec.passes[block][step]
    fa = rec.frame_actions(block, c.patching.patch_t).to(device) if c.actions else None
    v, _, probs = block_attention(model, x.to(device), torch.full((1,), t, device=device),
                                  fa, rec.past(block), block)
    return probs[0], max(0, block - (rec.window - 1)), v[0]


# --- the viewer ------------------------------------------------------------------

PRESETS = {
    "there-and-back": [4] * 16 + [0] * 4 + [3] * 16 + [0] * 4,  # right 4 tiles, back
    "around": [4] * 8 + [2] * 8 + [3] * 8 + [1] * 8 + [0] * 8,  # a square
}


STATIC_PASSES = (0, 3, 4)  # exported: the first Euler step, the last, the caching pass
LEVELS = 15  # 4-bit values in exported maps


def viewer_meta(model: DiT, rec: Rollout, passes: tuple[int, ...] | None = None) -> dict:
    """What the viewer needs besides the maps. passes[k] lists [t, pass index] for each
    pass of tubelet-frame k the viewer can show: all of them, or those in `passes`
    (a prompt block has only its caching pass, the last)."""
    import base64

    c = model.config

    def shown(ps: list) -> list:
        last = len(ps) - 1
        keep = range(len(ps)) if passes is None else sorted(
            {i if i < last else last for i in passes if i <= last} | {last})
        return [[ps[i][0], i] for i in keep]

    meta = {
        "height": c.height, "width": c.width, "channels": c.channels,
        "grid": list(c.grid), "patch": [c.patching.patch_t, c.patching.patch_h,
                                          c.patching.patch_w],
        "depth": c.depth, "heads": c.heads, "prompt_blocks": rec.prompt_blocks,
        "blocks": len(rec.passes),
        "frames": base64.b64encode(rec.frames.astype(np.uint8).tobytes()).decode(),
        "per_frame": rec.per_frame.tolist(),
        "passes": [shown(ps) for ps in rec.passes],
        "keys": ["NOOP", "UP", "DOWN", "LEFT", "RIGHT"] if c.actions == 5
        else ["NOOP", "JUMP", "DUCK"][: c.actions],
    }
    if c.channels > 1:
        from games.palette import PALETTE
        meta["palette"] = PALETTE.tolist()
    return meta


def encode_maps(probs: np.ndarray, first: int, hw: int) -> bytes:
    """A pass's maps for the static viewer, gzipped: int32 first, count, keys; float16
    each row's largest weight; then each weight as 4 bits, sqrt(w / row max) * 15,
    two to a byte. 4 bits keep what the viewer draws (it shows sqrt(w / max)) and get
    each block's share of a row right to ~1% (99th percentile), at ~1/12 the size of
    8 bits gzipped -- the maps are too spread out for keeping only the top keys."""
    import gzip

    depth, heads, rows, keys = probs.shape
    peak = probs.max(axis=-1, keepdims=True)
    q = np.round(LEVELS * np.sqrt(probs / peak)).astype(np.uint8)
    packed = (q[..., 0::2] << 4) | q[..., 1::2]
    head = np.array([first, keys // hw, keys], np.int32).tobytes()
    return gzip.compress(head + peak.astype(np.float16).tobytes() + packed.tobytes(), 9)


def decode_maps(data: bytes) -> tuple[np.ndarray, int]:
    """The inverse of `encode_maps`, up to the 4-bit rounding; used by the tests."""
    import gzip

    raw = gzip.decompress(data)
    first, _, keys = np.frombuffer(raw[:12], np.int32)
    rest = raw[12:]
    rows = len(rest) // (2 + keys // 2)
    peak = np.frombuffer(rest[: 2 * rows], np.float16).astype(np.float32)
    packed = np.frombuffer(rest[2 * rows :], np.uint8).reshape(rows, keys // 2)
    q = np.empty((rows, keys), np.float32)
    q[:, 0::2], q[:, 1::2] = packed >> 4, packed & 15
    return (q / LEVELS) ** 2 * peak[:, None], int(first)


def export(model: DiT, rec: Rollout, out: Path, passes: tuple[int, ...] = STATIC_PASSES) -> None:
    """Write the viewer as static files for the site: index.html, data/meta.json and
    one data/b<block>_p<pass>.bin per pass shown, fetched only when looked at."""
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    meta = viewer_meta(model, rec, passes)
    hw = model.config.grid[1] * model.config.grid[2]
    total = 0
    for block, shown in enumerate(meta["passes"]):
        for _, i in shown:
            probs, first, _ = pass_attention(model, rec, block, i)
            data = encode_maps(probs.float().cpu().numpy(), first, hw)
            (out / "data" / f"b{block}_p{i}.bin").write_bytes(data)
            total += len(data)
    (out / "data" / "meta.json").write_text(json.dumps(meta))
    page = (Path(__file__).parent / "attention.html").read_text()
    marker = "<!-- static -->"
    if marker not in page:
        raise RuntimeError(f"attention.html has lost its {marker} marker")
    page = page.replace(marker, '<script>window.ATTN_DATA = "data/";</script>\n'
                        '<p class="back"><a href="../">&larr; tiny-world-model</a> · '
                        '<a href="../explore-notes/#attention">what these show</a></p>')
    (out / "index.html").write_text(page)
    print(f"wrote {out}: {sum(len(s) for s in meta['passes'])} maps, {total / 1e6:.1f} MB")


def serve(model: DiT, rec: Rollout, port: int) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    c = model.config
    page = Path(__file__).parent / "attention.html"  # read per request: edits show on reload
    meta_bytes = json.dumps(viewer_meta(model, rec)).encode()
    cache: dict[tuple[int, int], bytes] = {}

    def attention_bytes(block: int, step: int) -> bytes:
        if (block, step) not in cache:
            if len(cache) > 24:
                cache.pop(next(iter(cache)))
            probs, first, _ = pass_attention(model, rec, block, step)
            head = np.array([first, probs.shape[-1] // (c.grid[1] * c.grid[2])], np.int32)
            cache[(block, step)] = head.tobytes() + probs.cpu().numpy().astype(np.float16).tobytes()
        return cache[(block, step)]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path in ("/", "/index.html"):
                body, kind = page.read_bytes(), "text/html; charset=utf-8"
            elif url.path == "/meta":
                body, kind = meta_bytes, "application/json"
            elif url.path == "/attn":
                body = attention_bytes(int(q["b"]), int(q["p"]))
                kind = "application/octet-stream"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"attention viewer: http://localhost:{port}  (Ctrl-C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> None:
    from tiny_world_model.play import load

    parser = argparse.ArgumentParser(description="See where the model looks during a rollout.")
    parser.add_argument("checkpoint")
    parser.add_argument("--keys", default="there-and-back",
                        help=f"{', '.join(PRESETS)}, or 'random'")
    parser.add_argument("--frames", type=int, default=40, help="frames to generate (random keys)")
    parser.add_argument("--seed", type=int, default=3,
                        help="which real prompt to start from (3: open both ways)")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--export", type=Path,
                        help="write a static viewer here (e.g. docs/attention) instead")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()
    model = load(args.checkpoint, args.device)
    if model.config.actions != 5:
        raise SystemExit("the viewer's prompts and key presets are the explorer's")
    from games.explore.rollout import random_keys
    from tiny_world_model.explore_eval import prompt_state

    rng = np.random.default_rng(args.seed)
    _, shown, prompt_keys = prompt_state(rng)
    if args.keys == "random":
        keys = random_keys(rng, args.frames, mean_hold=8.0)
    else:
        keys = np.array(PRESETS[args.keys], np.int64)
    rec = record_rollout(model, shown, prompt_keys, keys, seed=args.seed)
    if args.export:
        export(model, rec, args.export)
    else:
        serve(model, rec, args.port)


if __name__ == "__main__":
    main()
