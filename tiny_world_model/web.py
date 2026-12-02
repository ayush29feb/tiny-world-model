"""Export the playable model for the browser, and a reference of how the browser runs it.

    python -m tiny_world_model.web [WEIGHTS] docs/play/model    # default: released weights
    python -m tiny_world_model.web CKPT                         # explorer: docs/explore/model,
                                                                # run-and-gun: docs/gunner/model

writes, for ONNX Runtime Web:

- `model.onnx`: one Euler step of one tubelet-frame (96 tokens) against a fixed-size
  KV cache. Inputs: the noisy tokens `x`, flow time `t`, step size `dt`, the two
  frames' keys, this tubelet-frame's RoPE `cos`/`sin`, the cache `past_k`/`past_v`
  and an additive `bias` that hides cache slots not yet filled. Outputs: `x_next`
  (x + dt * velocity), `x_sign` (x_next thresholded to +-1: the finished frames
  after the last step) and this tubelet-frame's own `new_k`/`new_v`. Doing the
  update in the graph keeps x on the GPU between steps; reading the velocity back
  to JavaScript each step cost a round trip per step (75 ms a block, not 66).
- `roll.onnx`: no weights; drops the oldest tubelet-frame from the cache and appends
  the new one. With both graphs' tensors left on the GPU, the 35 MB cache never
  crosses to JavaScript -- only the finished frames do.
- `meta.json`: the shapes and constants the page needs, and which pixels the GAME
  OVER message lights (the page reads crashes off the frames, like
  `measure.shows_game_over`).
- `prompts.bin` / `prompts.json` (see `load_prompts`): real starting points -- 8
  frames of a bot's game, packed (dino: 8 pixels a byte; colour games: 2) -- and the keys.
- `weights-<i>.bin`, only for a model too big for one file: GitHub refuses files over
  100 MB, so the weights of a larger model (the 512-wide run-and-gun: 116 MB in float16)
  go into ONNX external-data files of at most `MAX_FILE` bytes, listed in `meta.json`
  `weights`; the page hands them to ONNX Runtime as `externalData`.

The weights are stored as float16 and cast to float32 when the session loads (ONNX
Runtime folds the casts away), so the download is half the size and the arithmetic
is unchanged: these weights came from the float16 release in the first place.

Why a fixed-size cache: WebGPU wants static shapes, and the cache in `flow.Stream`
grows from empty to 15 tubelet-frames. Here it is always 15 slots wide; slots that
are not filled yet get -1e9 in `bias`, so softmax gives them no weight. Filled slots
are always the last ones, because the roll shifts everything left.

`OnnxStream` is the play loop written the way the page runs it -- the spec for the
JavaScript -- and the tests check it gives exactly the frames `flow.Stream` gives.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tiny_world_model.dit import (
    DiT,
    apply_rope,
    gate,
    modulate,
    rope_axis_dims,
    rope_tables,
    to_velocity,
)
from tiny_world_model.flow import sampling_times
from tiny_world_model.tokenizer import decode, encode

HIDDEN = -1e9  # bias for cache slots that hold nothing yet
MAX_FILE = 90_000_000  # bytes; GitHub refuses files over 100 MB


class BlockGraph(nn.Module):
    """`DiT.forward_block` against a fixed-size cache, in a form ONNX can take."""

    def __init__(self, model: DiT) -> None:
        super().__init__()
        c = model.config
        if not (c.causal and c.actions) or c.attention != "full" or c.positions != "rope":
            raise ValueError("the browser needs a block-causal, action-conditioned, full-"
                             "attention model with RoPE positions")
        self.model = model

    def forward(self, x, t, dt, frame_actions, cos, sin, past_k, past_v, bias):
        m, c = self.model, self.model.config
        heads, head_dim = c.heads, c.dim // c.heads
        h = m.embed(x) + m.action_embed(frame_actions).sum(dim=1, keepdim=True)
        cond = m.time(t)[:, None]
        n = x.shape[1]
        # The new tokens always count. (1, S), not (S,): the exporter's attention wants 2-D.
        mask = torch.cat([bias, torch.zeros(n, dtype=bias.dtype)])[None]
        new_k, new_v = [], []
        for i, blk in enumerate(m.blocks):
            shift1, scale1, gate1, shift2, scale2, gate2 = blk.modulation(cond).chunk(6, dim=-1)
            hh = modulate(blk.norm1(h), shift1, scale1)
            q, k, v = blk.qkv(hh).reshape(1, n, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
            if blk.qk_norms() is not None:  # QK-norm, before RoPE, as in dit.split_heads
                q, k = blk.q_norm(q), blk.k_norm(k)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            keys = torch.cat([past_k[i], k], dim=2)
            values = torch.cat([past_v[i], v], dim=2)
            out = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            h = h + gate(gate1, blk.proj(out.transpose(1, 2).reshape(1, n, c.dim)))
            h = h + gate(gate2, blk.mlp(modulate(blk.norm2(h), shift2, scale2)))
            new_k.append(k)
            new_v.append(v)
        shift, scale = m.final_modulation(cond).chunk(2, dim=-1)
        velocity = m.out(modulate(m.final_norm(h), shift, scale))
        if c.predict == "data":  # the output is the clean guess (DiTConfig.predict)
            velocity = to_velocity(velocity, x, t[:, None, None])
        x_next = x + dt * velocity
        x_sign = torch.where(x_next > 0, 1.0, -1.0)
        return x_next, x_sign, torch.stack(new_k), torch.stack(new_v)


class RollGraph(nn.Module):
    """Drop the oldest tubelet-frame's keys and values, append the newest."""

    def __init__(self, tokens: int) -> None:
        super().__init__()
        self.tokens = tokens

    def forward(self, past_k, past_v, new_k, new_v):
        n = self.tokens
        return (torch.cat([past_k[:, :, :, n:], new_k], dim=3),
                torch.cat([past_v[:, :, :, n:], new_v], dim=3))


def shapes(model: DiT) -> dict:
    c = model.config
    gt, gh, gw = c.grid
    hw = gh * gw
    head_dim = c.dim // c.heads
    return {
        "frames_per_block": c.patching.patch_t, "height": c.height, "width": c.width,
        "patch": [c.patching.patch_t, c.patching.patch_h, c.patching.patch_w],
        "grid": [gt, gh, gw], "tokens": hw, "patch_dim": c.token_dim, "channels": c.channels,
        "layers": c.depth, "heads": c.heads, "head_dim": head_dim,
        "cache_blocks": gt - 1, "cache_tokens": (gt - 1) * hw,
        "null_action": c.actions, "rope_theta": c.rope_theta,
        "rope_axis_dims": list(rope_axis_dims(head_dim, 3)),
    }


def example_inputs(model: DiT) -> tuple:
    s = shapes(model)
    cache = (s["layers"], 1, s["heads"], s["cache_tokens"], s["head_dim"])
    grid = (1, s["grid"][1], s["grid"][2])
    cos, sin = rope_tables(grid, s["head_dim"], s["rope_theta"], offset=3)
    return (
        torch.randn(1, s["tokens"], s["patch_dim"]), torch.tensor([0.5]), torch.tensor([0.25]),
        torch.tensor([[0, 1]]), cos, sin, torch.randn(cache), torch.randn(cache),
        torch.zeros(s["cache_tokens"]),
    )


def halve_initializers(path: Path) -> None:
    """Store float32 weights as float16, each followed by a Cast back to float32."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(path)
    casts, kept = [], []
    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 1024:
            half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16),
                                           init.name + "__f16")
            kept.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
        else:
            kept.append(init)
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept)
    nodes = list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(casts + nodes)
    onnx.save(m, path)


def split_weights(path: Path, max_bytes: int | None = None) -> list[str]:
    """If the ONNX file is bigger than `max_bytes`, move its large initializers into
    external-data files `weights-<i>.bin` beside it, none over `max_bytes`, and return
    their names (none if the file was small enough). ONNX Runtime finds them next to
    the model file; the page passes them in as `externalData`."""
    import onnx
    from onnx.external_data_helper import set_external_data

    max_bytes = max_bytes or MAX_FILE
    if path.stat().st_size <= max_bytes:
        return []
    m = onnx.load(path)
    files: list[bytearray] = [bytearray()]
    for init in m.graph.initializer:
        raw = init.raw_data
        if len(raw) < 1024:
            continue
        if len(raw) > max_bytes:
            raise ValueError(f"{init.name} alone is {len(raw)} bytes, over {max_bytes}")
        if len(files[-1]) + len(raw) > max_bytes:
            files.append(bytearray())
        name = f"weights-{len(files) - 1}.bin"
        set_external_data(init, location=name, offset=len(files[-1]), length=len(raw))
        files[-1] += raw
        init.ClearField("raw_data")
        init.data_location = onnx.TensorProto.EXTERNAL
    names = [f"weights-{i}.bin" for i in range(len(files))]
    for name, data in zip(names, files, strict=True):
        (path.parent / name).write_bytes(data)
    onnx.save(m, path)
    return names


def export_prompts(out: Path, game: str, count: int = 48, seed: int = 0,
                   look: str = "classic") -> None:
    """Real starts for the page, keys in JSON. Dino frames are packed 8 pixels to a
    byte (most significant bit first); colour frames 2 pixels to a byte, the left
    pixel's palette index in the high 4 bits. `look`: the run-and-gun's world (the one
    the model trained on)."""
    from tiny_world_model.play import (
        CLEAR_RUNWAY,
        ArcadePrompts,
        ExplorePrompts,
        GunnerPrompts,
        Prompts,
    )

    rng = np.random.default_rng(seed)
    if game != "dino":
        prompts = (ExplorePrompts(rng) if game == "explore" else GunnerPrompts(rng, look)
                   if game == "gunner" else ArcadePrompts(rng, game, look))
        frames, actions = zip(*(prompts.next() for _ in range(count)), strict=True)
        f = np.stack(frames)
        packed, bits = (f[..., 0::2] << 4) | f[..., 1::2], 4
    else:
        prompts = Prompts(rng)
        frames, actions = zip(*(prompts.next(CLEAR_RUNWAY) for _ in range(count)), strict=True)
        packed, bits = np.packbits(np.stack(frames), axis=-1), 1
    packed.astype(np.uint8).tofile(out / "prompts.bin")
    (out / "prompts.json").write_text(json.dumps({
        "count": count, "frames": frames[0].shape[0], "bits_per_pixel": bits,
        "bytes_per_row": frames[0].shape[-1] * bits // 8,
        "actions": [a.tolist() for a in actions],
    }))


def load_prompts(out: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The exported prompts back as (count, frames, H, W) frames and (count, frames - 1)
    keys: the reference for how the page unpacks them."""
    out = Path(out)
    p = json.loads((out / "prompts.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    raw = np.fromfile(out / "prompts.bin", np.uint8)
    raw = raw.reshape(p["count"], p["frames"], meta["height"], p["bytes_per_row"])
    if p.get("bits_per_pixel", 1) == 4:
        frames = np.empty(raw.shape[:-1] + (meta["width"],), np.uint8)
        frames[..., 0::2], frames[..., 1::2] = raw >> 4, raw & 15
    else:
        frames = np.unpackbits(raw, axis=-1).astype(bool)
    return frames, np.array(p["actions"], np.int64)


def game_over_pixels(height: int, width: int) -> list[int]:
    from games.dino.game import DinoConfig, draw_game_over

    frame = np.zeros((height, width), dtype=bool)
    draw_game_over(frame, DinoConfig())
    return np.flatnonzero(frame).tolist()


def export(model: DiT, out_dir: str | Path) -> Path:
    if model.config.colors != "bits":
        # The graph's x_sign thresholds at 0 and the pages decode bit planes.
        raise ValueError(f"the browser export only knows bit planes, not colors="
                         f"{model.config.colors!r}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = model.float().eval()
    s = shapes(model)
    names = ["x", "t", "dt", "frame_actions", "cos", "sin", "past_k", "past_v", "bias"]
    with torch.no_grad():
        torch.onnx.export(BlockGraph(model), example_inputs(model), out / "model.onnx",
                          input_names=names, output_names=["x_next", "x_sign", "new_k", "new_v"],
                          dynamo=True, external_data=False)
        cache = (s["layers"], 1, s["heads"], s["cache_tokens"], s["head_dim"])
        new = (s["layers"], 1, s["heads"], s["tokens"], s["head_dim"])
        empty = (torch.zeros(cache), torch.zeros(cache), torch.zeros(new), torch.zeros(new))
        torch.onnx.export(RollGraph(s["tokens"]), empty, out / "roll.onnx",
                          input_names=["past_k", "past_v", "new_k", "new_v"],
                          output_names=["next_k", "next_v"], dynamo=True, external_data=False)
    halve_initializers(out / "model.onnx")
    for old in out.glob("weights-*.bin"):
        old.unlink()
    s["weights"] = split_weights(out / "model.onnx")
    game = game_of(model)
    s["game"] = game
    look = getattr(model, "trained_look", None) or "classic"
    if game != "dino":
        from games.palette import PALETTE

        s["palette"] = PALETTE.tolist()
        s["game_over_pixels"] = []
        if game == "explore":
            s["keys"] = ["NOOP", "UP", "DOWN", "LEFT", "RIGHT"]
        elif game == "gunner":
            from games.gunner.game import ACTION_NAMES

            s["keys"] = list(ACTION_NAMES)
            s["look"] = look
        else:  # a controller game: 20 keys, d-pad * 4 + A * 2 + B
            from games.controller import KEY_NAMES

            s["keys"] = list(KEY_NAMES)
            s["look"] = look
    else:
        s["keys"] = ["NOOP", "JUMP", "DUCK"]
        s["game_over_pixels"] = game_over_pixels(s["height"], s["width"])
    (out / "meta.json").write_text(json.dumps(s))
    export_prompts(out, game, look=look)
    return out


def game_of(model: DiT) -> str:
    """'dino' for a black-and-white model; for a 16-colour one, 'gunner' with the
    run-and-gun's 12 actions, 'explore' with the explorer's 5, and a 20-key controller
    model trained on one game (`trained_games`, from its checkpoint) that game."""
    c = model.config
    if c.channels == 1:
        return "dino"
    from games.controller import NUM_KEYS
    from games.gunner.game import NUM_ACTIONS

    if c.actions == NUM_ACTIONS:
        return "gunner"
    if c.actions == 5:
        return "explore"
    trained = getattr(model, "trained_games", None) or []
    if c.actions == NUM_KEYS and len(trained) == 1:
        return trained[0]
    raise ValueError(f"no browser page for a colour model with {c.actions} actions")


class OnnxStream:
    """`flow.Stream`, the way the browser runs it: fixed cache, roll graph, mask.

    Written to be ported line for line: positions count up from 0, RoPE tables are
    built per tubelet-frame from its position, the cache starts all hidden and the
    `filled` slots at its end are revealed as tubelet-frames are committed.
    """

    def __init__(self, model_path, roll_path, meta: dict, prompt_frames: np.ndarray,
                 prompt_actions: np.ndarray, steps: int = 4, shift: float = 3.0, seed: int = 0):
        import onnxruntime as ort

        self.model = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.roll = ort.InferenceSession(str(roll_path), providers=["CPUExecutionProvider"])
        self.s = meta
        cache = (meta["layers"], 1, meta["heads"], meta["cache_tokens"], meta["head_dim"])
        self.past_k = np.zeros(cache, np.float32)
        self.past_v = np.zeros(cache, np.float32)
        self.filled = 0  # cache tokens holding real keys and values
        self.position = 0
        self.times = sampling_times(steps, shift).numpy().astype(np.float32)
        self.rng = np.random.default_rng(seed)
        frames = torch.from_numpy(prompt_frames)[None]
        tokens = encode(frames, channels=meta.get("channels", 1)).numpy().astype(np.float32)
        null = meta["null_action"]
        per_frame = np.concatenate([[null], prompt_actions]).astype(np.int64)
        pt, hw = meta["frames_per_block"], meta["tokens"]
        for j in range(prompt_frames.shape[0] // pt):
            self._commit(tokens[:, j * hw : (j + 1) * hw], per_frame[None, j * pt : (j + 1) * pt])

    def _rope(self):
        s = self.s
        cos, sin = rope_tables((1, s["grid"][1], s["grid"][2]), s["head_dim"], s["rope_theta"],
                               offset=self.position)
        return cos.numpy(), sin.numpy()

    def _bias(self):
        b = np.full(self.s["cache_tokens"], HIDDEN, np.float32)
        if self.filled:
            b[-self.filled :] = 0
        return b

    def _run(self, x, t, dt, frame_actions):
        cos, sin = self._rope()
        return self.model.run(None, {
            "x": x, "t": np.array([t], np.float32), "dt": np.array([dt], np.float32),
            "frame_actions": frame_actions,
            "cos": cos, "sin": sin, "past_k": self.past_k, "past_v": self.past_v,
            "bias": self._bias(),
        })

    def _commit(self, clean, frame_actions):
        _, _, new_k, new_v = self._run(clean, 1.0, 0.0, frame_actions)
        self.past_k, self.past_v = self.roll.run(
            None, {"past_k": self.past_k, "past_v": self.past_v, "new_k": new_k, "new_v": new_v})
        self.filled = min(self.filled + self.s["tokens"], self.s["cache_tokens"])
        self.position += 1

    def step(self, keys, noise=None) -> np.ndarray:
        """keys: the two frames' actions. noise: (1, 96, 128) or None for the stream's own."""
        frame_actions = np.asarray(keys, np.int64).reshape(1, -1)
        x = noise if noise is not None else self.rng.standard_normal(
            (1, self.s["tokens"], self.s["patch_dim"])).astype(np.float32)
        for t, t_next in zip(self.times[:-1], self.times[1:], strict=True):
            x, x_sign, _, _ = self._run(x, float(t), float(t_next - t), frame_actions)
        self._commit(x_sign, frame_actions)
        x = x_sign
        s = self.s
        frames = decode(torch.from_numpy(x), s["frames_per_block"], s["height"], s["width"],
                        channels=s.get("channels", 1))
        return frames.numpy()[0]


def main() -> None:
    from tiny_world_model.play import load

    parser = argparse.ArgumentParser(description="Export the model for the browser.")
    parser.add_argument("weights", nargs="?", default=None, help="default: the released weights")
    parser.add_argument("out", nargs="?", default=None,
                        help="default: docs/play/model (dino), else docs/<game>/model "
                             "(explore, gunner, dungeon, ...)")
    args = parser.parse_args()
    model = load(args.weights, "cpu")
    game = game_of(model)
    default = "docs/play/model" if game == "dino" else f"docs/{game}/model"
    out = export(model, args.out or default)
    for f in sorted(out.iterdir()):
        print(f"{f}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
