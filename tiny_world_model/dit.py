"""A small diffusion transformer (DiT) over clip tokens.

Input: noisy tokens (B, N, patch_dim) and the flow time t in [0, 1], either one
per clip (B,) or one per tubelet-frame (B, frames / patch_t).
Output: a predicted velocity for every token, same shape as the input.

Follows DiT (Peebles & Xie, 2023): tokens are projected to the model width and
run through transformer blocks whose LayerNorms are modulated by the time step
("adaLN-Zero"). Attention is full by default: every token attends to every other
token in the clip, across space and time. `DiTConfig.causal` makes it block-causal
instead, so a tubelet-frame never sees a later one -- the form a world model has to
have to be rolled forward.

Positions come from 3D rotary embeddings (RoPE) by default: inside attention, each
query and key is rotated by angles set by its token's time, row and column, so
attention scores depend on how far apart two tokens are along each axis. Learned
absolute positions (the original approach) can be used instead, or as well.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from tiny_world_model.tokenizer import COLORS, Patching


@dataclass
class DiTConfig:
    # Clip shape the model is built for. The RoPE tables (and learned positions, if
    # used) are sized from it, so the model only works on clips of exactly this size.
    frames: int = 32
    height: int = 48
    width: int = 128
    patching: Patching = field(default_factory=Patching)

    # Model size. `dim` is the width each token is carried at inside the model.
    dim: int = 128
    depth: int = 8
    heads: int = 4
    mlp_ratio: int = 4

    # "rope": 3D rotary embeddings in attention (relative positions).
    # "learned": learned time/row/column vectors added to tokens (absolute positions).
    # "both": both, if RoPE alone struggles with things at fixed places, like the score.
    positions: str = "rope"
    # RoPE base. The usual 10,000 suits long sequences; across this 16 x 6 x 16 grid most
    # of its frequencies would barely turn, so a small base keeps every pair useful.
    rope_theta: float = 100.0

    # "full": every token attends to every other, across space and time at once.
    # "factorized": attention within each frame, then across time at each position.
    #   The n^2 term is two thirds of a full block at width 128; splitting 1,536
    #   tokens into 16 frames of 96 and 96 columns of 16 costs about 14x less there,
    #   roughly halving the block. Cheaper but strictly less expressive per layer --
    #   a token reaches any other in two hops, not one. Compare on validation loss,
    #   never on speed alone. Note the saving shrinks as `dim` grows, because the
    #   projections grow with d^2 while attention grows with d.
    attention: str = "full"

    # Block-causal attention in time: the tokens of one tubelet-frame see each other
    # and every earlier tubelet-frame, never a later one. Two reasons to want it:
    # the model can be rolled forward a step at a time, and it is the only setting in
    # which the action conditioning has to carry its own weight -- a bidirectional
    # model can read a jump off the frames either side of it and ignore the label.
    # Mind the granularity: a tubelet spans `patching.patch_t` frames, so at the
    # default 2 this is causal in 2-frame steps and frames 2k and 2k+1 still see each
    # other. The unit generated at a time is the tubelet-frame, not the frame.
    causal: bool = False

    # Binary planes per pixel: 1 for black-and-white games (frames are bool), 4 for
    # 16-colour games (frames are palette indices, split into 4 bits). A token holds
    # `channels * patching.patch_dim` values; only the input and output layers grow.
    channels: int = 1
    # How a colour pixel becomes those planes. "bits" (every colour model so far): its
    # palette index as 4 binary planes, +-1. "rgb": the palette colour's red, green
    # and blue scaled to -1..1, 3 planes, decoded to the nearest palette colour -- so
    # colours that look alike are near each other, where bits puts indices 7 and 8
    # (two greens) in opposite corners. Needs channels=3 (configs/colors/rgb.yaml).
    colors: str = "bits"

    # How many distinct game actions the model is conditioned on. 0 is unconditional,
    # which is what every checkpoint before this one was. The embedding table gets one
    # row more than this: the null action, which stands in for frame 0 (nothing came
    # before it) and for the sequences dropped during training so that
    # classifier-free guidance has an unconditional branch to steer away from.
    actions: int = 0

    # How an action becomes a vector. "" (every checkpoint before this one): one learned
    # row per action, so each key combination is learned on its own -- in the
    # run-and-gun, "jump" six separate times (J, JS, LJ, LJS, RJ, RJS), each from its
    # own slice of the data. A layout name ("gunner", "controller", "explore", "dino";
    # see BUTTON_LAYOUTS) reads each action as the buttons it holds down and adds one
    # learned vector per button, plus one shared by every real action, so "right and
    # jump" is right + jump and every frame with jump down trains the same vector.
    buttons: str = ""

    # What the output layer predicts. "velocity" (data - noise) is what every model
    # before the explorer used. "data" predicts the clean tokens and turns them into
    # velocity outside the network, v = (x_hat - x_t) / (1 - t): needed whenever a
    # token holds more values than `dim`. The input layer then sees only `dim` of the
    # token's `token_dim` noise directions, so a velocity model can't know the noise it
    # is meant to remove, and what it can't see stays in every sample as salt and
    # pepper (measured: a 512-value colour token at width 256 saw 50.2% of the noise,
    # and its loss sat at 0.61 even at t = 0.94). Clean frames lie on a much smaller
    # manifold, which fits through the narrow layer. (Li & He, "Back to Basics: Let
    # Denoising Generative Models Denoise", 2025.) Either way `forward` returns
    # velocity, so samplers, the KV cache and the browser export are unchanged.
    predict: str = "velocity"

    # A reference: the clip's first tubelet-frame is one frame of the world it is in
    # (twice, to fill a tubelet), always clean (t = 1) and never in the loss. Nothing
    # learned marks it: it is tokenized like any frame, and what sets it apart is its
    # RoPE position, REFERENCE_GAP time steps before the first frame -- an offset two
    # frames of a window are never apart. With `causal` it sees only itself and every
    # frame sees it, so a rollout keeps it in the cache for good, the same gap before
    # the oldest frame however far the window has slid (flow.Stream). `frames` counts
    # it: 34 = the reference (2 frames) + a 32-frame clip.
    reference: bool = False

    # QK-norm: an RMSNorm (with a learned scale per dimension) on every head's query
    # and key, before RoPE. A normalised vector has a fixed length, so a query-key
    # score can't grow without bound -- the attention-logit growth behind loss spikes
    # at high learning rates (Dehghani et al. 2023, ViT-22B; Wortsman et al. 2023;
    # SD3 and Flux use it). Off by default, so every earlier checkpoint loads and
    # computes exactly as before; a new run turns it on with model.qk_norm=true.
    qk_norm: bool = False

    # How block-causal attention is computed. All three give the same result (tested),
    # so this is a speed setting, not part of the model: a checkpoint resumes under any.
    # "sdpa": one SDPA call with a dense (N, N) mask; PyTorch can't use its flash
    #   kernel with a mask, so on an H100 it runs cuDNN's, over every pair, the masked
    #   half included (F56: 42% of the GPU's time at 1,632 tokens).
    # "flex": FlexAttention with the mask as a rule (query block >= key block); it
    #   skips the tiles the mask removes. Compiled on CUDA, eager (slow) elsewhere.
    # "chunked": one unmasked SDPA call per tubelet-frame -- its queries against the
    #   keys up to it -- so every call can take the flash kernel; gt calls a layer.
    attention_kernel: str = "sdpa"

    @property
    def grid(self) -> tuple[int, int, int]:
        return self.patching.grid(self.frames, self.height, self.width)

    @property
    def token_dim(self) -> int:
        """Values per token: every binary plane of one tubelet."""
        return self.channels * self.patching.patch_dim

    @property
    def num_tokens(self) -> int:
        gt, gh, gw = self.grid
        return gt * gh * gw

    def flops_per_clip(self, backward: bool = True) -> int:
        """Matmul FLOPs for one clip, 2 per multiply-accumulate. Backward counts as 2x.

        Only the matmuls: the token projections, attention, and the MLP. The
        elementwise work around them (LayerNorm, GELU, RoPE, the adaLN modulation)
        does no arithmetic worth counting -- but it is where much of the *time* goes,
        which is why measured TFLOPS sit far below a card's peak. That gap is the
        point of measuring this: it says how much speed is left on the table.

        Block-causal attention is counted at its full cost on purpose. It allows only
        about half the pairs, but the masked kernel still scores every pair and throws
        the future half away, so counting the halving would flatter it. This keeps the
        number comparable across `causal`.
        """
        n, d = self.num_tokens, self.dim
        gt, gh, gw = self.grid
        hw = gh * gw
        if self.attention == "factorized":
            qkv_and_proj = 8  # qkv + out projection, once for space and once for time
            attention = 4 * hw * hw * d * gt + 4 * gt * gt * d * hw
            modulations = 9  # shift, scale and gate for space, time and the MLP
        else:
            qkv_and_proj = 4
            attention = 4 * n * n * d  # QK^T and AV
            modulations = 6
        projections = 2 * n * d * d * (qkv_and_proj + 2 * self.mlp_ratio)
        # Once per clip, not per token (gt times with per-tubelet-frame times: still
        # negligible, and not counted).
        adaln = 2 * d * modulations * d
        ends = 2 * 2 * n * self.token_dim * d  # embed in, project out
        conditioning = 2 * TIME_FREQUENCIES * d + 2 * d * d + 2 * d * 2 * d
        forward = self.depth * (projections + attention + adaln) + ends + conditioning
        return forward * (3 if backward else 1)


def rope_axis_dims(head_dim: int, axes: int = 3) -> tuple[int, ...]:
    """How a head's dimensions are split between the position axes.

    Each axis needs an even number of dimensions, because RoPE rotates pairs. The
    split is as equal as possible, with leftover pairs going to the first axis, then
    the last. For a 32-dim head over (time, row, column): (12, 10, 10). Factorized
    attention asks for fewer axes at a time: 2 for a frame, 1 for a column of time.
    """
    if head_dim % 2 or head_dim < 2 * axes:
        raise ValueError(f"RoPE over {axes} axes needs an even head size >= {2 * axes}")
    base = (head_dim // axes) // 2 * 2
    dims = [base] * axes
    leftover = head_dim - axes * base
    # First axis first, then from the last backwards: for 3 axes that is time, then
    # columns, then rows, which is what the 3D tables have always done.
    for axis in [0, *range(axes - 1, 0, -1)]:
        if leftover:
            dims[axis] += 2
            leftover -= 2
    return tuple(dims)


# How far before a clip's first frame its reference sits, in tubelet-frames
# (DiTConfig.reference). Two frames of a 16-tubelet window are at most 15 apart, so
# offsets of 32 and more say "the reference" by position alone.
REFERENCE_GAP = 32


def rope_tables(
    grid: tuple[int, ...], head_dim: int, theta: float, offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of every token's rotation angles: each (num_tokens, head_dim / 2).

    `grid` is the sizes of the position axes, and tokens are in that order: the full
    (time, row, column) grid for one attention over everything, or (row, column) and
    (time,) for the two halves of factorized attention. Pair i of an axis turns at
    frequency theta^(-2i / axis_dims) radians per grid step along that axis.

    `offset` moves the first axis to start there instead of at 0: the tables for
    tubelet-frame 40 of a long rollout are rope_tables((1, gh, gw), ..., offset=40).
    Attention scores depend only on the difference of two positions, so a window
    that has slid forward behaves exactly like a clip that starts at 0.
    """
    axes = [torch.arange(n, dtype=torch.float64) for n in grid]
    axes[0] = axes[0] + offset
    coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(
        -1, len(grid)
    )  # (num_tokens, axes): each token's position on each axis
    angles = []
    for axis, axis_dims in enumerate(rope_axis_dims(head_dim, len(grid))):
        inv_freq = theta ** (-torch.arange(0, axis_dims, 2, dtype=torch.float64) / axis_dims)
        angles.append(coords[:, axis : axis + 1] * inv_freq[None])
    angles = torch.cat(angles, dim=-1)
    return angles.cos().float(), angles.sin().float()


def block_causal_mask(grid: tuple[int, int, int]) -> torch.Tensor:
    """(num_tokens, num_tokens) bool: True where a query may attend to a key.

    Tokens are time-major, so each tubelet-frame is a contiguous run of gh * gw
    tokens, and a token may attend to its own run and every earlier one. Attention
    *within* a run is unrestricted, which is what the "block" means: the model sees a
    whole tubelet-frame at once. Since a tubelet spans patch_t frames, frames inside
    one tubelet see each other -- causality here is per tubelet-frame, not per frame.
    """
    gt, gh, gw = grid
    time_index = torch.arange(gt).repeat_interleave(gh * gw)
    return time_index[None, :] <= time_index[:, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs of x's last dimension. x: (..., num_tokens, head_dim)."""
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def _by_tubelet_frame(x: torch.Tensor, groups: int) -> torch.Tensor:
    """View (B, N, d) tokens as (B, groups, N / groups, d). Tokens are time-major, so
    with groups = gt each group is one tubelet-frame; with groups = 1 it is the clip."""
    b, n, d = x.shape
    return x.reshape(b, groups, n // groups, d)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """adaLN: x (B, N, d) scaled and shifted by (B, G, d) vectors, G = 1 or gt.

    G = 1 is one flow time for the whole clip, and is the same arithmetic as before
    per-tubelet-frame times existed. G = gt gives each tubelet-frame its own.
    """
    xs = _by_tubelet_frame(x, shift.shape[1])
    return (xs * (1 + scale[:, :, None]) + shift[:, :, None]).reshape(x.shape)


def gate(g: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """adaLN-Zero's residual gate: h (B, N, d) times (B, G, d), G = 1 or gt."""
    return (_by_tubelet_frame(h, g.shape[1]) * g[:, :, None]).reshape(h.shape)


TIME_FREQUENCIES = 256  # sinusoidal features the flow time is expanded into


class TimeEmbedding(nn.Module):
    """Flow time t in [0, 1] -> a vector of size dim."""

    def __init__(self, dim: int, frequencies: int = TIME_FREQUENCIES) -> None:
        super().__init__()
        self.frequencies = frequencies
        self.mlp = nn.Sequential(nn.Linear(frequencies, dim), nn.SiLU(), nn.Linear(dim, dim))
        # Fixed for the life of the model, so build it once rather than every step.
        # Not persistent: it is derived from the config, not learned.
        half = frequencies // 2
        self.register_buffer(
            "freqs", torch.exp(-math.log(10_000) * torch.arange(half) / half), persistent=False
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: any shape, e.g. (B, G). Returns t.shape + (dim,)."""
        angles = (t[..., None] * 1000) * self.freqs
        return self.mlp(torch.cat([angles.cos(), angles.sin()], dim=-1))


class HeadRMSNorm(nn.Module):
    """RMSNorm over a head's dimensions with a learned scale: x / rms(x) * weight, in
    float32 (a fp16 sum of squares can overflow), back in x's dtype. For QK-norm."""

    def __init__(self, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


def split_heads(
    h: torch.Tensor,
    qkv: nn.Linear,
    heads: int,
    rope: tuple[torch.Tensor, torch.Tensor] | None,
    qk_norm: tuple[nn.Module, nn.Module] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """q, k, v (B, heads, N, head_dim) from h (B, N, dim): projected, QK-normed if
    given (before RoPE, as in SD3 and Flux), then rotated."""
    b, n, d = h.shape
    parts = qkv(h).reshape(b, n, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
    if qk_norm is not None:
        parts = torch.stack([qk_norm[0](parts[0]), qk_norm[1](parts[1]), parts[2]])
    if rope is None:
        return parts[0], parts[1], parts[2]
    # One rotation over q and k stacked, not one each: apply_rope broadcasts over any
    # leading dimensions, so this halves the kernels and temporaries.
    qk = apply_rope(parts[:2], *rope)
    return qk[0], qk[1], parts[2]


ATTENTION_KERNELS = ("sdpa", "flex", "chunked")


@dataclass(frozen=True)
class TimeBlocks:
    """Block-causal attention computed block by block (attention_kernel "chunked"):
    tokens come in runs of `size` per tubelet-frame, and run t attends to runs 0..t."""

    size: int


_flex = None


def flex(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask) -> torch.Tensor:
    """FlexAttention, compiled on CUDA (eager flex materialises every score)."""
    global _flex
    from torch.nn.attention.flex_attention import flex_attention

    if q.device.type != "cuda":
        return flex_attention(q, k, v, block_mask=block_mask)
    if _flex is None:
        _flex = torch.compile(flex_attention, dynamic=False)
    return _flex(q, k, v, block_mask=block_mask)


def scaled_attention(q, k, v, mask=None, is_causal: bool = False) -> torch.Tensor:
    """softmax(q k^T / sqrt(d)) v over (B, heads, N, head_dim), with `mask` any of: None,
    a (N, N) bool (True where a pair may attend), a FlexAttention BlockMask, or
    TimeBlocks."""
    if isinstance(mask, TimeBlocks):
        n = q.shape[2]
        return torch.cat([
            F.scaled_dot_product_attention(q[:, :, s : s + mask.size], k[:, :, : s + mask.size],
                                           v[:, :, : s + mask.size])
            for s in range(0, n, mask.size)], dim=2)
    if mask is not None and not isinstance(mask, torch.Tensor):  # a BlockMask
        return flex(q, k, v, mask)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal)


def attend(
    h: torch.Tensor,
    qkv: nn.Linear,
    proj: nn.Linear,
    heads: int,
    rope: tuple[torch.Tensor, torch.Tensor] | None,
    mask: torch.Tensor | None = None,
    is_causal: bool = False,
    qk_norm: tuple[nn.Module, nn.Module] | None = None,
) -> torch.Tensor:
    """Multi-head self-attention over h (B, N, dim), through the given projections.

    `mask` is a (N, N) bool, True where a pair may attend, for a pattern that is not a
    plain triangle -- block-causal attention over a 3D grid is not. `is_causal` asks
    the kernel to build the plain triangle itself, which is all the time half of
    factorized attention needs. The two are mutually exclusive; SDPA raises on both.
    """
    b, n, d = h.shape
    q, k, v = split_heads(h, qkv, heads, rope, qk_norm)
    out = scaled_attention(q, k, v, mask, is_causal)
    return proj(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int, qk_norm: bool = False) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        if qk_norm:  # only when on, so earlier checkpoints have exactly these tensors
            self.q_norm = HeadRMSNorm(dim // heads)
            self.k_norm = HeadRMSNorm(dim // heads)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim),
        )
        # Six vectors from the time embedding: shift, scale and gate for each sub-layer.
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(c).chunk(6, dim=-1)

        h = modulate(self.norm1(x), shift1, scale1)
        x = x + gate(gate1, attend(h, self.qkv, self.proj, self.heads, rope, mask,
                                   qk_norm=self.qk_norms()))

        h = modulate(self.norm2(x), shift2, scale2)
        return x + gate(gate2, self.mlp(h))

    def qk_norms(self) -> tuple[nn.Module, nn.Module] | None:
        return (self.q_norm, self.k_norm) if hasattr(self, "q_norm") else None

    def forward_cached(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None,
        past: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """`forward` for one tubelet-frame x (B, hw, dim), attending to itself and to
        `past`: the keys and values (B, heads, L, head_dim) of earlier tubelet-frames,
        RoPE already applied. No mask: everything in the past is allowed, and within
        the tubelet-frame attention is unrestricted, as in the block-causal mask.
        Also returns this tubelet-frame's own keys and values, to cache."""
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift1, scale1)
        b, n, d = h.shape
        q, k, v = split_heads(h, self.qkv, self.heads, rope, self.qk_norms())
        keys, values = (k, v) if past is None else (
            torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        )
        out = F.scaled_dot_product_attention(q, keys, values)
        x = x + gate(gate1, self.proj(out.transpose(1, 2).reshape(b, n, d)))
        h = modulate(self.norm2(x), shift2, scale2)
        return x + gate(gate2, self.mlp(h)), (k, v)


class FactorizedBlock(nn.Module):
    """Attend within each frame, then across time at each position, then the MLP.

    The same three-part residual shape as `Block`, but with the single all-token
    attention split in two. A token reaches every other token in two hops instead of
    one, which is the expressiveness being traded away for the cheaper n^2 term.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: int,
        grid: tuple[int, int, int],
        causal: bool = False,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = heads
        self.grid = grid
        self.causal = causal
        self.norm_space = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv_space = nn.Linear(dim, 3 * dim)
        self.proj_space = nn.Linear(dim, dim)
        self.norm_time = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv_time = nn.Linear(dim, 3 * dim)
        self.proj_time = nn.Linear(dim, dim)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_ratio * dim, dim),
        )
        # Nine vectors: shift, scale and gate for each of the three sub-layers.
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))

    def forward(self, x: torch.Tensor, c: torch.Tensor, rope, mask=None) -> torch.Tensor:
        # `mask` is accepted so both block types share a signature, and ignored: this
        # one never needs an explicit mask. The space half lives entirely inside one
        # tubelet-frame, where causality has nothing to say, and the time half is a
        # plain triangle over gt tokens, which the kernel builds from is_causal.
        del mask
        rope_space, rope_time = rope if rope is not None else (None, None)
        gt, gh, gw = self.grid
        hw = gh * gw
        b, n, d = x.shape
        mods = self.modulation(c).chunk(9, dim=-1)
        s_shift, s_scale, s_gate, t_shift, t_scale, t_gate, m_shift, m_scale, m_gate = mods

        # Within each frame. Tokens are time-major, so the frames are already
        # contiguous runs of hw tokens and this reshape is free.
        h = modulate(self.norm_space(x), s_shift, s_scale).reshape(b * gt, hw, d)
        h = attend(h, self.qkv_space, self.proj_space, self.heads, rope_space)
        x = x + gate(s_gate, h.reshape(b, n, d))

        # Across time at each position. This one does need a transpose, there and back.
        h = modulate(self.norm_time(x), t_shift, t_scale)
        h = h.reshape(b, gt, hw, d).transpose(1, 2).reshape(b * hw, gt, d)
        h = attend(h, self.qkv_time, self.proj_time, self.heads, rope_time,
                   is_causal=self.causal)
        h = h.reshape(b, hw, gt, d).transpose(1, 2).reshape(b, n, d)
        x = x + gate(t_gate, h)

        h = modulate(self.norm_mlp(x), m_shift, m_scale)
        return x + gate(m_gate, self.mlp(h))


MIN_NOISE = 0.05  # 1 - t is clamped here when turning predicted data into velocity


def to_velocity(data: torch.Tensor, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Velocity from a predicted clean x: on the straight path x_t = (1 - t) x0 + t x1,
    v = x1 - x0 = (x1 - x_t) / (1 - t). The clamp keeps it finite as t reaches 1
    (the clean frames of a rollout's context, whose velocity is never used)."""
    return (data - xt) / (1 - t).clamp_min(MIN_NOISE).to(xt.dtype)



# Each layout: its buttons, and for each action id the buttons it holds down. The ids
# are the games' own encodings (games/gunner/game.py action(), games/controller.py,
# the explorer's and dino's Action enums); tests/test_dit.py checks them against those.
BUTTON_LAYOUTS: dict[str, tuple[tuple[str, ...], tuple[tuple[str, ...], ...]]] = {
    # move * 4 + jump * 2 + fire, move 0 none / 1 left / 2 right
    "gunner": (("left", "right", "jump", "fire"), tuple(
        tuple(n for n, on in (("left", a // 4 == 1), ("right", a // 4 == 2),
                              ("jump", (a // 2) % 2), ("fire", a % 2)) if on)
        for a in range(12))),
    # d-pad * 4 + A * 2 + B, d-pad 0 none / 1 up / 2 down / 3 left / 4 right
    "controller": (("up", "down", "left", "right", "A", "B"), tuple(
        tuple(n for n, on in (("up", a // 4 == 1), ("down", a // 4 == 2),
                              ("left", a // 4 == 3), ("right", a // 4 == 4),
                              ("A", (a // 2) % 2), ("B", a % 2)) if on)
        for a in range(20))),
    "explore": (("up", "down", "left", "right"),
                ((), ("up",), ("down",), ("left",), ("right",))),
    "dino": (("jump", "duck"), ((), ("jump",), ("duck",))),
}


class ButtonEmbedding(nn.Module):
    """Action ids -> vectors, one learned vector per button, summed.

    A row per button, then `known` (added to every real action, so pressing nothing
    still says "the keys are known: none") and `null` (frame 0, and sequences dropped
    for classifier-free guidance). Called like the nn.Embedding it replaces, with ids
    0..actions (actions = null), so every caller -- training, `Stream`, the ONNX
    export -- is unchanged. The ids -> buttons table is a buffer rebuilt from the
    layout name, not saved."""

    def __init__(self, layout: str, actions: int, dim: int) -> None:
        super().__init__()
        if layout not in BUTTON_LAYOUTS:
            raise ValueError(f"unknown button layout {layout!r}; one of {sorted(BUTTON_LAYOUTS)}")
        names, held = BUTTON_LAYOUTS[layout]
        if len(held) != actions:
            raise ValueError(f"layout {layout!r} has {len(held)} actions, the model {actions}")
        known, null = len(names), len(names) + 1
        table = torch.zeros(actions + 1, len(names) + 2)
        for a, pressed in enumerate(held):
            table[a, known] = 1
            for n in pressed:
                table[a, names.index(n)] = 1
        table[actions, null] = 1
        self.register_buffer("table", table, persistent=False)
        self.weight = nn.Parameter(torch.empty(len(names) + 2, dim))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table[ids] @ self.weight

class DiT(nn.Module):
    def __init__(self, config: DiTConfig | None = None) -> None:
        super().__init__()
        self.config = config = config or DiTConfig()
        c = config
        gt, gh, gw = c.grid

        if c.predict not in ("velocity", "data"):
            raise ValueError(f"predict must be 'velocity' or 'data', got {c.predict!r}")
        if c.positions not in ("rope", "learned", "both"):
            raise ValueError(f"positions must be 'rope', 'learned' or 'both', got {c.positions!r}")
        if c.colors not in COLORS:
            raise ValueError(f"colors must be one of {COLORS}, got {c.colors!r}")
        if c.colors == "rgb" and c.channels != 3:
            raise ValueError(f"colors='rgb' needs channels=3, got {c.channels}")
        if c.attention not in ("full", "factorized"):
            raise ValueError(f"attention must be 'full' or 'factorized', got {c.attention!r}")
        self.factorized = c.attention == "factorized"
        if c.qk_norm and self.factorized:
            raise ValueError("qk_norm is only built for full attention")
        self.causal = c.causal
        self.use_rope = c.positions in ("rope", "both")
        self.use_learned = c.positions in ("learned", "both")

        self.embed = nn.Linear(c.token_dim, c.dim)  # 128 values (512 in colour) -> dim
        if self.use_learned:
            # Learned separately for time, row and column, then added to the tokens.
            self.pos_t = nn.Parameter(torch.randn(gt, c.dim) * 0.02)
            self.pos_h = nn.Parameter(torch.randn(gh, c.dim) * 0.02)
            self.pos_w = nn.Parameter(torch.randn(gw, c.dim) * 0.02)
        if self.use_rope:
            head_dim = c.dim // c.heads
            # Not saved in checkpoints: they are rebuilt from the config. Factorized
            # attention needs two sets, because each half sees different axes: rows
            # and columns within a frame, time alone down a column.
            if self.factorized:
                tables = {
                    "rope_space": rope_tables((gh, gw), head_dim, c.rope_theta),
                    "rope_time": rope_tables((gt,), head_dim, c.rope_theta),
                }
            else:
                tables = {"rope": rope_tables(c.grid, head_dim, c.rope_theta)}
                if c.reference:  # the reference REFERENCE_GAP steps before frame 0
                    gt, gh, gw = c.grid
                    ref = rope_tables((1, gh, gw), head_dim, c.rope_theta, offset=-REFERENCE_GAP)
                    rest = rope_tables((gt - 1, gh, gw), head_dim, c.rope_theta)
                    tables = {"rope": tuple(torch.cat(p) for p in zip(ref, rest, strict=True))}
            for name, (cos, sin) in tables.items():
                self.register_buffer(f"{name}_cos", cos, persistent=False)
                self.register_buffer(f"{name}_sin", sin, persistent=False)
        if c.attention_kernel not in ATTENTION_KERNELS:
            raise ValueError(f"attention_kernel must be one of {ATTENTION_KERNELS}, "
                             f"got {c.attention_kernel!r}")
        self._block_masks: dict = {}  # FlexAttention's, per device, built on first use
        if c.causal and not self.factorized:
            # 2.4 MB of bool at 1,536 tokens. Not persistent: rebuilt from the config,
            # like the RoPE tables, so it never has to match a checkpoint.
            self.register_buffer("causal_mask", block_causal_mask(c.grid), persistent=False)
        self.time = TimeEmbedding(c.dim)
        if c.actions and c.buttons:
            self.action_embed = ButtonEmbedding(c.buttons, c.actions, c.dim)
        elif c.actions:
            self.action_embed = nn.Embedding(c.actions + 1, c.dim)  # + 1 for the null
        if c.reference:
            if self.use_learned or self.factorized:
                raise ValueError("a reference needs positions='rope' and full attention")
            if c.grid[0] < 2:
                raise ValueError("a reference needs a clip of 2+ tubelet-frames")

        self.blocks = nn.ModuleList(
            FactorizedBlock(c.dim, c.heads, c.mlp_ratio, c.grid, c.causal)
            if self.factorized
            else Block(c.dim, c.heads, c.mlp_ratio, c.qk_norm)
            for _ in range(c.depth)
        )

        self.final_norm = nn.LayerNorm(c.dim, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(c.dim, 2 * c.dim))
        self.out = nn.Linear(c.dim, c.token_dim)  # dim -> 128 values (512 in colour)

        self._init_weights()

    def attention_mask(self):
        """Block-causal attention in the form `attention_kernel` computes it with: the
        (N, N) bool buffer, a FlexAttention BlockMask, or TimeBlocks."""
        kernel = self.config.attention_kernel
        _, gh, gw = self.config.grid
        if kernel == "chunked":
            return TimeBlocks(gh * gw)
        if kernel == "sdpa":
            return self.causal_mask
        device = self.causal_mask.device
        if device not in self._block_masks:
            from torch.nn.attention.flex_attention import create_block_mask

            run, n = gh * gw, self.config.num_tokens
            self._block_masks[device] = create_block_mask(
                lambda b, h, q, k: q // run >= k // run, B=None, H=None, Q_LEN=n, KV_LEN=n,
                device=device)
        return self._block_masks[device]

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding | ButtonEmbedding):
                # Small, like the learned positions: these are added to the tokens.
                nn.init.normal_(m.weight, std=0.02)
        # adaLN-Zero: every block starts as the identity and the output starts at
        # zero, which makes early training stable.
        for block in self.blocks:
            nn.init.zeros_(block.modulation[-1].weight)
            nn.init.zeros_(block.modulation[-1].bias)
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def positions(self) -> torch.Tensor:
        """Learned absolute positions: (num_tokens, dim), in patchify order."""
        pos = self.pos_t[:, None, None] + self.pos_h[None, :, None] + self.pos_w[None, None, :]
        return pos.reshape(-1, self.config.dim)

    def add_actions(self, x: torch.Tensor, actions: torch.Tensor | None) -> torch.Tensor:
        """Add each frame's action to every token of that frame. x: (B, N, dim)."""
        c = self.config
        gt, gh, gw = c.grid
        b = x.shape[0]
        null = c.actions  # the extra row on the end of the table
        if actions is None:
            per_frame = torch.full((b, c.frames), null, device=x.device, dtype=torch.long)
        else:
            want = (b, c.frames - 1)
            if tuple(actions.shape) != want:
                raise ValueError(
                    f"expected actions of shape {want}, got {tuple(actions.shape)}; "
                    "actions[:, i] is what was pressed between frames i and i + 1"
                )
            # Only on CPU: `actions.min() < 0` on a CUDA tensor is a GPU -> CPU read,
            # and the training loop is written not to have one. Out of range on a GPU
            # surfaces as a device-side assert from the embedding instead.
            if actions.device.type == "cpu" and (actions.min() < 0 or actions.max() > null):
                raise ValueError(
                    f"actions must be 0..{null}, got {int(actions.min())}..{int(actions.max())}"
                )
            # Frame f is what actions[f - 1] led to; frame 0 has nothing before it.
            first = torch.full((b, 1), null, device=actions.device, dtype=torch.long)
            per_frame = torch.cat([first, actions.long()], dim=1)
        # One vector per tubelet, summed over the patch_t frames it covers, added to
        # every token of that frame. Broadcast rather than expanded to (B, N, dim):
        # materialising that would cost as much memory again as the tokens themselves.
        e = self.action_embed(per_frame.to(x.device))
        e = e.reshape(b, gt, c.patching.patch_t, c.dim).sum(dim=2).to(x.dtype)
        return (x.reshape(b, gt, gh * gw, c.dim) + e[:, :, None, :]).reshape(b, -1, c.dim)

    def forward(
        self, tokens: torch.Tensor, t: torch.Tensor, actions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """tokens: (B, N, patch_dim) noisy clip; t: flow time. Returns velocity.

        `t` is (B,), one noise level for the whole clip, or (B, gt), one per
        tubelet-frame. The second is what rolling forward needs: the frames already
        generated sit at t = 1 beside the one being generated, still noisy. Each
        tubelet-frame's time modulates only its own tokens, so with `causal` a later
        tubelet-frame's noise level cannot reach an earlier one either.

        `actions` is (B, frames - 1) ints for a model built with `DiTConfig.actions`:
        what was pressed between each pair of frames. None means the null action
        everywhere -- the unconditional branch classifier-free guidance steers from.
        """
        if tokens.shape[1] != self.config.num_tokens:
            raise ValueError(
                f"expected {self.config.num_tokens} tokens, got {tokens.shape[1]}; "
                "the model is built for one clip size (see DiTConfig)"
            )
        x = self.embed(tokens)
        if self.config.actions:
            x = self.add_actions(x, actions)
        elif actions is not None:
            raise ValueError(
                "this model has no action conditioning; build it with DiTConfig(actions=N)"
            )
        gt = self.config.grid[0]
        if t.dim() == 1 and self.config.reference:
            # One time for the clip means the clip: the reference stays clean.
            t = torch.cat([torch.ones_like(t)[:, None], t[:, None].expand(-1, gt - 1)], dim=1)
        if t.dim() == 1:
            t = t[:, None]  # one time for the clip: a single group of every token
        elif t.dim() != 2 or t.shape[1] != gt:
            raise ValueError(
                f"t must be (B,) or (B, {gt}) -- one per clip or one per tubelet-frame; "
                f"got {tuple(t.shape)}"
            )
        if self.use_learned:
            x = x + self.positions()
        # Cast the tables once here: the blocks would otherwise each re-cast them from
        # the fp32 buffers, once per layer, for no gain.
        rope = None
        if self.use_rope and self.factorized:
            rope = (
                (self.rope_space_cos.to(x.dtype), self.rope_space_sin.to(x.dtype)),
                (self.rope_time_cos.to(x.dtype), self.rope_time_sin.to(x.dtype)),
            )
        elif self.use_rope:
            rope = (self.rope_cos.to(x.dtype), self.rope_sin.to(x.dtype))
        mask = self.attention_mask() if self.causal and not self.factorized else None
        c = self.time(t)
        for block in self.blocks:
            x = block(x, c, rope, mask)
        shift, scale = self.final_modulation(c).chunk(2, dim=-1)
        out = self.out(modulate(self.final_norm(x), shift, scale))
        if self.config.predict == "data":
            n = self.config.num_tokens // t.shape[1]
            out = to_velocity(out, tokens, t.repeat_interleave(n, dim=1)[..., None])
        return out

    @torch.no_grad()
    def forward_block(
        self,
        tokens: torch.Tensor,
        t: torch.Tensor,
        frame_actions: torch.Tensor | None,
        past: list[tuple[torch.Tensor, torch.Tensor]] | None,
        position: int,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """The velocity for one tubelet-frame, given the cached past. For rolling out.

        tokens: (B, gh * gw, patch_dim), the tubelet-frame at noise level t (B,).
        frame_actions: (B, patch_t) the action that produced each of its frames
        (the null action, `config.actions`, where none did), or None for no actions.
        past: per layer, the keys and values of the earlier tubelet-frames, as this
        method returned them; None for the first. position: this tubelet-frame's
        index in time, which may run past the clip length -- see `rope_tables`.

        Returns the velocity and this tubelet-frame's own keys and values. Cache those
        from the pass at t = 1, once the tubelet-frame is final: earlier tubelet-frames
        never see later ones, so their keys and values never change. This gives what
        `forward` gives for that tubelet-frame with its past clean at t = 1, while
        running 96 tokens instead of all 1,536.
        """
        c = self.config
        if not c.causal or self.factorized:
            raise ValueError("forward_block needs a block-causal model with full attention")
        if self.use_learned and position >= c.grid[0]:
            raise ValueError(
                f"learned positions only go up to tubelet-frame {c.grid[0] - 1}; "
                "rolling further needs positions='rope'"
            )
        _, gh, gw = c.grid
        x = self.embed(tokens)
        if c.actions:
            null = torch.full((x.shape[0], c.patching.patch_t), c.actions, device=x.device)
            per_frame = null if frame_actions is None else frame_actions.long()
            x = x + self.action_embed(per_frame).sum(dim=1, keepdim=True).to(x.dtype)
        if self.use_learned:
            pos = self.pos_t[position][None, None] + self.pos_h[:, None] + self.pos_w[None]
            x = x + pos.reshape(1, gh * gw, c.dim)
        rope = None
        if self.use_rope:
            cos, sin = rope_tables((1, gh, gw), c.dim // c.heads, c.rope_theta, offset=position)
            rope = (cos.to(x.device, x.dtype), sin.to(x.device, x.dtype))
        cond = self.time(t)[:, None]  # one time for the whole tubelet-frame
        new = []
        for i, block in enumerate(self.blocks):
            x, kv = block.forward_cached(x, cond, rope, None if past is None else past[i])
            new.append(kv)
        shift, scale = self.final_modulation(cond).chunk(2, dim=-1)
        out = self.out(modulate(self.final_norm(x), shift, scale))
        if c.predict == "data":
            out = to_velocity(out, tokens, t[:, None, None])
        return out, new

    def move_in_time(
        self, kv: list[tuple[torch.Tensor, torch.Tensor]], steps: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Cached keys and values as if their tubelet-frames sat `steps` later in time.

        RoPE turns a key by an angle per axis; turns add, so turning a cached key by
        the time angle of `steps` (rows and columns by nothing) gives exactly the key
        computed at the later position. Values carry no position. This is how a
        rollout keeps its reference REFERENCE_GAP before the window as it slides: the
        reference sees only itself, so nothing else in its keys depends on where it is.
        """
        c = self.config
        cos, sin = rope_tables((1, 1, 1), c.dim // c.heads, c.rope_theta, offset=steps)
        return [(apply_rope(k, cos.to(k.device), sin.to(k.device)), v) for k, v in kv]

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
