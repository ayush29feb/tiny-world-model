"""Turn clips of binary frames into patch tokens, and back again, losslessly.

A clip of shape (B, T, H, W) is cut into non-overlapping tubelets of
`patch_t` frames x `patch_h` rows x `patch_w` columns. Each tubelet is flattened
into one token of patch_t * patch_h * patch_w values. With the default 2x8x8
tubelets, a 32-frame 48x128 clip becomes 16 x 6 x 16 = 1,536 tokens of 128 values.

Tokens are ordered time-major, then row, then column. Inside a token, values are
ordered frame, then row, then column.

There is no learned compression here: unpatchify(patchify(x)) == x exactly. The
model's own Linear layer maps each 128-value token to its working width.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Patching:
    patch_t: int = 2
    patch_h: int = 8
    patch_w: int = 8

    @property
    def patch_dim(self) -> int:
        """Values per token."""
        return self.patch_t * self.patch_h * self.patch_w

    def grid(self, frames: int, height: int, width: int) -> tuple[int, int, int]:
        """Number of tokens along (time, rows, columns) for a clip of this size."""
        for name, size, patch in (
            ("frames", frames, self.patch_t),
            ("height", height, self.patch_h),
            ("width", width, self.patch_w),
        ):
            if size % patch:
                raise ValueError(f"{name}={size} is not divisible by its patch size {patch}")
        return frames // self.patch_t, height // self.patch_h, width // self.patch_w


PATCHING = Patching()  # the default: 2 x 8 x 8 tubelets


def patchify(clips: torch.Tensor, patching: Patching = PATCHING) -> torch.Tensor:
    """(B, T, H, W) -> (B, num_tokens, patch_dim)."""
    b, t, h, w = clips.shape
    gt, gh, gw = patching.grid(t, h, w)
    pt, ph, pw = patching.patch_t, patching.patch_h, patching.patch_w
    x = clips.reshape(b, gt, pt, gh, ph, gw, pw)
    x = x.permute(0, 1, 3, 5, 2, 4, 6)  # (B, gt, gh, gw, pt, ph, pw)
    return x.reshape(b, gt * gh * gw, pt * ph * pw)


def unpatchify(
    tokens: torch.Tensor, frames: int, height: int, width: int, patching: Patching = PATCHING
) -> torch.Tensor:
    """(B, num_tokens, patch_dim) -> (B, T, H, W). The exact inverse of patchify."""
    b = tokens.shape[0]
    gt, gh, gw = patching.grid(frames, height, width)
    pt, ph, pw = patching.patch_t, patching.patch_h, patching.patch_w
    x = tokens.reshape(b, gt, gh, gw, pt, ph, pw)
    x = x.permute(0, 1, 4, 2, 5, 3, 6)  # (B, gt, pt, gh, ph, gw, pw)
    return x.reshape(b, frames, height, width)


def to_signed(frames: torch.Tensor) -> torch.Tensor:
    """bool pixels -> float -1 (off) / +1 (on), the form flow matching works on.

    One kernel over the batch rather than the three that `frames.float() * 2 - 1`
    costs; the clips are large enough (50 MB a batch as fp32) for that to matter.
    """
    return torch.where(frames, 1.0, -1.0)


def to_bool(x: torch.Tensor) -> torch.Tensor:
    """Continuous model output -> bool pixels, thresholding at 0."""
    return x > 0


def encode(
    frames: torch.Tensor, patching: Patching = PATCHING, channels: int = 1
) -> torch.Tensor:
    """Clips -> tokens of +-1 values, for any game.

    channels=1: (B, T, H, W) bool, as patchify(to_signed(frames)) always did.
    channels=C > 1: (B, T, H, W) uint8 palette indices below 2**C. Each index becomes C
    binary planes (bit c of the index), so flow matching still works on +-1 values and
    thresholding always gives a valid colour. A token holds its tubelet's C planes one
    after another: (B, N, C * patch_dim). Lossless: decode(encode(x)) == x.
    """
    if channels == 1:
        return patchify(to_signed(frames), patching)
    b, t, h, w = frames.shape
    bits = torch.arange(channels, device=frames.device)
    planes = (frames.long()[:, None] >> bits[None, :, None, None, None]) & 1  # (B, C, T, H, W)
    tokens = patchify(to_signed(planes.bool()).reshape(b * channels, t, h, w), patching)
    n, d = tokens.shape[1], tokens.shape[2]
    return tokens.reshape(b, channels, n, d).permute(0, 2, 1, 3).reshape(b, n, channels * d)


def decode(
    tokens: torch.Tensor, frames: int, height: int, width: int,
    patching: Patching = PATCHING, channels: int = 1,
) -> torch.Tensor:
    """Tokens -> clips: bool for channels=1, uint8 palette indices otherwise. Each value
    is thresholded at 0, so noisy or generated tokens decode to valid frames."""
    if channels == 1:
        return to_bool(unpatchify(tokens, frames, height, width, patching))
    b, n, _ = tokens.shape
    planes = tokens.reshape(b, n, channels, -1).permute(0, 2, 1, 3).reshape(b * channels, n, -1)
    bits = to_bool(unpatchify(planes, frames, height, width, patching))
    bits = bits.reshape(b, channels, frames, height, width).long()
    weights = (1 << torch.arange(channels, device=tokens.device))[None, :, None, None, None]
    return (bits * weights).sum(dim=1).to(torch.uint8)
