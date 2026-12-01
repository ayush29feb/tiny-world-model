"""Grow a trained model wider without changing what it computes.

    python -m tiny_world_model.grow CKPT OUT [--noise 0.02]

doubles the width of a full-attention DiT (dim 512 -> 1024, heads 8 -> 16, the head
size and so RoPE unchanged) and writes a checkpoint to warm-start from with
`checkpoint.init_from=OUT checkpoint.carry=weights` (`--same-width` writes the
unwidened weights the same way, for a control run). The grown model gives the same
outputs as the one it came from (to float rounding), so training carries on from
where it was with twice the width to use, instead of starting a bigger model over.

How (HyperCloning, Samragh et al. 2024): every vector in the residual stream is held
twice, x -> [x, x]. That survives everything the block does to it:

- a LayerNorm without learned scale over [x, x] has the same mean and variance as over
  x, so it gives [LN(x), LN(x)]; adaLN's shift, scale and gate are elementwise;
- a Linear whose output is tiled repeats its rows (and bias);
- a Linear whose input is tiled splits each weight in two, W -> [W/2 + e, W/2 - e]:
  on [x, x] the e terms cancel exactly, so any e gives the same output. A random e is
  what lets the two copies drift apart once training starts -- with e = 0 they would
  get identical gradients and stay copies forever;
- attention: q, k and v are tiled per section, so heads 8..15 are copies of heads
  0..7 with the same 64-dim head size: the same scores, the same RoPE.

Outputs made of several vectors (qkv's q/k/v, the modulation's shift/scale/gate) are
tiled section by section, so `chunk` still finds each one where it expects it.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from tiny_world_model.dit import DiTConfig


def _split_in(w: torch.Tensor, noise: float, gen: torch.Generator) -> torch.Tensor:
    """Columns for a tiled input: [W/2 + e, W/2 - e], e ~ N(0, (noise * std(W))^2)."""
    e = torch.randn(w.shape, generator=gen, dtype=torch.float32).to(w.dtype)
    e = e * noise * w.float().std().to(w.dtype)
    return torch.cat([w / 2 + e, w / 2 - e], dim=1)


def _tile_out(t: torch.Tensor, sections: int) -> torch.Tensor:
    """Rows (dim 0) for a tiled output of `sections` vectors: each section repeated."""
    parts = t.chunk(sections, dim=0)
    return torch.cat([torch.cat([p, p], dim=0) for p in parts], dim=0)


def widen(state: dict[str, torch.Tensor], config: DiTConfig, noise: float = 0.02,
          seed: int = 0) -> tuple[dict[str, torch.Tensor], DiTConfig]:
    """A state dict and config for the same model at twice the width, same outputs."""
    if config.attention != "full":
        raise ValueError("widen handles full attention only")
    if config.qk_norm:
        raise ValueError("widen doesn't handle qk_norm yet (its scales would need halving)")
    if config.positions != "rope":
        raise ValueError("widen handles RoPE positions only (learned ones are easy to add)")
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for name, t in state.items():
        leaf = name.rsplit(".", 1)[-1]
        if name == "action_embed.weight":  # (rows, dim): the vector added to tokens
            out[name] = torch.cat([t, t], dim=1)
            continue
        if name.startswith(("embed.", "time.mlp.0.")):  # input not in the stream
            out[name] = _tile_out(t, 1)
            continue
        if name.startswith("out."):  # output not in the stream
            out[name] = _split_in(t, noise, gen) if leaf == "weight" else t
            continue
        if ".qkv." in name:
            sections = 3
        elif ".modulation." in name:
            sections = 6
        elif name.startswith("final_modulation."):
            sections = 2
        else:  # time.mlp.2, proj, mlp.0, mlp.2: one vector out
            sections = 1
        t = _tile_out(t, sections)
        out[name] = _split_in(t, noise, gen) if leaf == "weight" else t
    wide = replace(config, dim=config.dim * 2, heads=config.heads * 2)
    return out, wide


def grow_checkpoint(src: Path, dst: Path, noise: float = 0.02, seed: int = 0,
                    same_width: bool = False) -> None:
    """Widen a checkpoint's EMA weights (what samples and validation use) and save
    them as a checkpoint to warm-start from, weights only (the EMA restarts from
    them). The run's history and lineage go with them, so the next run's charts still
    show where the weights came from. `same_width` writes the EMA weights unwidened:
    the control a grown run is compared against starts from exactly the same model."""
    from tiny_world_model.config import TrainConfig

    state = torch.load(src, map_location="cpu", weights_only=False)
    cfg = TrainConfig.from_dict(state["config"])
    weights = state.get("ema") or state["model"]
    if same_width:
        wide, model_cfg = weights, cfg.model
    else:
        wide, model_cfg = widen(weights, cfg.model, noise, seed)
    grown = asdict(replace(cfg, model=model_cfg))
    keep = {k: state[k] for k in ("step", "history", "lineage", "start_lr") if k in state}
    torch.save({**keep, "model": wide, "config": grown, "grown_from": str(src)}, dst)
    print(f"{src} ({cfg.model.dim} wide, {cfg.model.heads} heads) -> {dst} "
          f"({model_cfg.dim} wide, {model_cfg.heads} heads)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--noise", type=float, default=0.02,
                   help="symmetry-breaking noise, as a share of each weight's std")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--same-width", action="store_true",
                   help="write the EMA weights unwidened, for a control run")
    a = p.parse_args()
    grow_checkpoint(a.src, a.dst, a.noise, a.seed, a.same_width)


if __name__ == "__main__":
    main()
