"""Time the training step on one GPU, across batch sizes and torch.compile.

    modal run modal_bench.py --gpu T4 --batch-sizes 64,128,192 --compile
    modal run modal_bench.py --gpu A100-40GB --batch-sizes 128,512
    modal run modal_bench.py --gpu H100 --compile --synthetic --batch-sizes 64 \
        --overrides "game=gunner task=world model=dit512x12" \
        --variants "model.attention_kernel=sdpa; model.attention_kernel=flex"

`--synthetic` times the GPU alone: clips of the right shape from a pool made once
(tiny_world_model.synthetic), so the data workers are never what's measured. Check the
data-wait column reads ~0. `--variants` takes ";"-separated sets of Hydra overrides,
each one variant on top of `--overrides`, for comparing anything a config can set
(window, tubelet, width, attention kernel); it replaces the --models x --batch-sizes
grid, and each variant takes the first batch size.

Every variant runs in the *same* container, so they are measured on the same card and
the GPU is rented once. Nothing is checkpointed and validation is off: this times the
training step and nothing else. It is a separate Modal app from modal_app.py, so
benchmark runs don't clutter the training app's history.

The number to watch is TFLOPS, not clips/s and not nvidia-smi's "GPU busy". Busy only
means a kernel was resident; TFLOPS against the card's peak (T4 65, L4 121, A10 125,
L40S 362, A100 312, H100 495, all fp16 dense) says whether it was doing arithmetic.

To see inside a step, profile the real training loop instead: `profile.at=<step>` in
the overrides (TrainConfig.profile) writes a timeline and an ops table into the run
folder, here or in a modal_app.py run.
"""

from __future__ import annotations

import json

import modal

from modal_app import HOUR, compose, image

# modal_app is imported above, so the container needs its source as well.
bench_image = image.add_local_python_source("modal_app")
bench_app = modal.App("tiny-world-model-bench", image=bench_image)


class Collect:
    """Keep every log line; the last one is the steady-state rate."""

    def __init__(self) -> None:
        self.logs: list[dict] = []

    def on_log(self, step: int, metrics: dict) -> None:
        self.logs.append(metrics)
        val = ""
        if "val_loss" in metrics:
            val = f"  val {metrics['val_loss']:.4f} (EMA {metrics['val_loss_ema']:.4f})"
        print(
            f"    step {step:5d}  loss {metrics['loss']:.4f}  "
            f"{metrics['clips_per_sec']:7.0f} clips/s  {metrics['tflops']:5.2f} TFLOPS{val}",
            flush=True,
        )

    def on_samples(self, step: int, clips) -> None:
        pass



def synthetic_clips(model: dict) -> dict:
    """data.dataset for random clips shaped like `model`'s game (tiny_world_model.synthetic)."""
    return {"_target_": "tiny_world_model.synthetic.SyntheticClips", "_partial_": True,
            "height": model["height"], "width": model["width"],
            "colours": 2 if model["channels"] == 1 else 16, "actions": model["actions"]}


def model_overrides(shape: str, attention: str) -> dict:
    """"384x12" -> the DiTConfig fields for it. Heads give a head_dim of 64."""
    dim, depth = (int(part) for part in shape.lower().split("x"))
    return {"dim": dim, "depth": depth, "heads": max(dim // 64, 1), "attention": attention}


def build_variants(
    models: str,
    attention: str,
    batch_sizes: str,
    compile: bool,  # noqa: A002
    num_workers: int,
    lrs: str = "",
    compare_compile: bool = False,
) -> list[dict]:
    """The cross product of model shapes, batch sizes, learning rates and compile, each
    a dict of TrainConfig settings by section, to merge over a composed config."""
    variants = []
    for shape in models.split(","):
        model = model_overrides(shape, attention)
        for batch in [int(b) for b in batch_sizes.split(",")]:
            for lr in [float(x) for x in lrs.split(",")] if lrs else [None]:
                for compiled in [False, True] if compare_compile else [compile]:
                    label = f"{shape} batch {batch}"
                    if lr is not None:
                        label += f" lr {lr:.0e}"
                    variants.append(
                        {
                            "label": label + (" + compile" if compiled else ""),
                            "batch_size": batch,
                            "compile": compiled,
                            "data": {"workers": num_workers},
                            "model": model,
                            **({"optim": {"lr": lr}} if lr is not None else {}),
                        }
                    )
    return variants


@bench_app.function(gpu="T4", cpu=8.0, timeout=2 * HOUR)
def time_variants(variants: list[dict], steps: int, validate: bool = False) -> list[dict]:
    """Time each variant (a dict of TrainConfig overrides) and return its rate.

    With `validate`, also train with the validation loss on and report it. That turns
    the harness into a short learning-rate probe: the lr is held constant after a
    brief warmup, so each variant sits at its target value for most of the run and
    the comparison is between peak rates, not between decay schedules.
    """
    import dataclasses

    import torch

    from tiny_world_model.train import train

    card = torch.cuda.get_device_name(0)
    print(f"benchmarking on {card}, {steps} steps per variant\n", flush=True)

    results = []
    for variant in variants:
        variant = dict(variant)
        label = variant.pop("label")
        print(f"  {label}", flush=True)
        # Each variant compiles DiT.forward again. Past the recompile limit (8) dynamo
        # silently runs eager, and later variants time eager code: start each fresh.
        torch._dynamo.reset()
        try:
            from tiny_world_model.config import TrainConfig, merge

            cfg = TrainConfig.from_dict(merge(variant, {
                "steps": steps,
                "optim": {"lr_decay": "constant" if validate else "wsd",
                          "warmup_steps": 100 if validate else 1},
                "eval": {"val_every": max(steps // 4, 1) if validate else 0,
                         "log_every": max(steps // 3, 1),  # the last window skips compile
                         "sample_every": steps,  # train() always samples on the last step
                         "sample_clips": 1, "sample_steps": 1},
            }))
            # Nothing written: this is a stopwatch.
            cfg = dataclasses.replace(cfg, checkpoint=dataclasses.replace(cfg.checkpoint, dir=None))
            torch.cuda.reset_peak_memory_stats()
            monitor = Collect()
            train(cfg, monitor=monitor)
            last = monitor.logs[-1]
            validated = [m for m in monitor.logs if "val_loss" in m]
            results.append(
                {
                    "label": label,
                    "card": card,
                    "clips_per_sec": last["clips_per_sec"],
                    "tflops": last["tflops"],
                    "data_wait_pct": last.get("data_wait_pct"),
                    "gpu_mem_gb": last.get("gpu_mem_gb"),
                    "loss": last["loss"],
                    **(
                        {
                            "val_loss": validated[-1]["val_loss"],
                            "val_loss_ema": validated[-1]["val_loss_ema"],
                        }
                        if validated
                        else {}
                    ),
                }
            )
        except Exception as err:  # noqa: BLE001 - one bad variant mustn't lose the rest
            why = "out of memory" if "out of memory" in str(err).lower() else \
                f"{type(err).__name__}: {str(err).splitlines()[0][:80]}"
            print(f"    {why}", flush=True)
            results.append({"label": label, "card": card, "error": why})
        finally:
            import gc

            gc.collect()  # a failed variant's tensors, held in reference cycles
            torch.cuda.empty_cache()
    return results


@bench_app.local_entrypoint()
def main(
    gpu: str = "T4",
    # "dim x depth" each, e.g. "128x8,384x12". Heads are set so head_dim is 64, which
    # is the size flash attention is fastest at.
    models: str = "128x8",
    attention: str = "full",  # or "factorized"
    batch_sizes: str = "64,128,192",
    # Learning rates to compare, e.g. "3e-4,5e-4,1e-3". Setting this turns validation
    # on and holds the lr constant, which makes the run a learning-rate probe rather
    # than a stopwatch. Compare the variants on val loss, not on clips/s.
    lrs: str = "",
    compile: bool = False,  # noqa: A002 - compile the model
    compare_compile: bool = False,  # run every variant both ways, to measure compile
    steps: int = 150,
    num_workers: int = 4,  # the loader must outrun the GPU, or this times the loader
    cpu: float = 8.0,
    # Hydra overrides of configs/train.yaml every variant starts from, e.g.
    # "game=gunner task=world" (the variants then set the model, batch, lr, compile).
    overrides: str = "",
    # ";"-separated sets of overrides, each a variant on top of --overrides; replaces
    # the --models x --batch-sizes grid.
    variants: str = "",
    synthetic: bool = False,  # time the GPU alone, on random clips of the right shape
) -> None:
    """Time the training step across batch sizes on one GPU, and print a table."""
    from tiny_world_model.config import merge

    if variants:
        batch = int(batch_sizes.split(",")[0])
        runs = [merge(compose("bench", f"{overrides} {v}"),
                      {"label": v.strip(), "compile": compile, "data": {"workers": num_workers},
                       # A variant may set its own batch_size (a long one may need less).
                       **({} if "batch_size=" in v else {"batch_size": batch})})
                for v in variants.split(";") if v.strip()]
    else:
        base = compose("bench", overrides)
        runs = [merge(base, v) for v in build_variants(
            models, attention, batch_sizes, compile, num_workers, lrs, compare_compile)]
    if synthetic:
        runs = [merge(r, {"data": {"dataset": synthetic_clips(r["model"])}}) for r in runs]
    variants = runs

    print(f"timing {len(variants)} variants on {gpu}, {steps} steps each")
    results = time_variants.with_options(gpu=gpu, cpu=cpu).remote(
        variants, steps, validate=bool(lrs)
    )

    extra = f" {'val':>8} {'val EMA':>8}" if lrs else ""
    width = max([30] + [len(r["label"]) for r in results])
    print(f"\n{'variant':<{width}} {'clips/s':>9} {'TFLOPS':>8} {'peak GB':>8} "
          f"{'data wait':>9}{extra}")
    print("-" * (width + 38 + len(extra)))
    for r in results:
        if "error" in r:
            print(f"{r['label']:<{width}} {r['error']:>27}")
            continue
        line = (
            f"{r['label']:<{width}} {r['clips_per_sec']:>9.0f} {r['tflops']:>8.2f} "
            f"{r.get('gpu_mem_gb') or 0:>8.1f} {r.get('data_wait_pct') or 0:>8.0f}%"
        )
        if "val_loss" in r:
            line += f" {r['val_loss']:>8.4f} {r['val_loss_ema']:>8.4f}"
        print(line)
    if lrs:
        best = min((r for r in results if "val_loss" in r), key=lambda r: r["val_loss"])
        print(f"\nlowest validation loss: {best['label']} at {best['val_loss']:.4f}")
    print(f"\ncard: {results[0]['card']}")
    print(json.dumps(results))
