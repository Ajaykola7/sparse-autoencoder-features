"""Train one sparse autoencoder on the language model's residual stream.

    python3 train_sae.py --run topk-4096-k32

Runs: topk-<features>-k<k> keeps the k largest of <features> features; relu-4096-p<penalty> uses a ReLU with an L1
penalty of that many thousandths. Each reads the stream after block 3 of 6 for about 20 million tokens, computed as
it goes (nothing is stored).
Writes weights/<run>.pt and results/sae_<run>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import torch

from sae import data
from sae.autoencoder import SparseAutoencoder, save
from sae.features import Stream
from sae.model import load
from train_lm import pick_device

ROOT = pathlib.Path(__file__).resolve().parent
AT = 3                                                                     # the autoencoders read the stream after this block
RUNS = {f"topk-4096-k{k}": dict(features=4096, k=k) for k in (8, 16, 32, 64)}
RUNS.update({f"topk-{n}-k32": dict(features=n, k=32) for n in (1024, 16384)})
RUNS.update({f"relu-4096-p{p}": dict(features=4096, l1=p / 1000) for p in (5, 8, 12, 16)})         # penalty in thousandths


def learning_rate(step, steps, peak, warmup=200):
    """Up over the first steps, level, then down to zero over the last fifth."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * min(1.0, 5 * (steps - step) / steps)


def fit(autoencoder, stream, steps, lr=4e-4, report=None):
    """Train on batches from `stream` (an iterator of (vectors, tokens)). Returns what was logged every 100 steps."""
    optimiser = torch.optim.Adam(autoencoder.parameters(), lr, betas=(0.9, 0.999))
    penalty, history = autoencoder.l1, []
    autoencoder.train()
    for step, (vectors, _) in zip(range(steps), stream):
        if step == 0:
            autoencoder.fit_scale(vectors)
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, steps, lr)
        autoencoder.l1 = penalty * min(1.0, (step + 1) / (0.2 * steps))    # the penalty comes in gradually
        loss, parts = autoencoder.loss(vectors)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"the loss is not finite at step {step + 1}")
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        autoencoder.remove_parallel_gradient()
        torch.nn.utils.clip_grad_norm_(autoencoder.parameters(), 1.0)
        optimiser.step()
        autoencoder.normalise()
        if (step + 1) % 100 == 0 or step + 1 == steps:
            unused = float((autoencoder.unused_for > autoencoder.dead_after).float().mean())
            history.append({"step": step + 1, **{k: v.item() for k, v in parts.items()}, "unused": unused})
            if report and ((step + 1) % 500 == 0 or step + 1 == steps):
                report(history[-1])
    autoencoder.l1 = penalty
    autoencoder.eval()
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=RUNS, required=True)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    arguments = parser.parse_args()
    device = pick_device()
    _, folder = data.prepare(arguments.data)
    model = load(ROOT / "weights/lm.pt", device)[0]
    torch.manual_seed(0)
    autoencoder = SparseAutoencoder(model.config.width, **RUNS[arguments.run]).to(device)
    stream = Stream(model, data.tokens(folder, "train"), AT, device)
    begin = time.time()
    history = fit(autoencoder, stream, arguments.steps,
                  report=lambda row: print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items())
                                           + f"  {(time.time() - begin) / 60:.1f} min", flush=True))
    minutes = (time.time() - begin) / 60
    for name in ("weights", "results"):
        (ROOT / name).mkdir(exist_ok=True)
    save(autoencoder, ROOT / f"weights/{arguments.run}.pt", run=arguments.run, at=AT)
    record = {"run": arguments.run, **RUNS[arguments.run], "at": AT, "steps": arguments.steps, "vectors": stream.seen, "minutes": minutes, "history": history}
    (ROOT / f"results/sae_{arguments.run}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{arguments.run}: {stream.seen / 1e6:.1f}M vectors in {minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
