"""Train the language model whose inner workings the autoencoders are then asked to explain.

    python3 train_lm.py

The first run also trains the tokenizer and tokenises the data (a few minutes).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import torch

from sae import data
from sae.model import GPT, Config, save

ROOT = pathlib.Path(__file__).resolve().parent


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def learning_rate(step, steps, peak, warmup=200):
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))


@torch.no_grad()
def validation_loss(model, valid, batches, context, device, rows=16):
    """Mean cross-entropy over the first batches * rows windows of the validation tokens."""
    model.eval()
    losses = []
    for k in range(batches):
        x = data.windows(valid, k * rows * context, rows, context).to(device)
        losses.append(model(x[:, :-1], x[:, 1:])[1].item())
    model.train()
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    arguments = parser.parse_args()
    device = pick_device()
    tokenizer, folder = data.prepare(arguments.data)
    train, valid = data.tokens(folder, "train"), data.tokens(folder, "valid")
    torch.manual_seed(0)
    model = GPT(Config(vocab=tokenizer.size)).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"{total / 1e6:.2f}M parameters, {len(train) / 1e6:.0f}M training tokens", flush=True)
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    optimiser = torch.optim.AdamW([{"params": matrices, "weight_decay": 0.1}, {"params": others, "weight_decay": 0.0}], arguments.lr, betas=(0.9, 0.95))
    generator = torch.Generator().manual_seed(0)
    context, history, begin, seen = model.config.context, [], time.time(), 0
    for step in range(arguments.steps):
        for group in optimiser.param_groups:
            group["lr"] = learning_rate(step, arguments.steps, arguments.lr)
        x, y = data.batch(train, arguments.batch, context, generator, device)
        loss = model(x, y)[1]
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        seen += x.numel()
        if (step + 1) % 250 == 0 or step + 1 == arguments.steps:
            row = {"step": step + 1, "tokens": seen, "train": loss.item(), "minutes": (time.time() - begin) / 60}
            if not math.isfinite(row["train"]):
                raise RuntimeError(f"the loss is not finite at step {step + 1}")
            if (step + 1) % 1000 == 0 or step + 1 == arguments.steps:
                row["valid"] = validation_loss(model, valid, 25, context, device)
            history.append(row)
            print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    for name in ("weights", "results"):
        (ROOT / name).mkdir(exist_ok=True)
    save(model, ROOT / "weights/lm.pt", steps=arguments.steps, parameters=total)
    (ROOT / "results/training_lm.json").write_text(json.dumps({"parameters": total, "history": history}, indent=1) + "\n")


if __name__ == "__main__":
    main()
