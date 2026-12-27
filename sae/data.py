"""TinyStories (Eldan and Li, 2023), tokenised once and kept as 16-bit token files next to the download."""

from __future__ import annotations

import pathlib
from multiprocessing import Pool

import numpy as np
import torch

from .tokenizer import END, Tokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT.parent / "datasets/tinystories"
VOCAB = 4096
TOKENIZER_TEXT = 40_000_000             # characters of the training file the tokenizer learns from
TRAIN_TEXT = 400_000_000                # characters of the training file that are tokenised (about 18%)

_worker = None


def _start(path):
    global _worker
    _worker = Tokenizer.load(path)


def _encode(text):
    return np.array(_worker.encode(text), np.uint16)


def chunks(path, limit, size=4_000_000):
    """Pieces of the file that end at a story boundary, up to `limit` characters."""
    done, rest = 0, ""
    with open(path, encoding="utf-8") as f:
        while done < limit:
            block = f.read(min(size, limit - done))
            if not block:
                break
            done += len(block)
            text = rest + block
            cut = text.rfind(END)
            if cut < 0:
                rest = text
                continue
            rest = text[cut + len(END):]
            yield text[:cut + len(END)]
    if rest.strip() and done < limit:
        yield rest


def prepare(root=DATA, processes=8):
    """Train the tokenizer and tokenise the data unless that was done before. Returns (tokenizer, folder)."""
    root = pathlib.Path(root)
    folder = root / "cache-sae"
    folder.mkdir(exist_ok=True)
    source = {"train": root / "download/TinyStoriesV2-GPT4-train.txt", "valid": root / "download/TinyStoriesV2-GPT4-valid.txt"}
    vocab_path = folder / f"tokenizer_{VOCAB}.json"
    if not vocab_path.exists():
        with open(source["train"], encoding="utf-8") as f:
            Tokenizer.train(f.read(TOKENIZER_TEXT), VOCAB).save(vocab_path)
    for name, limit in (("train", TRAIN_TEXT), ("valid", 10 ** 12)):
        target = folder / f"{name}.bin"
        if target.exists():
            continue
        partial = target.with_suffix(".partial")
        with Pool(processes, initializer=_start, initargs=(str(vocab_path),)) as pool, open(partial, "wb") as out:
            for ids in pool.imap(_encode, chunks(source[name], limit)):
                ids.tofile(out)
        partial.rename(target)
    return Tokenizer.load(vocab_path), folder


def tokens(folder, name):
    return np.memmap(pathlib.Path(folder) / f"{name}.bin", np.uint16, "r")


def batch(data, size, context, generator, device):
    """Random windows of context + 1 tokens: inputs and the next token at every position."""
    start = torch.randint(0, len(data) - context - 1, (size,), generator=generator).numpy()
    rows = torch.from_numpy(np.stack([data[s:s + context + 1].astype(np.int64) for s in start]))
    return rows[:, :-1].to(device), rows[:, 1:].to(device)


def windows(data, first, count, context):
    """`count` windows of context + 1 tokens one after another, starting at token `first`: (count, context + 1)."""
    return torch.from_numpy(np.stack([data[s:s + context + 1].astype(np.int64) for s in range(first, first + count * context, context)]))
