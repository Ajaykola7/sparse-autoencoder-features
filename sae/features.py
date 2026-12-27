"""Getting the language model's stream vectors, and measuring what a set of features does with them."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from . import data


class Stream:
    """Stream vectors after block `at` for random windows of the token file, in shuffled batches of `size` vectors,
    each with the token it sits on."""

    def __init__(self, model, tokens, at, device, size=4096, rows=64, seed=0):
        self.model, self.tokens, self.at, self.device, self.size, self.rows = model, tokens, at, device, size, rows
        self.generator = torch.Generator().manual_seed(seed)
        self.seen = 0

    def __iter__(self):
        context = self.model.config.context
        while True:
            x, _ = data.batch(self.tokens, self.rows, context, self.generator, self.device)
            vectors = self.model.stream(x, self.at).reshape(-1, self.model.config.width)
            order = torch.randperm(len(vectors), generator=self.generator).to(self.device)
            vectors, ids = vectors[order], x.reshape(-1)[order]
            for start in range(0, len(vectors) - self.size + 1, self.size):
                self.seen += self.size
                yield vectors[start:start + self.size], ids[start:start + self.size]


@torch.no_grad()
def spliced_losses(model, autoencoder, tokens, at, device, windows=64, rows=16):
    """The language model's loss on held-out text three ways: untouched, with the stream after block `at` replaced
    by the autoencoder's reconstruction, and with it replaced by zeros."""
    context, sums = model.config.context, np.zeros(3)
    for first in range(0, windows, rows):
        x = data.windows(tokens, first * context, rows, context).to(device)
        inputs, targets = x[:, :-1], x[:, 1:]
        sums[0] += model(inputs, targets)[1].item()
        sums[1] += model(inputs, targets, at, lambda s: autoencoder(s.reshape(-1, s.shape[-1]))[0].reshape(s.shape))[1].item()
        sums[2] += model(inputs, targets, at, torch.zeros_like)[1].item()
    clean, spliced, zero = sums / (windows // rows)
    return {"clean": float(clean), "spliced": float(spliced), "zero": float(zero), "recovered": loss_recovered(clean, spliced, zero)}


def loss_recovered(clean, spliced, zero):
    """1 when the reconstruction costs the model nothing, 0 when it is as bad as deleting the stream."""
    return float((zero - spliced) / (zero - clean))


class Strongest:
    """Keeps, for every feature, its `count` largest values seen so far and where they were."""

    def __init__(self, features, count, device="cpu"):
        self.values = torch.full((features, count), -float("inf"), device=device)
        self.where = torch.full((features, count), -1, dtype=torch.long, device=device)

    def add(self, values, where):
        """values (n, features); where (n,) says where each row came from (any integer label)."""
        count = self.values.shape[1]
        top = torch.cat([self.values, values.T.to(self.values.device)], 1).topk(count, dim=1)
        kept = top.indices < count                                        # an entry that was already among the strongest
        new = where.to(self.where.device)[(top.indices - count).clamp(min=0)]
        self.values, self.where = top.values, torch.where(kept, self.where.gather(1, top.indices.clamp(max=count - 1)), new)


def sameness(tokens, least=1):
    """For each row of token ids (-1 means empty): the share of its entries that are the row's most common token, and
    that token. Rows with fewer than `least` entries score 0."""
    share, which = [], []
    for row in tokens.tolist():
        row = [t for t in row if t >= 0]
        if len(row) < least:
            share.append(0.0)
            which.append(-1)
            continue
        ids, counts = np.unique(row, return_counts=True)
        share.append(counts.max() / len(row))
        which.append(int(ids[counts.argmax()]))
    return np.array(share), np.array(which)


def targets(on, on_token, before, before_token, scored, enough=0.9):
    """Which token each single-minded feature is about. A feature is single-minded when at least `enough` of its
    strongest firings sit on one token, or come just before one token. Returns which features are single-minded
    (bool array), how many different (on or before, token) pairs they cover between them, the share of them that
    are about the single most common pair, and that pair. Many features about one and the same token say less than
    the same number about different tokens."""
    minded = np.asarray(scored) & (np.maximum(on, before) >= enough)
    about = [("on", int(t)) if a >= b else ("before", int(u)) for a, b, t, u in zip(on[minded], before[minded], on_token[minded], before_token[minded])]
    if not about:
        return minded, 0, 0.0, None
    counts = {}
    for pair in about:
        counts[pair] = counts.get(pair, 0) + 1
    commonest = max(counts, key=counts.get)
    return minded, len(counts), counts[commonest] / len(about), commonest


def directions(kind, vectors, seed=0):
    """A set of plain directions to compare the learned features with, (2 * width, width): each direction and its
    opposite. axes: the stream's own coordinates. principal: its principal components. random: random orthogonal."""
    width = vectors.shape[1]
    if kind == "axes":
        basis = torch.eye(width)
    elif kind == "principal":
        centred = (vectors - vectors.mean(0)).double().cpu()
        basis = torch.linalg.eigh(centred.T @ centred)[1].T.flip(0).float()
    elif kind == "random":
        basis = torch.linalg.qr(torch.randn(width, width, generator=torch.Generator().manual_seed(seed)))[0].T
    else:
        raise ValueError(kind)
    return torch.cat([basis, -basis])


@torch.no_grad()
def effect_of_removing(model, x, at, position, change):
    """KL divergence, at `position` of each row, between the model's next-token prediction and its prediction after
    `change` (rows, width) is subtracted from the stream at that position after block `at`: (rows,)."""
    rows = torch.arange(len(x), device=x.device)

    def edit(stream):
        stream = stream.clone()
        stream[rows, position] -= change
        return stream
    before = F.log_softmax(model(x)[0][rows, position].float(), -1)
    after = F.log_softmax(model(x, None, at, edit)[0][rows, position].float(), -1)
    return (before.exp() * (before - after)).sum(-1)


@torch.no_grad()
def effect_of_swapping(model, x, other, at, position, change):
    """`other` is x with a different token at `position` of each row. Returns two (rows,) tensors: the KL divergence
    from the model's next-token prediction for `other` at that position to its prediction for x, and to its
    prediction for x after `change` (rows, width) is added to the stream at that position after block `at`. A change
    that turned the one token into the other, as far as the rest of the model can tell, would make the second 0."""
    rows = torch.arange(len(x), device=x.device)

    def edit(stream):
        stream = stream.clone()
        stream[rows, position] += change
        return stream
    wanted = F.log_softmax(model(other)[0][rows, position].float(), -1)
    plain = F.log_softmax(model(x)[0][rows, position].float(), -1)
    edited = F.log_softmax(model(x, None, at, edit)[0][rows, position].float(), -1)
    return (wanted.exp() * (wanted - plain)).sum(-1), (wanted.exp() * (wanted - edited)).sum(-1)


def closest(a, b):
    """For each row of a, the largest cosine similarity with any row of b."""
    return (F.normalize(a, dim=1) @ F.normalize(b, dim=1).T).max(1).values
