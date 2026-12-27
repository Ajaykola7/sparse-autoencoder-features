"""Sparse autoencoders for a language model's residual stream.

The stream at one layer is a vector of a few hundred numbers per token, and single numbers in it rarely mean one
thing. A sparse autoencoder rewrites each vector as a sum of a few directions chosen from a large learned dictionary:

    features = encode(x)            many more features than x has numbers, almost all of them zero
    x_hat    = features @ dictionary + bias

Two ways of making the features sparse are implemented: a ReLU with an L1 penalty (Bricken et al., 2023), and keeping
only the k largest (TopK; Gao et al., 2024), with their auxiliary loss that gives unused features something to learn.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SparseAutoencoder(nn.Module):
    def __init__(self, width, features, k=None, l1=0.0, aux_k=None, dead_after=2_000_000):
        """k: keep the k largest features per vector (TopK). Without k: ReLU, made sparse by the penalty `l1`.
        aux_k: for TopK, how many unused features try to explain what is left over (default: half the width).
        dead_after: a feature counts as unused when it has not fired for this many vectors."""
        super().__init__()
        self.width, self.features, self.k, self.l1 = width, features, k, l1
        self.aux_k = (width // 2 if aux_k is None else aux_k) if k else 0
        self.dead_after = dead_after
        self.bias = nn.Parameter(torch.zeros(width))                      # subtracted before encoding, added after decoding
        self.encoder = nn.Linear(width, features)
        self.dictionary = nn.Parameter(torch.empty(features, width))      # one direction per feature, kept at length 1
        nn.init.normal_(self.dictionary)
        self.normalise()
        with torch.no_grad():
            self.encoder.weight.copy_(self.dictionary)                    # start with the encoder as the dictionary's mirror
            self.encoder.bias.zero_()
        self.register_buffer("scale", torch.ones(()))                     # inputs are divided by this
        self.register_buffer("unused_for", torch.zeros(features))         # vectors seen since each feature last fired

    @torch.no_grad()
    def fit_scale(self, x):
        """Choose the scale so that a typical input, after centring, has squared length equal to its width, and start
        the bias at the mean input."""
        mean = x.mean(0)
        self.scale.copy_((x - mean).pow(2).sum(-1).mean().sqrt() / self.width ** 0.5)
        self.bias.copy_(mean / self.scale)

    @torch.no_grad()
    def normalise(self):
        self.dictionary.copy_(F.normalize(self.dictionary, dim=1))

    def scores(self, x):
        """What every feature would be before the sparsity step: (n, features). x is already scaled."""
        return self.encoder(x - self.bias)

    def sparse(self, scores):
        if self.k is None:
            return F.relu(scores)
        top = scores.topk(self.k, dim=-1)
        return torch.zeros_like(scores).scatter_(-1, top.indices, F.relu(top.values))

    def encode(self, x):
        """Features (n, features) of raw stream vectors (n, width)."""
        return self.sparse(self.scores(x / self.scale))

    def decode(self, features):
        return (features @ self.dictionary + self.bias) * self.scale

    def forward(self, x):
        features = self.encode(x)
        return self.decode(features), features

    def loss(self, x):
        """The training loss on raw vectors x (n, width), and its parts. Also keeps count of which features fire."""
        scaled = x / self.scale
        scores = self.scores(scaled)
        features = self.sparse(scores)
        error = scaled - (features @ self.dictionary + self.bias)
        mse = error.pow(2).sum(-1).mean() / self.width
        parts = {"mse": mse, "active": (features > 0).float().sum(-1).mean()}
        total = mse
        if self.k is None:
            parts["l1"] = features.sum(-1).mean()                         # the directions have length 1, so this is the usual penalty
            total = total + self.l1 * parts["l1"]
        with torch.no_grad():
            fired = (features > 0).any(0)
            self.unused_for += len(x)
            self.unused_for[fired] = 0
        if self.k is not None and self.aux_k:
            unused = self.unused_for > self.dead_after
            if int(unused.sum()) > 0:
                masked = scores.masked_fill(~unused, -float("inf"))
                top = masked.topk(min(self.aux_k, int(unused.sum())), dim=-1)
                extra = torch.zeros_like(scores).scatter_(-1, top.indices, F.relu(top.values))
                aux = (error.detach() - extra @ self.dictionary).pow(2).sum(-1).mean() / self.width
                parts["aux"] = aux
                total = total + aux / 32
        parts["loss"] = total
        return total, parts

    @torch.no_grad()
    def remove_parallel_gradient(self):
        """Take out of the dictionary's gradient the part that would only change a direction's length."""
        if self.dictionary.grad is not None:
            along = (self.dictionary.grad * self.dictionary).sum(1, keepdim=True)
            self.dictionary.grad -= along * self.dictionary


def save(model, path, **extra):
    settings = dict(width=model.width, features=model.features, k=model.k, l1=model.l1, aux_k=model.aux_k, dead_after=model.dead_after)
    torch.save({"settings": settings, "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = SparseAutoencoder(**stored["settings"])
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored
