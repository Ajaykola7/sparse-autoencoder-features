"""A small GPT: pre-norm, RMSNorm, rotary positions, SwiGLU feed-forward layers, tied embeddings."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab: int = 4097
    width: int = 256
    layers: int = 6
    heads: int = 4
    context: int = 256
    hidden: int = 688


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def rotary(x, cos, sin):
    """Rotate each pair (first half, second half) of every head's channels by a position-dependent angle (Su et al.,
    2021), so that a query and a key meet with an angle that depends only on how far apart they are."""
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.out = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.width, config.hidden, bias=False)
        self.up = nn.Linear(config.width, config.hidden, bias=False)
        self.down = nn.Linear(config.hidden, config.width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(config.width), RMSNorm(config.width)
        self.attention = Attention(config)
        self.ffn = FeedForward(config)

    def forward(self, x, cos, sin):
        x = x + self.attention(self.norm1(x), cos, sin)
        return x + self.ffn(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        half = config.width // config.heads // 2
        angle = torch.arange(config.context)[:, None] * 10000.0 ** (-torch.arange(half) / half)
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        for name, p in self.named_parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, 0.0, 0.02 / (math.sqrt(2 * config.layers) if name.endswith(("out.weight", "down.weight")) else 1))

    def forward(self, idx, targets=None, at=None, edit=None):
        """Logits (b, t, vocab) and, with targets, the mean cross-entropy.

        The residual stream is the running sum every block reads from and adds to. With `at` and `edit`, the stream
        after block number `at` (1 is the first) is replaced by edit(stream) before the later blocks read it."""
        t = idx.shape[1]
        x = self.embed(idx)
        for number, block in enumerate(self.blocks, 1):
            x = block(x, self.cos[:t], self.sin[:t])
            if number == at and edit is not None:
                x = edit(x)
        logits = self.norm(x) @ self.embed.weight.T                              # tied input and output embeddings
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))

    @torch.no_grad()
    def stream(self, idx, at):
        """The residual stream after block number `at`, (b, t, width), without running the later blocks."""
        t = idx.shape[1]
        x = self.embed(idx)
        for block in self.blocks[:at]:
            x = block(x, self.cos[:t], self.sin[:t])
        return x

    @torch.no_grad()
    def neurons(self, idx, number):
        """What the feed-forward layer of block `number` computes inside, one value per hidden unit: (b, t, hidden)."""
        t = idx.shape[1]
        x = self.embed(idx)
        for block in self.blocks[:number - 1]:
            x = block(x, self.cos[:t], self.sin[:t])
        block = self.blocks[number - 1]
        x = x + block.attention(block.norm1(x), self.cos[:t], self.sin[:t])
        h = block.norm2(x)
        return F.silu(block.ffn.gate(h)) * block.ffn.up(h)

    @torch.no_grad()
    def generate(self, idx, steps, temperature=0.8, top_k=40, generator=None, end=None):
        """Continue each row of idx by up to `steps` tokens, stopping early once every row has produced `end`."""
        done = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
        for _ in range(steps):
            logits = self(idx[:, -self.config.context:])[0][:, -1].float() / temperature
            logits[logits < logits.topk(top_k, -1).values[:, -1:]] = -float("inf")
            nxt = torch.multinomial(logits.softmax(-1).cpu(), 1, generator=generator).to(idx.device)
            idx = torch.cat([idx, nxt], 1)
            if end is not None:
                done |= nxt[:, 0] == end
                if bool(done.all()):
                    break
        return idx


def save(model, path, **extra):
    torch.save({"config": asdict(model.config), "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(Config(**stored["config"]))
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored
