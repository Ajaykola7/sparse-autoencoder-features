"""Byte-level BPE (Sennrich et al., 2016; the byte-level form of GPT-2), trained from scratch.

Text is first cut into words (a space belongs to the word after it), then each word's UTF-8 bytes are merged pair by
pair in the order the merges were learned. Any byte sequence can be encoded, so nothing is ever unknown.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict

WORDS = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")
END = "<|endoftext|>"


def _merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.pieces = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.pieces.append(self.pieces[a] + self.pieces[b])
        self.end = len(self.pieces)                 # the one special token: end of a story
        self.size = self.end + 1
        self._cache = {}

    def _word(self, word):
        found = self._cache.get(word)
        if found is not None:
            return found
        ids = list(word.encode("utf-8"))
        while len(ids) > 1:
            rank, pair = min((self.rank.get(p, len(self.rank)), p) for p in zip(ids, ids[1:]))
            if rank == len(self.rank):
                break
            ids = _merge(ids, pair, 256 + rank)
        if len(self._cache) < 500_000:
            self._cache[word] = ids
        return ids

    def encode(self, text):
        out = []
        for k, story in enumerate(text.split(END)):
            if k:
                out.append(self.end)
            for word in WORDS.findall(story):
                out.extend(self._word(word))
        return out

    def decode(self, ids):
        return b"".join(END.encode() if i == self.end else self.pieces[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["merges"])

    @classmethod
    def train(cls, text, size):
        """Learn size - 257 merges from this text (ties go to the smaller pair, so the result is reproducible)."""
        counts = Counter()
        for story in text.split(END):
            counts.update(WORDS.findall(story))
        words = [list(w.encode("utf-8")) for w in counts]
        freq = list(counts.values())
        pairs, where = Counter(), defaultdict(set)
        for w, ids in enumerate(words):
            for p in zip(ids, ids[1:]):
                pairs[p] += freq[w]
                where[p].add(w)
        heap = [(-c, p) for p, c in pairs.items()]
        heapq.heapify(heap)
        merges = []
        while len(merges) < size - 257 and heap:
            count, best = heapq.heappop(heap)
            if pairs.get(best, 0) != -count or count == 0:
                continue                                                  # stale entry
            new, changed = 256 + len(merges), set()
            merges.append(best)
            for w in where.pop(best):
                ids = words[w]
                if len(ids) < 2:
                    continue
                for p in zip(ids, ids[1:]):
                    pairs[p] -= freq[w]
                    changed.add(p)
                ids = words[w] = _merge(ids, best, new)
                for p in zip(ids, ids[1:]):
                    pairs[p] += freq[w]
                    where[p].add(w)
                    changed.add(p)
            for p in changed:
                if pairs[p] > 0 and p != best:
                    heapq.heappush(heap, (-pairs[p], p))
            pairs.pop(best, None)
        return cls(merges)
