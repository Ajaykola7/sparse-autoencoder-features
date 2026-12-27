import pathlib
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import train_sae
from sae import data, features
from sae.autoencoder import SparseAutoencoder, load, save
from sae.model import GPT, Config
from sae.tokenizer import END, Tokenizer

SMALL = Config(vocab=50, width=32, layers=3, heads=4, context=16, hidden=48)


def small(seed=0):
    torch.manual_seed(seed)
    return GPT(SMALL).eval()


def planted(count, width, per_vector, n, seed=0):
    """Vectors that really are sums of a few directions out of `count`: (vectors, the true directions)."""
    g = torch.Generator().manual_seed(seed)
    true = F.normalize(torch.randn(count, width, generator=g), dim=1)
    which = torch.stack([torch.randperm(count, generator=g)[:per_vector] for _ in range(n)])
    strength = 1.0 + torch.rand(n, per_vector, generator=g)
    return torch.einsum("nk,nkd->nd", strength, true[which]), true


class Identity:
    def __call__(self, x):
        return x, None


class Nothing:
    def __call__(self, x):
        return torch.zeros_like(x), None


class Autoencoder(unittest.TestCase):
    def test_top_k_keeps_k_and_relu_keeps_the_positive(self):
        torch.manual_seed(0)
        x = torch.randn(40, 16)
        top = SparseAutoencoder(16, 64, k=5)
        found = top.encode(x)
        self.assertEqual(found.shape, (40, 64))
        self.assertTrue(bool(((found > 0).sum(1) <= 5).all()) and bool((found >= 0).all()))
        scores = top.scores(x / top.scale)
        kept = found > 0
        self.assertTrue(bool((scores[kept].view(-1) >= scores.topk(5, 1).values.min(1).values.repeat_interleave(kept.sum(1)) - 1e-6).all()))
        relu = SparseAutoencoder(16, 64, l1=0.1)
        torch.testing.assert_close(relu.encode(x), F.relu(relu.scores(x)))
        self.assertEqual(relu(x)[0].shape, x.shape)

    def test_directions_stay_at_length_one(self):
        model = SparseAutoencoder(16, 64, k=4)
        torch.testing.assert_close(model.dictionary.norm(dim=1), torch.ones(64))
        torch.testing.assert_close(model.encoder.weight, model.dictionary)       # the encoder starts as the dictionary's mirror
        x = torch.randn(64, 16, generator=torch.Generator().manual_seed(0))
        model.loss(x)[0].backward()
        model.remove_parallel_gradient()
        self.assertLess((model.dictionary.grad * model.dictionary).sum(1).abs().max().item(), 1e-6)
        with torch.no_grad():
            model.dictionary -= 0.5 * model.dictionary.grad
        model.normalise()
        torch.testing.assert_close(model.dictionary.norm(dim=1), torch.ones(64))

    def test_scale_and_bias_from_the_data(self):
        x = 7.0 * torch.randn(5000, 16, generator=torch.Generator().manual_seed(0)) + 3.0
        model = SparseAutoencoder(16, 64, k=4)
        model.fit_scale(x)
        centred = x / model.scale - model.bias
        self.assertAlmostEqual(centred.pow(2).sum(1).mean().item(), 16.0, places=3)
        self.assertLess(centred.mean(0).abs().max().item(), 1e-4)
        torch.testing.assert_close(model.decode(torch.zeros(1, 64))[0], x.mean(0), atol=1e-4, rtol=1e-4)   # no features: the mean

    def test_loss_and_its_parts(self):
        x = torch.randn(32, 16, generator=torch.Generator().manual_seed(0))
        model = SparseAutoencoder(16, 64, l1=0.5)
        total, parts = model.loss(x)
        found = model.encode(x)
        self.assertAlmostEqual(parts["mse"].item(), (x - model.decode(found)).pow(2).sum(1).mean().item() / 16, places=5)
        self.assertAlmostEqual(parts["l1"].item(), found.sum(1).mean().item(), places=5)
        self.assertAlmostEqual(total.item(), parts["mse"].item() + 0.5 * parts["l1"].item(), places=5)
        self.assertAlmostEqual(parts["active"].item(), (found > 0).float().sum(1).mean().item(), places=5)
        self.assertNotIn("l1", SparseAutoencoder(16, 64, k=4).loss(x)[1])

    def test_unused_features_are_counted_and_given_work(self):
        x = torch.randn(100, 16, generator=torch.Generator().manual_seed(0))
        model = SparseAutoencoder(16, 64, k=2, dead_after=250)
        fired = (model.encode(x) > 0).any(0)
        _, parts = model.loss(x)
        self.assertTrue(bool((model.unused_for[fired] == 0).all()) and bool((model.unused_for[~fired] == 100).all()))
        self.assertNotIn("aux", parts)
        for _ in range(2):
            _, parts = model.loss(x)                                             # the same vectors: the same features stay unused
        self.assertTrue(bool((model.unused_for[~fired] == 300).all()))
        self.assertIn("aux", parts)
        model.dictionary.grad = None
        model.loss(x)[0].backward()
        self.assertGreater(model.encoder.weight.grad[~fired].abs().sum().item(), 0)   # the unused ones now get a gradient

    def test_saving(self):
        model = SparseAutoencoder(16, 64, k=4)
        model.fit_scale(3 * torch.randn(100, 16, generator=torch.Generator().manual_seed(0)))
        x = torch.randn(8, 16, generator=torch.Generator().manual_seed(1))
        with tempfile.TemporaryDirectory() as folder:
            save(model, pathlib.Path(folder) / "a.pt", run="x")
            again, stored = load(pathlib.Path(folder) / "a.pt")
        torch.testing.assert_close(again(x)[0], model(x)[0])
        self.assertEqual((stored["run"], again.k, again.features), ("x", 4, 64))

    def test_it_finds_directions_that_were_put_there(self):
        """Vectors built as sums of 3 of 48 known directions in 24 dimensions: nearly every one is found again.
        (On the seeds tried, 46 to 48 of the 48 are matched and the error falls to a tenth; the test asks for 40 and
        a quarter.)"""
        vectors, true = planted(48, 24, 3, 40_000)
        torch.manual_seed(0)
        model = SparseAutoencoder(24, 96, k=3, dead_after=20_000)
        g = torch.Generator().manual_seed(1)
        stream = ((vectors[torch.randint(0, len(vectors), (1024,), generator=g)], None) for _ in range(10 ** 9))
        history = train_sae.fit(model, stream, steps=3000, lr=2e-3)
        self.assertLess(history[-1]["mse"], 0.25 * history[0]["mse"])
        self.assertGreaterEqual(int((features.closest(true, model.dictionary.detach()) > 0.9).sum()), 40)


class Model(unittest.TestCase):
    def setUp(self):
        self.model = small()
        self.x = torch.randint(0, 50, (3, 12), generator=torch.Generator().manual_seed(0))

    def test_the_future_is_hidden(self):
        changed = self.x.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % 50
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.x)[0][:, :8], self.model(changed)[0][:, :8], atol=1e-5, rtol=1e-5)

    def test_reading_and_replacing_the_stream(self):
        seen = {}

        def keep(stream):
            seen["stream"] = stream
            return stream
        with torch.no_grad():
            plain = self.model(self.x)[0]
            torch.testing.assert_close(self.model(self.x, None, 2, keep)[0], plain)          # putting it back unchanged
            torch.testing.assert_close(seen["stream"], self.model.stream(self.x, 2))
            torch.testing.assert_close(self.model.stream(self.x, 0), self.model.embed(self.x))
            zeroed = self.model(self.x, None, 2, torch.zeros_like)[0]
            self.assertGreater((zeroed - plain).abs().max().item(), 1e-3)
            torch.testing.assert_close(zeroed[0], zeroed[1])                     # with the stream gone, the text no longer matters

    def test_tokenizer_round_trip(self):
        text = "Once upon a time, caf\u00e9 \u65e5\u672c!" + END + " The end."
        tokenizer = Tokenizer.train("Once upon a time there was a time. " * 20, 300)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)


class Measuring(unittest.TestCase):
    def setUp(self):
        self.model = small()
        self.tokens = (np.arange(6000) * 7 % 50).astype(np.uint16)

    def test_stream_batches_keep_vectors_and_tokens_together(self):
        stream = iter(features.Stream(self.model, self.tokens, at=0, device="cpu", size=20, rows=4, seed=0))
        vectors, ids = next(stream)
        self.assertEqual((vectors.shape, ids.shape), ((20, 32), (20,)))
        with torch.no_grad():
            torch.testing.assert_close(vectors, self.model.embed(ids))           # after block 0 the stream is the token's embedding
        self.assertGreater(len(set(ids.tolist())), 3)
        deeper = next(iter(features.Stream(self.model, self.tokens, at=2, device="cpu", size=20, rows=4, seed=0)))[0]
        self.assertGreater((deeper - vectors).abs().max().item(), 1e-3)

    def test_loss_recovered(self):
        self.assertEqual(features.loss_recovered(2.0, 2.0, 5.0), 1.0)
        self.assertEqual(features.loss_recovered(2.0, 5.0, 5.0), 0.0)
        self.assertAlmostEqual(features.loss_recovered(2.0, 2.3, 5.0), 0.9)
        perfect = features.spliced_losses(self.model, Identity(), self.tokens, 2, "cpu", windows=4, rows=2)
        self.assertAlmostEqual(perfect["recovered"], 1.0, places=5)
        self.assertAlmostEqual(perfect["clean"], perfect["spliced"], places=5)
        useless = features.spliced_losses(self.model, Nothing(), self.tokens, 2, "cpu", windows=4, rows=2)
        self.assertAlmostEqual(useless["recovered"], 0.0, places=5)

    def test_strongest_keeps_the_largest_and_where(self):
        g = torch.Generator().manual_seed(0)
        values = torch.rand(300, 5, generator=g)
        keeper = features.Strongest(5, 4)
        for start in range(0, 300, 70):
            keeper.add(values[start:start + 70], torch.arange(start, min(start + 70, 300)) + 1000)
        best = values.topk(4, dim=0)
        torch.testing.assert_close(keeper.values, best.values.T)
        torch.testing.assert_close(keeper.where, best.indices.T + 1000)

    def test_sameness(self):
        share, which = features.sameness(torch.tensor([[7, 7, 7, 7], [1, 2, 2, 3], [5, -1, -1, -1], [-1, -1, -1, -1]]), least=2)
        self.assertEqual(share.tolist(), [1.0, 0.5, 0.0, 0.0])                   # a row with too few entries scores nothing
        self.assertEqual(which.tolist(), [7, 2, -1, -1])

    def test_what_single_minded_features_are_about(self):
        on = np.array([1.0, 0.95, 0.2, 0.3, 1.0, 0.5])
        before = np.array([0.1, 0.2, 0.92, 0.4, 0.0, 0.5])
        on_token, before_token = np.array([7, 7, 3, 4, 9, 1]), np.array([2, 2, 5, 6, 8, 1])
        scored = np.array([True, True, True, True, False, True])
        minded, different, largest, commonest = features.targets(on, on_token, before, before_token, scored)
        self.assertEqual(minded.tolist(), [True, True, True, False, False, False])   # the fifth was not scored, the others fall short
        self.assertEqual(different, 2)                                               # on token 7 twice, before token 5 once
        self.assertAlmostEqual(largest, 2 / 3)
        self.assertEqual(commonest, ("on", 7))
        self.assertEqual(features.targets(on, on_token, before, before_token, np.zeros(6, bool))[1:], (0, 0.0, None))

    def test_plain_directions(self):
        g = torch.Generator().manual_seed(0)
        vectors = torch.randn(4000, 6, generator=g) * torch.tensor([1.0, 9.0, 1.0, 1.0, 1.0, 1.0])
        axes = features.directions("axes", vectors)
        torch.testing.assert_close(axes, torch.cat([torch.eye(6), -torch.eye(6)]))
        principal = features.directions("principal", vectors)
        self.assertGreater(abs(principal[0, 1].item()), 0.99)                    # the first one is the direction that varies most
        for kind in ("principal", "random"):
            basis = features.directions(kind, vectors)[:6]
            torch.testing.assert_close(basis @ basis.T, torch.eye(6), atol=1e-4, rtol=0)
        with self.assertRaises(ValueError):
            features.directions("other", vectors)

    def test_effect_of_removing_a_direction(self):
        x = torch.randint(0, 50, (4, 12), generator=torch.Generator().manual_seed(0))
        position = torch.tensor([3, 5, 7, 9])
        nothing = features.effect_of_removing(self.model, x, 2, position, torch.zeros(4, 32))
        self.assertLess(nothing.abs().max().item(), 1e-6)
        with torch.no_grad():
            there = self.model.stream(x, 2)[torch.arange(4), position]
        everything = features.effect_of_removing(self.model, x, 2, position, there)
        self.assertTrue(bool((everything > 1e-4).all()))

    def test_effect_of_swapping_a_token(self):
        x = torch.randint(0, 50, (4, 12), generator=torch.Generator().manual_seed(0))
        position, rows = torch.tensor([3, 5, 7, 9]), torch.arange(4)
        other = x.clone()
        other[rows, position] = (x[rows, position] + 1) % 50
        before, after = features.effect_of_swapping(self.model, x, other, 2, position, torch.zeros(4, 32))
        self.assertGreater(before.min().item(), 1e-4)                            # the two tokens lead to different predictions
        torch.testing.assert_close(after, before)                                # and adding nothing changes nothing
        with torch.no_grad():
            difference = (self.model.stream(other, 2) - self.model.stream(x, 2))[rows, position]
        before, after = features.effect_of_swapping(self.model, x, other, 2, position, difference)
        self.assertLess(after.abs().max().item(), 1e-5)                          # the true difference turns one token into the other
        _, half = features.effect_of_swapping(self.model, x, other, 2, position, 0.5 * difference)
        self.assertTrue(bool(((half > after) & (half < before)).all()))

    def test_closest(self):
        a = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        b = torch.tensor([[3.0, 0.0], [1.0, 1.0]])
        torch.testing.assert_close(features.closest(a, b), torch.tensor([1.0, 0.5 ** 0.5]))


class Training(unittest.TestCase):
    def test_the_schedule(self):
        self.assertAlmostEqual(train_sae.learning_rate(0, 5000, 1.0), 1 / 200)
        self.assertEqual(train_sae.learning_rate(2000, 5000, 1.0), 1.0)
        self.assertAlmostEqual(train_sae.learning_rate(4500, 5000, 1.0), 0.5)

    def test_every_run_can_be_built(self):
        for name, settings in train_sae.RUNS.items():
            model = SparseAutoencoder(256, **settings)
            self.assertEqual(model.dictionary.shape, (settings["features"], 256), name)
            self.assertTrue((model.k is None) != (model.l1 == 0.0), name)        # one way of being sparse, not both

    def test_the_penalty_makes_relu_features_sparser(self):
        vectors, _ = planted(48, 24, 3, 20_000)
        active = []
        for l1 in (0.0005, 0.1):
            torch.manual_seed(0)
            model = SparseAutoencoder(24, 96, l1=l1)
            g = torch.Generator().manual_seed(1)
            stream = ((vectors[torch.randint(0, len(vectors), (512,), generator=g)], None) for _ in range(10 ** 9))
            active.append(train_sae.fit(model, stream, steps=1000, lr=2e-3)[-1]["active"])
            self.assertEqual(model.l1, l1)                                       # the gradual start is over
        self.assertLess(active[1], 0.5 * active[0])                             # about 10 against about 45 when tried

    def test_data_windows(self):
        tokens = np.arange(1000).astype(np.uint16)
        w = data.windows(tokens, 32, 3, 16)
        self.assertEqual(w.shape, (3, 17))
        self.assertEqual(w[:, 0].tolist(), [32, 48, 64])


if __name__ == "__main__":
    unittest.main()
