"""Score every trained autoencoder, and compare its features with plain directions in the same model.

    python3 evaluate.py

For each autoencoder: how well it rebuilds the stream, how many features it uses per token, how much of the language
model's loss survives when the rebuilt stream is put back, how many features never fire, and how single-minded the
features are. The same single-mindedness is measured for the stream's own coordinates, its principal components,
random directions and the feed-forward neurons. Writes results/evaluation.json and results/features.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from sae import autoencoder as ae
from sae import data, features
from sae.model import load
from train_sae import AT, RUNS

ROOT = pathlib.Path(__file__).resolve().parent
MAIN = "topk-4096-k32"
STRONGEST = 200                    # how many of each feature's largest values are looked at
LEAST = 50                         # a feature needs this many firings among them to be scored
ROWS, PIECE = 16, 4096             # windows per language-model pass; vectors per autoencoder pass


class Tally:
    """Everything counted for one set of features while the held-out text goes by."""

    def __init__(self, count, device, vocab=None):
        """vocab: for sparse features, also count every firing by the token it is on."""
        self.strongest = features.Strongest(count, STRONGEST, device)
        self.fired = torch.zeros(count, dtype=torch.long, device=device)
        self.total = torch.zeros(count, device=device)
        self.by_token = torch.zeros(count, vocab, dtype=torch.int32, device=device) if vocab else None
        self.active = 0
        self.error = 0.0

    def add(self, values, where, error=None, ids=None):
        self.strongest.add(values, where)
        self.fired += (values > 0).sum(0)
        self.total += values.clamp(min=0).sum(0)
        self.active += int((values > 0).sum())
        if error is not None:
            self.error += float(error)
        if self.by_token is not None:
            row, feature = (values > 0).nonzero(as_tuple=True)
            flat = feature * self.by_token.shape[1] + ids[row]
            self.by_token.view(-1).index_add_(0, flat, torch.ones(len(flat), dtype=torch.int32, device=flat.device))


def single_mindedness(tally, tokens, seen):
    """How often a feature's strongest firings sit on one and the same token, or come just before one and the same
    token, and how many different tokens the features that pass are about. Features that fired fewer than LEAST times
    among their strongest are left out."""
    where = tally.strongest.where.cpu()
    fired = (tally.strongest.values.cpu() > 0) & (where >= 0)
    here = torch.where(fired, torch.from_numpy(tokens[where.clamp(min=0).numpy()].astype(np.int64)), torch.tensor(-1))
    after = torch.where(fired, torch.from_numpy(tokens[(where.clamp(min=0) + 1).numpy()].astype(np.int64)), torch.tensor(-1))
    on, on_token = features.sameness(here, LEAST)
    before, before_token = features.sameness(after, LEAST)
    scored = fired.sum(1).numpy() >= LEAST
    best = np.maximum(on, before)[scored]
    minded, different, largest, commonest = features.targets(on, on_token, before, before_token, scored)
    extra = {}
    if tally.by_token is not None:                                        # the stricter test: every firing, not the strongest 200
        most, top_token = tally.by_token.max(1)
        share = (most / tally.fired.clamp(min=1)).cpu().numpy()
        exclusive = scored & (share >= 0.9)
        extra = {"exclusive": int(exclusive.sum()), "share_exclusive": float(exclusive.mean()), "exclusive_tokens": int(len(set(top_token.cpu().numpy()[exclusive].tolist()))),
                 "median_share_of_all_firings_on_one_token": float(np.median(share[scored])) if scored.any() else 0.0}
    summary = {"scored": int(scored.sum()), "median_same_token": float(np.median(on[scored])) if scored.any() else 0.0,
               "median_best": float(np.median(best)) if scored.any() else 0.0,
               "share_single_minded": float((best >= 0.9).mean()) if scored.any() else 0.0,
               "single_minded": int(minded.sum()), "different_tokens": different, "share_about_the_commonest_token": largest, "commonest_token": commonest,
               "share_on_one_token": float((on[scored] >= 0.9).mean()) if scored.any() else 0.0,
               "share_before_one_token": float(((before[scored] >= 0.9) & (on[scored] < 0.9)).mean()) if scored.any() else 0.0,
               "never_fired": float((tally.fired.cpu().numpy() == 0).mean()), "fire_on_over_a_tenth": float((tally.fired.cpu().numpy() > 0.1 * seen).mean()), **extra}
    detail = {"on": on, "on_token": on_token, "before": before, "before_token": before_token, "scored": scored}
    if tally.by_token is not None:
        detail.update({"all_share": share, "all_token": top_token.cpu().numpy(), "all_count": most.cpu().numpy()})
    return summary, detail


def examples(tally, detail, tokens, tokenizer, seen, how_many=8):
    """A few features of each kind: the token they fire on or before, how often they fire, the tokens that account
    for most of their firings, and three places from among their strongest. `Fires on one token` examples are taken
    from features that pass the stricter test on every firing; `neither` from features that fire on between 0.1% and
    2% of tokens, so that they are not the few that fire nearly everywhere."""
    frequency = tally.fired.cpu().numpy() / seen
    where = tally.strongest.where.cpu().numpy()
    picked, used = [], set()

    def show(feature, kind, token):
        places = []
        for position in where[feature][:60:20]:
            before = tokenizer.decode(tokens[max(0, position - 9):position].tolist())
            places.append(before + "[" + tokenizer.decode([int(tokens[position])]) + "]" + tokenizer.decode(tokens[position + 1:position + 3].tolist()))
        counts = tally.by_token[feature]
        most = counts.topk(6)
        common = [[tokenizer.decode([int(t)]), float(c) / max(1, int(tally.fired[feature]))] for c, t in zip(most.values, most.indices) if c > 0]
        picked.append({"feature": int(feature), "kind": kind, "token": tokenizer.decode([int(token)]) if token >= 0 else None,
                       "share_of_strongest": float(max(detail["on"][feature], detail["before"][feature])), "fires_on_share_of_tokens": float(frequency[feature]),
                       "commonest_tokens": common, "places": places})

    def choose(kind, fits, token):
        count = 0
        for feature in np.argsort(-frequency):
            if detail["scored"][feature] and fits(feature) and (token is None or (kind, int(token[feature])) not in used):
                if token is not None:
                    used.add((kind, int(token[feature])))
                show(feature, kind, -1 if token is None else token[feature])
                count += 1
                if count == how_many:
                    break

    choose("fires on one token", lambda f: detail["all_share"][f] >= 0.9, detail["all_token"])
    choose("fires before one token", lambda f: detail["before"][f] >= 0.9 and detail["on"][f] < 0.5, detail["before_token"])
    choose("neither", lambda f: max(detail["on"][f], detail["before"][f]) < 0.25 and 0.001 <= frequency[f] <= 0.02, None)
    return picked


@torch.no_grad()
def removing_features(model, autoencoder, tokens, device, rows=256, seed=0):
    """Take the strongest active feature out of the stream at one place per window, and compare the change in the
    model's next-token prediction with taking out a random direction of the same length."""
    g = torch.Generator().manual_seed(seed)
    context = model.config.context
    x = data.windows(tokens, 0, rows, context)[:, :-1].to(device)
    position = torch.randint(8, context, (rows,), generator=g).to(device)
    there = model.stream(x, AT)[torch.arange(rows, device=device), position]
    found = autoencoder.encode(there)
    value, feature = found.max(1)
    change = value[:, None] * autoencoder.dictionary[feature] * autoencoder.scale
    random = torch.nn.functional.normalize(torch.randn(rows, model.config.width, generator=g), dim=1).to(device) * change.norm(dim=1, keepdim=True)
    real, chance = features.effect_of_removing(model, x, AT, position, change), features.effect_of_removing(model, x, AT, position, random)
    return {"places": rows, "mean_change_feature": float(real.mean()), "mean_change_random_direction": float(chance.mean()),
            "median_change_feature": float(real.median()), "median_change_random_direction": float(chance.median()),
            "share_of_stream_length_removed": float((change.norm(dim=1) / there.norm(dim=1)).mean())}


@torch.no_grad()
def swapping_features(model, autoencoder, tally, detail, occurrences, tokens, device, first, rows=512, piece=128, seed=0):
    """Edit the model's reading of one token. A token's own feature is taken from the single-minded features whose
    strongest firings are on that token: the one that best separates the token from all others over every firing
    (the largest harmonic mean of the share of its firings that are on the token and the share of the token's places
    it fires on). At places where such a feature is active, take it out of the stream and put in the feature of
    another token, at that feature's usual strength. Then see how far the next-token prediction has moved towards what the model predicts when the token
    itself is replaced. The other token is either the most similar one that has a feature (by the model's token
    embeddings) or any token that has one. The same is done with two random directions of the same lengths, and
    with every feature at once: all the features of the stream as it is, exchanged for all those of the stream with
    the other token.
    `first`: where in the token file to start, so that these are not the windows the features were chosen on."""
    context = model.config.context
    best = {}                                                             # token -> (score, feature, precise, caught)
    for feature in np.nonzero(detail["scored"] & (detail["on"] >= 0.9))[0]:
        token = int(detail["on_token"][feature])
        hits = int(tally.by_token[feature, token])
        precise, caught = hits / max(1, int(tally.fired[feature])), hits / max(1, int(occurrences[token]))
        score = 2 * precise * caught / max(precise + caught, 1e-9)
        if token not in best or score > best[token][0]:
            best[token] = (score, int(feature), precise, caught)
    feature_of = {token: found[1] for token, found in best.items()}
    known = torch.tensor(sorted(feature_of))
    table = torch.full((model.config.vocab,), -1, dtype=torch.long)       # token -> its feature
    table[known] = torch.tensor([feature_of[int(t)] for t in known])
    number = torch.full((model.config.vocab,), -1, dtype=torch.long)      # token -> its place in `known`
    number[known] = torch.arange(len(known))
    embedded = torch.nn.functional.normalize(model.embed.weight[known.to(device)].float(), dim=1)
    alike = (embedded @ embedded.T).fill_diagonal_(-1.0)
    most_similar = known[alike.argmax(1).cpu()]
    usual = (tally.total / tally.fired.clamp(min=1)).float().to(device)
    out = {"tokens_with_a_feature": len(known), "median_share_of_the_features_firings_on_its_token": float(np.median([b[2] for b in best.values()])),
           "median_share_of_the_tokens_places_its_feature_fires_on": float(np.median([b[3] for b in best.values()]))}
    for kind in ("the most similar token", "any token"):
        g = torch.Generator().manual_seed(seed)
        sums, closer, places = np.zeros(4), np.zeros(2), 0
        for start in range(0, rows, piece):
            x = data.windows(tokens, first + start * context, piece, context)[:, :-1]
            has = table[x] >= 0
            has[:, :8] = False
            keep = has.any(1)
            x, has = x[keep], has[keep]
            position = torch.multinomial(has.float(), 1, generator=g)[:, 0]
            row = torch.arange(len(x))
            old = x[row, position]
            if kind == "any token":
                new = known[torch.randint(0, len(known) - 1, (len(x),), generator=g)]
                new = torch.where(new == old, known[-1], new)             # never the token already there
            else:
                new = most_similar[number[old]]
            other = x.clone()
            other[row, position] = new
            x, other, position = x.to(device), other.to(device), position.to(device)
            there = model.stream(x, AT)[row.to(device), position]
            gone, put = table[old].to(device), table[new].to(device)
            value = autoencoder.encode(there)[row.to(device), gone]
            active = value > 0                                            # only where the token's feature really fired
            x, other, position, value, gone, put, there = x[active], other[active], position[active], value[active], gone[active], put[active], there[active]
            change = (usual[put][:, None] * autoencoder.dictionary[put] - value[:, None] * autoencoder.dictionary[gone]) * autoencoder.scale
            directions = torch.nn.functional.normalize(torch.randn(2, len(x), model.config.width, generator=g), dim=-1).to(device)
            chance = (usual[put][:, None] * directions[0] - value[:, None] * directions[1]) * autoencoder.scale
            wanted = model.stream(other, AT)[torch.arange(len(x), device=device), position]
            every = autoencoder(wanted)[0] - autoencoder(there)[0]        # the autoencoder's whole account of the difference
            before, after = features.effect_of_swapping(model, x, other, AT, position, change)
            _, random = features.effect_of_swapping(model, x, other, AT, position, chance)
            _, whole = features.effect_of_swapping(model, x, other, AT, position, every)
            sums += [float(before.sum()), float(after.sum()), float(random.sum()), float(whole.sum())]
            closer += [float((after < before).sum()), float((random < before).sum())]
            places += len(x)
        before, after, random, whole = sums / places
        out[kind] = {"places": places, "distance_before": before, "distance_after_swapping_features": after, "distance_after_swapping_random_directions": random,
                     "distance_after_swapping_every_feature": whole, "share_of_the_way_features": 1 - after / before,
                     "share_of_the_way_random_directions": 1 - random / before, "share_of_the_way_every_feature": 1 - whole / before,
                     "share_of_places_closer_features": closer[0] / places, "share_of_places_closer_random_directions": closer[1] / places}
    pairs = [(int(t), int(u)) for t, u in zip(known, most_similar)]
    order = np.argsort([-int(occurrences[t]) for t, _ in pairs])
    out["most_similar_pairs"] = [pairs[i] for i in order[:400]]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=data.DATA)
    parser.add_argument("--tokens", type=int, default=1_000_000, help="held-out tokens to look at")
    parser.add_argument("--device", default="cpu", help="cpu by default: everything here is counted, and the counts must be exact")
    arguments = parser.parse_args()
    device = arguments.device
    torch.set_num_threads(6)
    tokenizer, folder = data.prepare(arguments.data)
    model = load(ROOT / "weights/lm.pt", device)[0]
    tokens = data.tokens(folder, "valid")
    context, width = model.config.context, model.config.width
    autoencoders = {run: ae.load(ROOT / f"weights/{run}.pt", device)[0] for run in RUNS if (ROOT / f"weights/{run}.pt").exists()}
    first = data.windows(tokens, 0, 64, context)[:, :-1].to(device)
    sample = model.stream(first, AT).reshape(-1, width)
    mean = sample.mean(0)
    plain = {kind: features.directions(kind, sample.cpu()).to(device) for kind in ("axes", "principal", "random")}
    tallies = {name: Tally(a.features, device, model.config.vocab) for name, a in autoencoders.items()}
    tallies.update({kind: Tally(len(d), device) for kind, d in plain.items()})
    tallies["neurons"] = Tally(2 * model.config.hidden, device)
    windows, seen, variance = arguments.tokens // context, 0, 0.0
    occurrences = torch.zeros(model.config.vocab, dtype=torch.long)
    for start in range(0, windows, ROWS):
        x = data.windows(tokens, start * context, ROWS, context)[:, :-1].to(device)
        where = (torch.arange(start, start + ROWS)[:, None] * context + torch.arange(context)).reshape(-1)
        with torch.no_grad():
            vectors = model.stream(x, AT).reshape(-1, width)
            inside = model.neurons(x, AT).reshape(len(vectors), -1)
            for piece in range(0, len(vectors), PIECE):
                v, w, ids = vectors[piece:piece + PIECE], where[piece:piece + PIECE], x.reshape(-1)[piece:piece + PIECE]
                variance += float((v - mean).pow(2).sum())
                for name, autoencoder in autoencoders.items():
                    found = autoencoder.encode(v)
                    tallies[name].add(found, w, (v - autoencoder.decode(found)).pow(2).sum(), ids)
                for kind, d in plain.items():
                    tallies[kind].add((v - mean) @ d.T, w)
                tallies["neurons"].add(torch.cat([inside[piece:piece + PIECE], -inside[piece:piece + PIECE]], 1), w)
        seen += len(vectors)
        occurrences += torch.bincount(x.reshape(-1).cpu(), minlength=model.config.vocab)
    results, details = {"tokens": seen, "at": AT, "autoencoders": {}, "plain": {}}, {}
    for name, tally in tallies.items():
        summary, details[name] = single_mindedness(tally, tokens, seen)
        if summary["commonest_token"]:                                    # ("on" or "before", token id) -> readable
            summary["commonest_token"] = [summary["commonest_token"][0], tokenizer.decode([summary["commonest_token"][1]])]
        if name in autoencoders:
            a = autoencoders[name]
            summary.update({"features": a.features, "k": a.k, "l1": a.l1, "active_per_token": tally.active / seen, "unexplained_variance": tally.error / variance,
                            **{f"loss_{k}": v for k, v in features.spliced_losses(model, a, tokens, AT, device).items()}})
            training = json.loads((ROOT / f"results/sae_{name}.json").read_text())
            summary.update({"minutes": training["minutes"], "vectors": training["vectors"]})
            results["autoencoders"][name] = summary
            print(f"{name}: {summary['active_per_token']:.1f} active, unexplained {100 * summary['unexplained_variance']:.1f}%, loss recovered "
                  f"{100 * summary['loss_recovered']:.1f}% ({summary['loss_clean']:.3f} -> {summary['loss_spliced']:.3f}; zero {summary['loss_zero']:.2f}), never fired "
                  f"{100 * summary['never_fired']:.1f}%, single-minded {100 * summary['share_single_minded']:.0f}% of {summary['scored']} "
                  f"about {summary['different_tokens']} tokens; by every firing {100 * summary['share_exclusive']:.0f}% about "
                  f"{summary['exclusive_tokens']} tokens", flush=True)
        else:
            results["plain"][name] = summary
            print(f"{name}: single-minded {100 * summary['share_single_minded']:.0f}% of {summary['scored']} directions about {summary['different_tokens']} tokens "
                  f"({100 * summary['share_about_the_commonest_token']:.0f}% of them {summary['commonest_token']}), median {summary['median_best']:.2f}", flush=True)
    if MAIN in autoencoders:
        results["removing_a_feature"] = removing_features(model, autoencoders[MAIN], tokens, device)
        print("removing a feature:", json.dumps(results["removing_a_feature"]))
        results["swapping_a_feature"] = {}
        for name in sorted((n for n in autoencoders if n.startswith("topk-4096")), key=lambda n: autoencoders[n].k):
            swapped = swapping_features(model, autoencoders[name], tallies[name], details[name], occurrences, tokens, device, first=seen)
            pairs = [[tokenizer.decode([t]), tokenizer.decode([u])] for t, u in swapped.pop("most_similar_pairs")]
            if name == MAIN:
                swapped["most_similar_pairs"] = pairs
            results["swapping_a_feature"][name] = swapped
            near, any_token = swapped["the most similar token"], swapped["any token"]
            print(f"swapping a feature, {name}: {swapped['tokens_with_a_feature']} tokens have one (it fires on "
                  f"{100 * swapped['median_share_of_the_tokens_places_its_feature_fires_on']:.0f}% of the token's places; "
                  f"{100 * swapped['median_share_of_the_features_firings_on_its_token']:.0f}% of its firings are on the token). Most similar token: "
                  f"{100 * near['share_of_the_way_features']:.1f}% of the way (random directions {100 * near['share_of_the_way_random_directions']:.1f}%, every feature "
                  f"{100 * near['share_of_the_way_every_feature']:.1f}%), over {near['places']} places, distance {near['distance_before']:.2f}. Any token: "
                  f"{100 * any_token['share_of_the_way_features']:.1f}% ({100 * any_token['share_of_the_way_random_directions']:.1f}%, "
                  f"{100 * any_token['share_of_the_way_every_feature']:.1f}%)", flush=True)
            if name == MAIN:
                print("  pairs:", ", ".join(f"{a!r}->{b!r}" for a, b in pairs[:40]))
        shown = examples(tallies[MAIN], details[MAIN], tokens, tokenizer, seen)
        (ROOT / "results/features.json").write_text(json.dumps(shown, indent=1, ensure_ascii=True) + "\n")
        for row in shown:
            print(f"  feature {row['feature']} ({row['kind']}, {row['token']!r}, fires on {100 * row['fires_on_share_of_tokens']:.2f}% of tokens): "
                  + ", ".join(f"{t!r} {100 * c:.0f}%" for t, c in row["commonest_tokens"]) + f"  e.g. {row['places'][0]!r}")
        sizes = [name for name in ("topk-1024-k32", MAIN, "topk-16384-k32") if name in autoencoders]
        results["same_features_in_a_bigger_dictionary"] = {
            f"{small} in {big}": float(features.closest(autoencoders[small].dictionary.detach(), autoencoders[big].dictionary.detach()).median())
            for small, big in zip(sizes, sizes[1:])}
        results["same_features_in_a_bigger_dictionary"]["two random directions"] = float(
            features.closest(plain["random"][:width], torch.nn.functional.normalize(torch.randn(4096, width, generator=torch.Generator().manual_seed(0)), dim=1).to(device)).median())
        print("matching features across sizes:", json.dumps(results["same_features_in_a_bigger_dictionary"]))
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
