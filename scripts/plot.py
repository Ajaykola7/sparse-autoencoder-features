"""The figure in the README, from results/evaluation.json.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAIN = "topk-4096-k32"
PLAIN = (("neurons", "Feed-forward neurons"), ("axes", "The stream's own coordinates"), ("principal", "Principal components"), ("random", "Random directions"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    results = json.loads(arguments.results.read_text())
    found, plain = results["autoencoders"], results["plain"]
    figure, ((trade, minded), (sizes, cause)) = plt.subplots(2, 2, figsize=(13, 9.2))

    def added(r):
        return r["loss_spliced"] - r["loss_clean"]

    topk = sorted((r for name, r in found.items() if name.startswith("topk-4096")), key=lambda r: r["active_per_token"])
    relu = sorted((r for name, r in found.items() if name.startswith("relu")), key=lambda r: r["active_per_token"])
    trade.plot([r["active_per_token"] for r in topk], [added(r) for r in topk], "o-", color="#1a73e8", lw=2, label="TopK, 4,096 features")
    if relu:
        trade.plot([r["active_per_token"] for r in relu], [added(r) for r in relu], "s-", color="#f29900", lw=2, label="ReLU with a penalty, 4,096 features")
    for name, marker in (("topk-1024-k32", "v"), ("topk-16384-k32", "^")):
        if name in found:
            trade.plot(found[name]["active_per_token"], added(found[name]), marker, color="#188038", ms=8, label=f"TopK, {found[name]['features']:,} features")
    clean = next(iter(found.values()))["loss_clean"]
    trade.set_xscale("log")
    ticks = [t for t in (4, 8, 16, 32, 64, 128, 256) if trade.get_xlim()[0] <= t <= trade.get_xlim()[1]]
    trade.set_xticks(ticks)
    trade.set_xticklabels([str(t) for t in ticks])
    trade.minorticks_off()
    trade.set_ylim(bottom=0)
    trade.set_xlabel("features active per token (fewer is sparser)")
    trade.set_ylabel("loss added by putting the rebuilt stream back")
    trade.set_title(f"Faithful against sparse (the model's own loss: {clean:.2f})")
    trade.legend(frameon=False, fontsize=9)

    rows = [(MAIN, "Autoencoder features", "#1a73e8")] + [(name, label, "#9aa0a6") for name, label in PLAIN]
    rows = [(name, label, colour) for name, label, colour in rows if name in found or name in plain]
    values = [100 * (found.get(name) or plain[name])["share_single_minded"] for name, _, _ in rows]
    minded.barh(range(len(rows)), values, color=[c for _, _, c in rows])
    for i, ((name, _, _), value) in enumerate(zip(rows, values)):
        row = found.get(name) or plain[name]
        minded.text(value + 1, i, f"{value:.0f}% of {row['scored']:,} ({row['single_minded']:,}), about {row['different_tokens']:,} tokens", va="center", fontsize=9)
    minded.set_yticks(range(len(rows)))
    minded.set_yticklabels([label for _, label, _ in rows], fontsize=9)
    minded.invert_yaxis()
    minded.set_xlim(0, max(values) * 2.1 + 5)
    minded.set_xlabel("share whose strongest firings sit on, or just before, one token (%)")
    minded.set_title("Single-minded features")

    by_size = sorted((r for name, r in found.items() if name.startswith("topk") and name.endswith("k32")), key=lambda r: r["features"])
    x = range(len(by_size))
    for offset, (key, label, colour) in enumerate((("single_minded", "single-minded features", "#188038"), ("different_tokens", "different tokens they are about", "#a8dab5"))):
        bars = sizes.bar([i + 0.38 * (offset - 0.5) for i in x], [r[key] for r in by_size], 0.36, color=colour, label=label)
        for bar in bars:
            sizes.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01 + 20, f"{bar.get_height():,.0f}", ha="center", fontsize=9)
    sizes.set_xticks(list(x))
    sizes.set_xticklabels([f"{r['features']:,} features\nloss added {added(r):.3f}" for r in by_size])
    sizes.set_ylim(0, max(r["single_minded"] for r in by_size) * 1.22)
    sizes.set_ylabel("count")
    sizes.set_title("A bigger dictionary (32 active per token)")
    sizes.legend(frameon=False, fontsize=9, loc="upper left")

    swapped = results.get("swapping_a_feature")
    if swapped:
        names = sorted(swapped, key=lambda name: found[name]["k"])
        kind = "the most similar token"
        for offset, (key, label, colour) in enumerate((("share_of_the_way_features", "the token's own feature", "#1a73e8"),
                                                       ("share_of_the_way_random_directions", "two random directions of the same lengths", "#9aa0a6"))):
            values = [100 * swapped[name][kind][key] for name in names]
            bars = cause.bar([i + 0.38 * (offset - 0.5) for i in range(len(names))], values, 0.36, color=colour, label=label)
            for bar, value in zip(bars, values):
                cause.text(bar.get_x() + bar.get_width() / 2, max(value, 0) + 1.2, f"{value:.0f}%", ha="center", fontsize=9)
        every = [100 * swapped[name][kind]["share_of_the_way_every_feature"] for name in names]
        cause.axhline(min(every), color="#188038", lw=1.2, ls="--")
        cause.text(len(names) - 0.55, min(every) - 5.5, f"every feature at once: {min(every):.0f}% or more", ha="right", fontsize=9, color="#188038")
        cause.set_xticks(range(len(names)))
        cause.set_xticklabels([f"{found[name]['k']} features\nactive per token" for name in names], fontsize=9)
        cause.set_ylim(min(0, cause.get_ylim()[0]), 108)
        cause.set_ylabel("share of the way to the other token's prediction (%)")
        cause.set_title("Swapping a token's feature for that of the most similar token")
        cause.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.0, 0.66))
    for axis in (trade, minded, sizes, cause):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
