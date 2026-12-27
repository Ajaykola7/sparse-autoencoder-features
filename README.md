# sparse-autoencoder-features

Looking inside a language model. A sparse autoencoder rewrites the model's internal activations as a sum of a few
features taken from a large learned dictionary, in the hope that each feature means one thing. Written from scratch
in PyTorch: the language model, two kinds of sparse autoencoder, and the measurements that say whether the features
are faithful to the model, whether they are any more readable than what the model had already, and whether they do
what they seem to.

A TopK autoencoder with 4,096 features, 32 of them active per token, rebuilds the model's stream well enough that
putting the rebuilt stream back raises the model's loss on held-out text from 1.651 to 1.699; deleting the stream
raises it to 8.32. A ReLU autoencoder with an L1 penalty adds about three and a half times as much loss at similar
sparsity. 38% of the features have their 200 strongest firings on one and the same token, 460 different tokens
between them. 22% of random directions pass that test too, but they are about 17 tokens and 60% of them about a
single one. Held to every firing in place of the strongest, only 1% of the features belong to one token, and 7% when
8 are active per token. Swapping a token's own feature for that of the most similar token moves the model's next
prediction 19% of the way to what it predicts when the token itself is replaced, and 35% with 8 active features; two
random directions of the same lengths move it 3 to 5%, and swapping every feature at once 98%.

## Results

![Loss added against features active per token for TopK and ReLU autoencoders; share of single-minded directions
for autoencoder features, neurons, coordinates, principal components and random directions; counts for three
dictionary sizes; and how far swapping a token's feature moves the prediction](docs/overview.png)

Everything is measured on a million held-out tokens. The model's own loss on the text used for the loss columns is
1.651, and 8.318 with the stream after block 3 deleted.

**Faithful and sparse.** *Loss* is the model's loss with the rebuilt stream in place of the real one.

| Autoencoder | Features | Active per token | Variance unexplained | Loss | Loss recovered | Never fired |
|---|---|---|---|---|---|---|
| TopK | 4,096 | 8 | 9.8% | 1.747 | 98.5% | 0.6% |
| | 4,096 | 16 | 7.5% | 1.712 | 99.1% | 0 |
| | **4,096** | **32** | **6.2%** | **1.699** | **99.3%** | **0** |
| | 4,096 | 64 | 5.2% | 1.687 | 99.5% | 0 |
| | 1,024 | 32 | 9.7% | 1.735 | 98.7% | 0 |
| | 16,384 | 32 | 4.9% | 1.684 | 99.5% | 0.1% |
| ReLU, penalty 0.016 | 4,096 | 6.2 | 24.9% | 2.143 | 92.6% | 0 |
| penalty 0.012 | 4,096 | 10.3 | 20.4% | 1.997 | 94.8% | 0.02% |
| penalty 0.008 | 4,096 | 21.4 | 15.4% | 1.867 | 96.8% | 0 |
| penalty 0.005 | 4,096 | 51.9 | 11.4% | 1.785 | 98.0% | 0 |

**Readable.** The same test for the autoencoder in bold above and for four sets of plain directions in the same
model. A direction is single-minded when at least 90% of its 200 strongest firings sit on one token or come just
before one token.

| Directions | Scored | Single-minded | Different tokens they are about | About the commonest of those |
|---|---|---|---|---|
| Autoencoder features | 4,095 | 1,548 (37.8%) | 460 | 5.2% |
| Feed-forward neurons, both signs | 1,376 | 174 (12.6%) | 90 | 14.9% |
| The stream's own coordinates, both signs | 512 | 116 (22.7%) | 18 | 59.5% |
| Principal components, both signs | 512 | 36 (7.0%) | 16 | 16.7% |
| Random directions, both signs | 512 | 112 (21.9%) | 17 | 59.8% |

**Sparser features are purer and do more.** TopK autoencoders with 4,096 features. *One token* is the stricter
test: 90% of all a feature's firings are on one token. The last three columns say how far the model's prediction
moves towards the one it makes for the most similar token when that token's feature is swapped in.

| Active per token | Single-minded | One token, every firing | Own feature swapped | Random directions | Every feature |
|---|---|---|---|---|---|
| 8 | 39.4% | 6.8% (280 features, 71 tokens) | 34.6% of the way | 5.2% | 97.6% |
| 16 | 37.9% | 3.3% (134, 20 tokens) | 26.0% | 3.6% | 98.2% |
| 32 | 37.8% | 1.0% (43, 8 tokens) | 19.3% | 3.2% | 98.5% |
| 64 | 38.2% | 0.5% (21, 7 tokens) | 8.6% | 1.5% | 98.7% |

A few features of the autoencoder in bold, with the tokens that account for most of their firings and one of their
strongest places (the token in brackets):

| Feature | Its firings are on | One of its strongest places |
|---|---|---|
| 2474 | `.` 91%, `!` 2% | `The brown dog played with the file[.] He would` |
| 2558 | ` named` 93%, ` called` 1% | `Bob met his friend, a little bird[ named] Sue.` |
| 2157 | ` Tim` 9%, ` Lily` 8%, ` Tom` 6%, ` Ben` 3%, `Mom` 3%, ` Max` 2% | `mom said, "[Anna], you` |
| 1075 | `One` 33%, ` One` 19%, ` laughed` 9%, ` one` 8%, ` next` 3% | `The[ next] day,` |
| 2026 | ` dog` 5%, ` bird` 4%, ` tree` 4%, ` cat` 3%, ` box` 3%, ` ball` 3% | `The big[ fish] went away` |
| 546 | ` rock` 4%, ` bug` 3%, ` frog` 3%, ` stick` 2%, ` hole` 2%, ` lion` 1% | `Lucy asked Tim for her[ pin]. Tim` |

- **TopK is the more faithful at every sparsity.** With about 8 features active it adds 0.097 to the model's loss
  where ReLU with 10 adds 0.347; with 16 against 21 it adds 0.062 against 0.216; with 64 against 52, 0.036 against
  0.135. The L1 penalty also shrinks every feature it leaves on, which TopK does not.
- **Nothing is wasted.** No feature of the autoencoder in bold is dead, and of 16,384 only 0.1% are. Four times the
  features lower the added loss from 0.049 to 0.034; a quarter of them raise it to 0.085.
- **The features are more readable than anything the model has on its own axes.** 1,548 single-minded features about
  460 different tokens, against 174 neuron directions about 90.
- **A test that random directions pass must be read with care.** A fifth of random directions, and of the stream's
  own coordinates, are single-minded by this test. They are about 17 or 18 tokens in all, and 60% of them are about
  one and the same token, the marker that ends a story. Counting the different tokens is what separates them from
  the autoencoder's features, of which the commonest token accounts for 5%.
- **Single-minded at its strongest is not single-minded everywhere.** Over every firing and not only the strongest
  200, the median feature of the autoencoder in bold has 24% of its firings on its commonest token, and 1.0% of the
  features have 90% or more. TopK turns on exactly as many features at every token as it is told to, and the fewer
  that is, the purer they are: 6.8% with 8 active.
- **Some features are about a kind of word, not a word.** Feature 2157 fires on names, most strongly at the start
  of speech before a comma (`"[Anna], you`); 2026 on animals and things; 1075 on the word before `day`.
- **A feature does what it seems to, in part.** A token's own feature fires on every place the token appears (the
  median over tokens is 100%), and swapping it for the feature of the most similar token, such as ` He` for ` She`
  or ` big` for ` small`, moves the model's prediction 19% of the way to the one it makes for the other token. Two
  random directions of the same lengths move it 3%. With 8 features active one feature carries more of the token,
  35%, and with 64 less, 9%. Swapping all the features at once goes 98% of the way, so the autoencoder's account of
  the difference between two tokens is nearly complete; it is spread over many features, not held by one.
- **Taking a feature out matters more than taking out a random direction of its size.** Removing the strongest active
  feature, 38% of the stream's length on average, changes the next-token prediction by 0.134 (KL divergence), a
  random direction of the same length by 0.048.
- **Dictionaries of different sizes do not simply share features.** A feature of the 1,024 dictionary has a nearest
  neighbour in the 4,096 one at cosine 0.47 (median), and one of the 4,096 in the 16,384 one at 0.45. Two random
  sets of directions give 0.22.

Training the language model took 25 minutes on the laptop's GPU and each autoencoder 3 to 14 minutes. The evaluation
took 10 minutes on the CPU.

## How it works

1. **The language model** ([`train_lm.py`](train_lm.py)) is a GPT of 5.8 million parameters with six blocks, trained
   here on TinyStories. Every block reads from and adds to one running vector per token, the *residual stream*, 256
   numbers wide. The autoencoders read the stream after block 3.
2. **The autoencoder** ([`sae/autoencoder.py`](sae/autoencoder.py)) has one layer in and one layer out. It turns a
   stream vector into 4,096 feature values, almost all zero, and rebuilds the vector as a sum of the active
   features' directions. Two ways of forcing most features to zero:
   - *TopK* (Gao et al., 2024) keeps the k largest and zeroes the rest. Features that have not fired for a long time
     are given the leftover error to explain, which brings most of them back.
   - *ReLU with an L1 penalty* (Bricken et al., 2023) charges for the total size of the features.

   The directions are kept at length 1, and the stream vectors are computed as training goes, about 20 million of
   them, so nothing is stored.
3. **Is it faithful?** ([`sae/features.py`](sae/features.py)) Rebuilding the vector well is not enough: the rebuilt
   vector is put back into the model in place of the real one, and the model's loss on held-out text is measured.
   *Loss recovered* is 100% when the swap costs nothing and 0% when it is as bad as deleting the stream.
4. **Is it readable?** For every feature the 200 places where it fires most strongly are collected from a million
   held-out tokens. A feature counts as single-minded when at least 90% of them sit on one and the same token, or
   come just before one and the same token. That is a narrow test, since a feature can mean something without being
   tied to a token, but it needs no judge and it is the same test for everything it is applied to: the
   autoencoder's features, the stream's own 256 coordinates, its principal components, random directions, and the
   688 neurons of the feed-forward layer that writes into the stream. Passing the test is not enough on its own, so
   the number of different tokens the passing features are about is counted too. For the autoencoder's features,
   which are zero most of the time, there is also a stricter test: every firing is counted by the token it is on,
   and a feature belongs to a token when 90% of all its firings are on it.
5. **Does a feature do what it seems to?** A token's own feature is the single-minded feature that best tells the
   token from all others over every firing. Where it is active, it is taken out of the stream and the feature of
   another token is put in at its usual strength. If the feature is how the model knows which token it read, the
   next-token prediction should move towards the one the model makes when the token itself is replaced. The same
   edit is made with two random directions of the same lengths, and with every feature at once.

## Limits

- **A small model with a small vocabulary of ideas.** TinyStories is simple text, and features here are mostly about
  words. Large models have features for far more abstract things, which this cannot show.
- **The readability test only sees features tied to a single token.** Everything else is counted as not
  single-minded, whether it is meaningful or not, and no feature here was labelled by a person or a model.
- **One layer of one model,** each autoencoder trained once.
- **Loss recovered depends on its zero point.** Deleting the stream is a harsh baseline, so high percentages are
  easier to reach than they sound; the raw losses are given too.
- **The evaluation runs on the CPU on purpose.** On Apple's GPU backend with PyTorch 2.8, a sum over a tensor of
  16.8 million numbers occasionally came back wrong on this machine. It first showed as 32.1 features active per
  token where 32 is the most there can be. Everything that is counted is now counted on the CPU, in whole numbers.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from
[TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories) (about 2.2 GB) into
`../datasets/tinystories/download`.

```bash
python3 train_lm.py                        # the language model
python3 train_sae.py --run topk-4096-k32   # or any other run listed at the top of train_sae.py
python3 evaluate.py                        # every trained autoencoder, and the comparisons; on the CPU
python3 scripts/plot.py
```

## Tests

23 tests. The autoencoder: TopK keeping k and ReLU keeping the positive; directions staying at length 1; scale and
bias taken from the data; the loss and its parts; unused features being counted and given work; saving; and finding
again 40 or more of 48 directions planted in made-up vectors. The model: the future is hidden; reading the stream,
putting it back unchanged and replacing it; the tokenizer. Measuring: stream batches keeping each vector with its
token; loss recovered being 1 for a perfect copy and 0 for nothing; keeping the strongest firings and where they
were; single-mindedness on hand-made rows, and which tokens the single-minded features are about; the plain
directions; the effect of removing a direction; swapping a token by adding the true difference; nearest
directions. Training: the schedule; every run being buildable; a larger penalty making ReLU features sparser;
windows of held-out text.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). TinyStories is by Eldan and Li (2023) and is not included. The methods are from Bricken
et al., "Towards Monosemanticity" (2023) and Gao et al., "Scaling and evaluating sparse autoencoders" (2024).
