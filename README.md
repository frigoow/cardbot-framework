# cardbot-framework

A game-independent C++17 and PyTorch framework for building strong trick-taking card-game bots, plus an optional Kotlin Multiplatform UI layer for Android and desktop apps.

No game rules live here. Each game keeps its engine, features, trained weights, and optional app in its own repository and pulls `cardbot-framework` in as a git submodule.

## Games Built on cardbot-framework

The framework grew out of 32-card, 8-trick games (Manille, Belgian Belote, and Bulgarian Belot) with trump selection, auctions, declarations, match scoring, and shipped Android/desktop apps, and also scales to 52-card, 13-trick Contract Bridge:

| Game | Repository | Scope | Framework Usage & Headline Result |
|---|---|---|---|
| **Manille** | [manil-bot](https://github.com/frigoow/manil-bot) | 32 cards, 8 tricks, trump/mull + knocking, 101-pt match, Android/desktop app | Shares `:platform` + `build-logic` (bot predates C++/Python extraction). **+2.29 pts/deal** vs ISMCTS-5000 (4,000 deals); **+0.81** trump / **+1.07** mull pts/deal vs GPU SPARTA (500 deals each); 32 ms/move (16.6 ms undoubled) at 1,000 worlds |
| **Bulgarian Belot & Belgian Belote** | [belote-bot](https://github.com/frigoow/belote-bot) | 32 cards, 8 tricks, full auction + declarations + play, 151-pt / 101-pt match, Android/desktop app | Full C++, Python, and KMP stack (~39.5 MB pure C++ weights, zero ONNX). Bulgarian Belot: **58.75% ± 1.74 pp** (**+12.6 ± 1.9 pts/game**, **+61 Elo**) over 2,000 full 151-pt games vs Kostov's unlimited-time Master at 50 ms/call. Belgian Belote: **+0.88 ± 0.22** units/deal vs ISMCTS-1000 |
| **Contract Bridge** | `CardBot Bridge` *(Docker + [BEN](https://github.com/lorserker/ben))* | 52 cards, 13 tricks, full bidding + Suit/NT card play | Powers [BEN](https://github.com/lorserker/ben) `v2.0` ONNX card play (also used by `BENCB`, `BrilliaNN`, and `Rusty` on [Brill Bridge Challenge](https://brillchallenge.snippen.dk/): **+0.88 ± 0.50 IMPs/bd**, **54.3% MP**, **2.32× faster** on 292 unseen BBO Daylongs; sampler **+4.95 pp** honor accuracy at **4.6×** speed, **138×** for `BeliefNet` alone). Full standalone bots on GHCR: **`CardBot-RL`** (Teams/Pairs: **+0.43 ± 0.28 IMP/bd**, **51.2% MP** over 600 disclosed deals vs ONNX `BENCB`; **+1.51 IMP/bd** undisclosed / **+0.66** disclosed vs stock `BEN` over 200 deals) and **`CardBot-Brill`** (1-seat Dailies: **+0.44 ± 0.19 IMP/bd**, **54.0% MP** over 600 deals vs `Brill NN + v3.2`) |

### Try the Contract Bridge Bots (Docker)

Both Contract Bridge bots are published as lightweight, CPU-only Seat Robot API containers (`< 1 GB` RAM, `~350–520 MB` peak measured, 2–4 CPU cores):

```bash
# 1-Seat Brill Daily specialist (partners Brill)
docker run -d -p 8085:8085 -e THREADS=4 ghcr.io/frigoow/cardbot-brill:latest

# Full Pair / Robot Teams bot (self-play bidding + cardbot-framework play & search)
docker run -d -p 8086:8085 -e THREADS=4 ghcr.io/frigoow/cardbot-rl:latest
```

---

## How the Pipeline Works

You implement your game's rules and feature encoders once in C++. The framework gives you the path from a random baseline to a belief-guided neural search bot (and optionally a KMP desktop/Android app):

| Step | What your game provides | What the framework provides | Output |
|---|---|---|---|
| **1. Rules** | `Game` struct (`toMove`, `legalActions`, `apply`, `payoff`, `determinize`) | Header-only C++ interface (`cardbot/game.h`) | Playable game |
| **2. Baselines** | Optional heuristic bidder | `randomAgent`, `ismctsAgent` (bundled `ismcsolver`), mirrored duplicate `duel` / `duelPaired` | Reproducible benchmarks |
| **3. Search** | Hidden-card domains from voids, pinned cards, and declarations | Exact counting & belief-weighted DP sampler (`HiddenDeal` with `Placement` mixtures and `marginals`), `drawWorlds` / `dedupWorlds`, multi-threaded `raceMoves`, alpha-beta `endgame.h` | Search engine |
| **4. Self-Play RL** | `Encoder` (`state`, `history`, `action`, `reward`) | Multi-threaded C++ `BatchEnv` + pybind11 binding, PyTorch `QGRU` + `BeliefNet`, BF16 DMC trainer with replay (`train/dmc.py`) | Value & belief nets |
| **5. Bidding** | `BidEncoder` (for games with an auction or trump selection) | Counterfactual `BidEnv` (`cardbot/bidding.h`) + streaming EMA `BidNet` trainer (`train/bidding.py`) | Learned bidder |
| **6. Refit** | Swap baseline bidder for trained `BidNet` | Warm-started DMC training on the learned bidder's deal distribution | Refit Q-GRU + BeliefNet |
| **7. Distillation / ExIt** | Optional suit-permutation augmentation or search relabeling | `FastPolicy` distillation (`train/distill.py`) and Expert Iteration (`train/exit.py`) with compact binary export | Tiny 0.5 to 2 MB fast policy |
| **8. Strong Search & App** | Wire `FastPolicy` + `BeliefNet` + `QGRU` + exact endgame leaf | `fastPolicyAgent`, CRN `sampleLogits`, AVX2/FMA C++ forward passes (`cardbot/nn.h`, `models.h`), optional `:platform` KMP UI & `build-logic` JNI helper | Tournament-strength bot / app |

Everything is template-based in C++ (zero virtual dispatch in inner search loops) and plain composable functions/classes in Python. You can adopt only the pieces you need or replace any stage with game-specific code without fighting the framework.

For full architectural notes, see [docs/DESIGN.md](docs/DESIGN.md).

---

## Quickstart: Adding a New Game

See `cpp/tests/mini_tricks.h`, `cpp/tests/mini_trump.h`, and `cpp/tests/python/mini_tricks_module.cpp` for a complete, tested toy game (with a trump auction) that you can copy as a starting template.

### 1. Add the submodule and link `cardbot`

```bash
git submodule add https://github.com/frigoow/cardbot-framework.git cardbot-framework
```

In your game's `CMakeLists.txt`:

```cmake
add_subdirectory(cardbot-framework/cpp cardbot)

add_library(mygame_engine ...)
target_link_libraries(mygame_engine PUBLIC cardbot)
```

For fast CPU inference on x86-64, compile release builds with `-O3 -mavx2 -mfma` (portable scalar C++ is used automatically everywhere else, including ARM/Android).

### 2. Implement `Game` and benchmark baselines

A `Game` is a plain copyable C++ struct (no inheritance):

```cpp
#include "cardbot/agents.h"
#include "cardbot/eval.h"
#include "cardbot/game.h"

struct MyGame {
    using Action = int;
    static constexpr int kPlayers = 4;

    int toMove() const;
    bool finished() const;
    std::vector<Action> legalActions() const;
    void apply(Action a);
    double payoff(int seat) const;   // finished game score from seat's perspective
    int team(int seat) const;        // partnership id (e.g. seat % 2)
    MyGame determinize(int observer, std::mt19937_64& rng) const;
};
```

With just that struct you immediately get random, ISMCTS, flat determinized rollout search, and mirrored duplicate-deal evaluation:

```cpp
auto deal = [](std::uint64_t seed) { return MyGame::deal(seed); };
auto r = cardbot::duel<MyGame>(
    deal,
    cardbot::rolloutAgent<MyGame>(cardbot::randomAgent<MyGame>(), {.worlds = 32, .threads = 4}),
    cardbot::ismctsAgent<MyGame>({.iterations = 500, .scale = 0.25}),
    /*pairs=*/500, /*seed=*/1, /*threads=*/4
);
```

### 3. Add an `Encoder` and expose a Python module

Implement an `Encoder` (see `cardbot/env.h`) that writes the observer's public and private state, trick-by-trick play history, and legal action features:

```cpp
struct MyEncoder {
    static constexpr int kStateDim = ...;
    static constexpr int kPlyDim = ...;
    static constexpr int kMaxPlies = ...;
    static constexpr int kActionDim = ...;
    static constexpr int kMaxLegal = ...;
    static constexpr int kPolicyDim = ...;  // e.g. deck size (32 or 52)

    MyGame newGame(std::mt19937_64& rng) const;
    bool learns(const MyGame& g) const;
    MyGame::Action autoAction(const MyGame& g, std::mt19937_64& rng) const;
    int encode(const MyGame& g, int seat, float* state, float* history) const;
    void encodeAction(const MyGame& g, int seat, MyGame::Action a, float* out) const;
    int actionSlot(const MyGame& g, int seat, MyGame::Action a) const;
    float reward(const MyGame& g, int team) const;
};
```

Bind it to Python in a few lines using `cardbot/python.h`:

```cpp
#include "cardbot/python.h"

PYBIND11_MODULE(mygame_cpp, m) {
    cardbot::bindBatchEnv<MyGame, MyEncoder>(m, "BatchEnv");
    cardbot::bindQGru(m);
    cardbot::bindFastPolicy(m);
    cardbot::bindBeliefModel(m);
    // Optional, if your game has an auction:
    // cardbot::bindBidEnv<MyGame, MyBidEncoder, MyEncoder>(m, "BidEnv");
    // cardbot::bindBidModel(m);
}
```

### 4. Train in Python and export binary weights

Install the Python package:

```bash
pip install -e cardbot-framework/python
```

Run DMC self-play, distill into a compact `FastPolicy`, optionally train a counterfactual `BidNet` and refit card play, and export raw binary weights that C++ loads directly (zero Python or ONNX dependency at runtime):

```python
import mygame_cpp
from cardbot.models import QGRU, FastPolicy, BidNet
from cardbot.train import dmc, distill, bidding

env = mygame_cpp.BatchEnv(2048, seed=1, threads=4)

# 1. Self-play value network (DMC)
q = QGRU(env.STATE_DIM, env.PLY_DIM, env.ACTION_DIM)
dmc.train(env, q, dmc.DMCConfig(episodes=5_000_000))
q.export_bin("qgru.bin", tag=b"MYQ1")

# 2. Distill into a tiny stateless FastPolicy for microsecond rollouts
fast = FastPolicy(env.STATE_DIM, env.POLICY_DIM)
distill.train(env, q, fast, distill.DistillConfig(rounds=50))
fast.export_bin("fast.bin", tag=b"MYP1")

# 3. Optional: train a counterfactual BidNet and refit card play on its auctions
# benv = mygame_cpp.BidEnv(threads=4)
# benv.use_play_policy("fast.bin", "MYP1")
# bid = BidNet(benv.FEAT_DIM, benv.HIST_DIM, benv.NUM_BIDS)
# bid = bidding.train(benv, bid, bidding.BidConfig(iters=200, out="bid.bin", tag=b"MYB1"))
# env.use_bid_model("bid.bin", "MYB1")
# dmc.train(env, q, dmc.DMCConfig(episodes=1_000_000, lr=1e-4))
```

### 5. Build the strong C++ search agent

For a quick first strong bot, plug `fastPolicyAgent` and an exact endgame leaf directly into `rolloutAgent`:

```cpp
auto fast = std::make_shared<cardbot::FastPolicyModel>();
fast->load("fast.bin", "MYP1", -1, MyEncoder::kStateDim, cardbot::policyDim<MyEncoder>());
auto playout = cardbot::fastPolicyAgent<MyGame, MyEncoder>(fast);
auto bot = cardbot::rolloutAgent<MyGame>(playout, {.worlds = 64, .threads = 4}, exactEndgameLeaf);
```

When you are ready to push strength further, build your game's dedicated search from three framework primitives:
1. **`cardbot::HiddenDeal<MaxHand>`** (`cardbot/sampler.h`) to count, enumerate, compute exact `marginals()`, handle combination `Placement` mixtures (`addPlacement`), and draw hidden hands respecting voids, pinned cards, and `BeliefNet` per-card seat weights (`sampleWeighted`).
2. **`cardbot::drawWorlds` / `cardbot::dedupWorlds`** (`cardbot/search.h`) to enumerate small endgames exactly, or draw a weighted pool (play/auction/knock likelihoods), resample systematically, and collapse identical worlds into multiplicity weights so each unique deal is searched once.
3. **`cardbot::raceMoves`** (`cardbot/search.h`) to evaluate candidate moves in parallel across the persistent work-stealing thread pool, prune clearly losing moves early, blend optional `QGRU` priors (`QBlend` with late-trick taper), and apply an optional overrule guard.

---

## General Strategy: What Actually Works

Lessons proven across four trick-taking engines: Manille (32 cards, trump/mull + knocking), Belgian Belote (32 cards, upcard auction), Bulgarian Belot (32 cards, ordered auction + type-only declarations + multipliers), and Contract Bridge (52 cards, 13 tricks). Most classic trick-taking games (Skat, Pinochle, Tarot, Coinche, Euchre, Spades, Whist) share far more structure with Manille and Belot than with Bridge, so the patterns below call out where 32-card and 52-card games agree and where they diverge.

### 1. Exact DP sampling (`HiddenDeal`), declarations, and residual `BeliefNet`

Pure rejection sampling collapses as soon as players show voids, forced overtrumps, or announced combinations. `HiddenDeal<MaxHand>` counts exact valid completions with dynamic programming so every draw satisfies all public card domains on the first try:
- **Exact enumeration in the endgame.** Whenever `count() <= worlds`, `drawWorlds` enumerates every legal world and weights each one by its prior and likelihood instead of sampling.
- **Hidden announcements via `Placement` mixtures.** In games like Bulgarian Belot where players announce a combination type (tierce, quarte, quint, carré) without revealing the exact cards, enumerate the legal placements of that combination, pass each narrowed domain to `addPlacement(dom, countFor(dom))`, and validate multi-declaration hands with `Accept`.
- **Residual `BeliefNet` over exact marginals.** Feed exact combinatorial probabilities from `HiddenDeal::marginals()` into `BeliefNet` (`HistoryEncoder` GRU + state) and initialize the final linear layer to zero so the network learns logit deltas on top of exact card counting. That guarantees monotonic improvement from Trick 1 through the late endgame.
- **Two clean ways to inject beliefs into search:**
  - *Proposal sampling (`sampleWeighted` + `dedupWorlds`):* feed `BeliefNet` probabilities directly into `HiddenDeal::sampleWeighted` and collapse duplicates so multiplicity equals posterior mass. Because `BeliefNet` reads the actual play sequence, it adapts cleanly when human opponents bid or play out of distribution (this two-model stack alone beats full BEN on unseen human Bridge deals).
  - *Likelihood reweighting + SIR (`drawWorlds`):* when you also have explicit neural play-likelihood, auction-likelihood, or knock-likelihood models (as in Manille and Belot), draw an oversampled pool (`pool = 3` to `6`), weight each world by soft log-likelihoods (e.g. `0.45` partner / `0.30` opponent in Manille, or auction + play weights in Belot), systematically resample, and deduplicate. In Manille, deduplicating knock-weighted worlds cut runtime by 43% and reduced decision flips 2x to 6x on early tricks.

### 2. Per-contract specialists, suit symmetry (and when not to permute), and native ranks

- **Split models by contract family.** When trick rules or card rankings change across contract types, separate networks beat a single unified model dramatically. Splitting Bulgarian Belot's unified network into three specialists (Suit, No-Trumps, All-Trumps) jumped standalone `QGRU` win rate from 19.0% to 38.5% and full search from 50.30% to 55.35%. Manille similarly splits Trump and Mull (no-trump), and Bridge splits Suit and NT.
- **Exploit suit permutations, unless the auction orders the suits.** Canonical suit permutations (6x over non-trump suits in trump contracts, 24x in no-trump) multiply effective data and eliminate suit-order artifacts. In Manille, 24x inference-time suit symmetrization on the Margin Net eliminated an 18.6% decision-flip rate across isomorphic hands, and $S_3$ plain-suit symmetry lifted Belot E2E from 58.25% to 58.75%. **Exception:** when the auction has an ordered suit ladder (like Bulgarian Belot's `♣ < ♦ < ♥ < ♠`), permuting all 4 suits ($S_4$) in NT or AT breaks auction semantics and hurts belief accuracy. Keep $S_3$ for trump contracts and skip $S_4$ if suit order carries bidding meaning.
- **Keep native card identities.** Do not collapse low spot cards into buckets. Native per-card features (32 or 52 distinct cards) preserve signaling, discards, transportation, and spot promotion while still fitting in a 0.5 to 2 MB `FastPolicy`.

### 3. Self-play DMC, auxiliary ownership heads, and distillation vs ExIt

- **Train `QGRU` with DMC plus two game-tested stabilizers:**
  - *Training-only auxiliary card-ownership head:* in Bulgarian Belot, adding a `32x3` hidden-card prediction head during DMC training (discarded before C++ export) sharpens the GRU trunk's inference representations at zero runtime cost.
  - *Multiplier-normalized rewards:* in games with doubles and redoubles (Belot `2x`/`4x`, Manille knocks up to `8x`), divide the training target by the contract multiplier during DMC card-play training. Raw multiplied returns create `4x` to `16x` MSE gradient spikes on doubled deals that destabilize Q-learning.
- **Right-size `FastPolicy` for your deck.** Bigger is not automatically better: in 32-card Manille, a `256x128` MLP (534 KB) gained `+0.30` pts/deal, whereas widening to `384x192` or `512x256` saturated on Trump and regressed Mull by `-0.50` pts/deal. In 52-card Bridge, `512x256` (~1.8 MB) is the sweet spot.
- **Know when Expert Iteration (`ExIt`) pays off.** On 32-card games (Manille, Belot), DMC self-play plus search already gets close to tactical saturation (self-play policy iteration in Manille plateaued at `+0.06 ± 0.45` / `+0.14 ± 0.50`). On deeper 52-card Bridge trump contracts (ruffs, trump control, endplays), `QGRU` alone misses multi-trick tactics, so relabeling self-play positions with C++ search (`train/exit.py`) and distilling `FastPolicy` yields a clear jump in both standalone policy and rollout strength.

### 4. Counterfactual bidding, match equity, and conditional refit

Most classic trick-taking games live or die on bidding, trump selection, doubling, and match-score awareness:
- **Counterfactual bidding (`cardbot/bidding.h`, `train/bidding.py`).** Evaluate every legal bid on the same deal by finishing the auction and playing out the cards with `FastPolicy`. In Bulgarian Belot (4.5M deals, 102.5M rollouts), three ingredients turned a noisy bidder into one that beats Master:
  1. *1-pass streaming + Polyak EMA (`0.992`) + paired-advantage loss (`Q(s,a) - Q(s,Pass)`, `adv_w = 0.5`):* multi-epoch training over fixed counterfactual rollouts caused severe winner's-curse overbidding (`+9.6 pt` bias in v1); streaming EMA with paired advantages eliminated it.
  2. *Unmasked mixed-table training:* training on `50%` self-play / `25%` natural partner / `25%` aggressive-AT opponents produced natural, human-compatible bids that beat Master in both isolated (51.15%) and mixed-partner (51.20%) gates without hard-coding conventions.
  3. *Explicit suit-rank features (`s / 3`):* when suits are ordered in the auction, feed the suit's ladder position explicitly so the bidder understands outbidding dynamics.
- **Match-equity scoring for games to a target.** In games played to 101 or 151 points (Manille, Belote, Belot), raw deal margin is not optimal near the finish line. Manille pairs a 61-bin Margin Net with exact match-equity dynamic programming tables `V(us, them, we_deal)` to convert deal distributions into match-win probabilities for trump, mull, and knocking decisions.
- **Refit card play after training the bidder, but verify every decision head separately.** Card-play models trained under a heuristic or random bidder see distorted hand distributions. Refitting DMC on the learned bidder's deals gave Bulgarian Belot **+3.9 pp** end-to-end (54.35% -> 58.25%) and gave Manille **+0.73 pts/deal** when refitting Mull on actually-mulled deals. However, refitting Manille's decision layer to the deployed search bot improved Trump/Mull (`+1.4 pts/deal`) while **regressing knocking by `-2.2 pp`**, so the shipped app keeps the refit net for Trump/Mull and the original net for knocks. Always test each head on its own gate.

### 5. Search: neural rollouts, root `QBlend`, overrule guards, and exact endgame handoff

- **Blend root `QGRU` values with a late-trick taper (`QBlend`).** On early tricks, determinized rollouts have high imperfect-information variance, while `QGRU` encodes whole-deal value and signaling context. Blending `QGRU` at the root (`q_blend = 0.25` in Belot, `0.40` in Manille Trump) and tapering linearly down toward 0 on the final tricks consistently adds strength, though note that in Manille Mull, tapering on non-endgame tricks hurt (`-0.43` pts/deal), so verify taper per contract.
- **Use overrule guards (`z` / `margin`) only when your prior is stronger than noisy rollouts.** When searching on top of a good rule prior with noisy rollouts (Belgian Belote), requiring statistical confidence before overruling the prior gained `+0.32` units/deal (while `z = 2` was too conservative at `-0.45`). Once your neural stack (`FastPolicy` + `BeliefNet` + `QGRU`) is strong (Bulgarian Belot, Bridge), disable the overrule guard (`z = -1.0`) so search can freely pick its best move.
- **Watch out for double-dummy X-ray optimism bias in exact endgames.** Exact alpha-beta (`cardbot/endgame.h`) solves each sampled world under perfect information. Handing off too early makes the bot assume everyone sees through the backs of cards, which hurts real imperfect-information play *and* blows up latency:
  - *Bulgarian Belot:* exact handoff at trick 4 (`endgame_tricks = 3`, `root_exact_trick = 4`, 0.014 ms at 4 tricks) beat handing off one trick earlier at trick 5 (57.85% at 96.6 ms, both weaker and 2x slower).
  - *Manille:* 4-card alpha-beta on Mull helped, while 5-card Mull alpha-beta overfit in-sample and regressed out of sample.
  - *Belgian Belote:* exact alpha-beta from trick 3 gained `+0.21 ± 0.16`, while trick 2 added zero strength at 25x the cost.
  - *Contract Bridge:* handing off to DDS at 9 remaining tricks eliminates Trick 1 to 4 tail stalls (25x lower worst-case latency) while staying within ~0.2 IMPs of full-deal DDS at 1.8x higher average speed.
  - In `cardbot/endgame.h`, always implement the move-ordering and equivalent-card (touching ranks) hooks to shrink the alpha-beta tree.
- **Stochastic CRN rollouts beat single-world tree branching.** At equal time, more worlds beat branching inside each world (`rbranch`). Adding mild softmax temperature (`temperature ≈ 0.5`) via `cardbot::sampleLogits(logits, temp, world_seed, step)` costs ~1% runtime, preserves Common Random Numbers across candidate moves, stays bit-identical across thread counts, and reduces greedy rollout myopia (+0.60 IMPs/bd on Bridge BBO Daylongs at equal time).

### 6. Honest evaluation and lean native app deployment

- **Evaluate on mirrored duplicate deals and full matches.** Use `cardbot::duel` (or `duelPaired` for nonlinear scoring like IMPs) so deal luck cancels out, report mean ± 95% CI on strictly unseen test deals, and for match games (101 / 151) also run full match-to-target evaluations against independent opponents (not just self-play).
- **Ship pure C++ weights when packaging mobile/desktop apps.** Exporting directly to `cardbot/models.h` binary weights and running `cardbot/nn.h` (AVX2/FMA on x86-64, portable scalar on ARM/Android) keeps the entire Bulgarian Belot stack (3 contract `QGRU`s + `FastPolicy` + `BeliefNet` + `BidNet`) at **~39.5 MB** with zero ONNX or PyTorch runtime, compared to **~330 MB** in Manille's earlier ONNX-based APK. Wrap the engine in a thin C API + JNI bridge and plug into the shared `:platform` Kotlin Multiplatform Compose UI for Android, Windows, macOS, and Linux builds.

---

## Common Pitfalls

1. **Permuting suits across an ordered auction.** $S_4$ suit symmetry breaks games whose auction ranks the suits (such as Belot's `♣ < ♦ < ♥ < ♠`). Only permute truly interchangeable suits (e.g. $S_3$ plain suits in a trump contract).
2. **Multi-epoch training on counterfactual bid targets.** Fitting multiple epochs to a static batch of counterfactual rollouts amplifies estimation noise into winner's-curse overbidding. Use 1-pass streaming with Polyak EMA and paired-advantage loss (`train/bidding.py`).
3. **Unnormalized rewards on doubled/redoubled deals.** Leaving `2x`/`4x`/`8x` deal multipliers inside DMC MSE targets creates `4x` to `64x` gradient spikes. Normalize card-play training rewards by the contract multiplier.
4. **Handing off to exact alpha-beta too early.** Solving too many tricks double-dummy introduces X-ray optimism bias and stalls search. Benchmark the handoff trick out of sample (typically 3 to 4 remaining tricks in 32-card games, ~9 tricks in Bridge).
5. **Blindly refitting every decision head.** Refitting card play after changing the bidder is a large win, but separate heads like knocking/doubling can regress under a search-refit distribution (as in Manille's `-2.2 pp` knock regression). Gate every head independently.
6. **Double-counting `BeliefNet` weights.** Worlds drawn with `HiddenDeal::sampleWeighted` are already distributed according to the belief posterior. Count their multiplicity (`dedupWorlds`), and do not multiply again by `BeliefNet` likelihoods unless you drew from a uniform proposal.
7. **Using `pool = 1` with likelihood weighting or aggressive `raceMoves` pruning.** When reweighting worlds (`weighted() == true`), use `pool = 3` to `6` so systematic resampling has headroom. Start `raceMoves` with `race_min = 32` to `64` and `race_z = 2.0` to `2.4` (racing is disabled automatically when `exact = true`).
8. **Breaking Common Random Numbers or thread determinism.** Never draw rollout noise from a shared or thread-local RNG. Seed per `(world_seed, step)` (`sampleLogits`) or reset a per-world RNG for each candidate move (`rolloutAgent`).

---

## Repository Layout

| Path | Contents |
|---|---|
| `cpp/include/cardbot/` | Header-only C++17 library: `game.h`, `agents.h`, `eval.h`, `sampler.h`, `search.h`, `endgame.h`, `nn.h`, `models.h`, `policy.h`, `env.h`, `bidding.h`, `python.h` |
| `cpp/third_party/ismcsolver/` | Bundled single-observer ISMCTS baseline (MIT, Steven Franzen) |
| `cpp/tests/` | C++ unit tests plus the `MiniTricks` and `MiniTrump` reference games |
| `python/cardbot/` | PyTorch `models.py` (`QGRU`, `BeliefNet`, `FastPolicy`, `BidNet`) and trainers (`dmc.py`, `distill.py`, `exit.py`, `bidding.py`) |
| `platform/` | Optional Kotlin Multiplatform + Compose UI module (felt table, cards via game `Deck`, themes, profiles, localization, worker thread) |
| `build-logic/` | Optional Gradle `CMakeJniLibrary` helper for desktop/Android JNI builds |
| `docs/DESIGN.md` | Detailed architecture and module contracts |

---

## Build and Test

### C++ tests (portable and AVX2/FMA)

```bash
cmake -B build -S cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

cmake -B build-avx -S cpp -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-mavx2 -mfma"
cmake --build build-avx -j
ctest --test-dir build-avx --output-on-failure
```

### Python tests (builds the `mini_tricks_cpp` test module and runs all trainers end to end)

```bash
cmake -B build-py -S cpp -DCMAKE_BUILD_TYPE=Release -DCARDBOT_PYTHON=ON \
  -Dpybind11_DIR=$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')
cmake --build build-py -j --target mini_tricks_cpp

cd python && PYTHONPATH=../build-py:. python -m pytest -q -s tests
```

### Kotlin Multiplatform UI module (optional, for Android / desktop apps)

```bash
./build.sh :platform:compileKotlinDesktop
```

In a game app's Gradle setup (see [belote-bot](https://github.com/frigoow/belote-bot) `app/` and [manil-bot](https://github.com/frigoow/manil-bot) for full examples):

```kotlin
// settings.gradle.kts
include(":platform")
project(":platform").projectDir = file("../cardbot-framework/platform")

// buildSrc/build.gradle.kts
plugins { `kotlin-dsl` }
repositories { mavenCentral() }
sourceSets { main { kotlin.srcDir("../../cardbot-framework/build-logic") } }
```

## License

Apache-2.0. Bundled `ismcsolver` is MIT.
