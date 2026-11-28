# cardbot-framework

A game-independent C++17 and PyTorch framework for building strong trick-taking card-game bots (plus an optional Kotlin Multiplatform UI layer for Android and desktop apps).

No game rules live here. Each game keeps its engine, features, trained weights, and optional app in its own repository and pulls `cardbot-framework` in as a git submodule.

## Games Built on cardbot-framework

| Game | Repository | Scope | Headline Result |
|---|---|---|---|
| **Manille** | [manil-bot](https://github.com/frigoow/manil-bot) | 32-card, 8 tricks, bidding + play, Android/desktop app | DMC Q-GRU + distilled FastPolicy + exact endgame |
| **Bulgarian Belot** | [belote-bot](https://github.com/frigoow/belote-bot) | 32-card, 8 tricks, bidding + declarations + play, Android/desktop app | **54.35% ± 1.74 pp** over 2,000 games vs Kostov's Master bot |
| **Contract Bridge** | [bridge-bot](https://github.com/frigoow/bridge-bot) | 52-card, 13 tricks, card play (trained from scratch on 1× RTX 3060) | **+0.314 ± 0.123 IMPs/bd** vs `ben_dds_auc` (4,292 unseen deals); **+0.303 ± 0.224 IMPs/bd** (p = 0.008, 20.5% faster) vs full BEN on 1,292 unseen human deals |

---

## How the Pipeline Works

You implement your game's rules and feature encoders once in C++. The framework gives you the entire path from a random baseline to a belief-guided neural search bot:

| Step | What your game provides | What the framework provides | Output |
|---|---|---|---|
| **1. Rules** | `Game` struct (`toMove`, `legalActions`, `apply`, `payoff`, `determinize`) | Header-only C++ interface (`cardbot/game.h`) | Playable game |
| **2. Baselines** | Optional heuristic bidder | `randomAgent`, `ismctsAgent` (via bundled `ismcsolver`), paired duplicate `duel` / `duelPaired` | Reproducible benchmarks |
| **3. Search** | Hidden-card domains from public voids/constraints | Exact counting & belief-weighted DP sampler (`HiddenDeal`), `drawWorlds` / `dedupWorlds`, multi-threaded `raceMoves`, alpha-beta `endgame.h` | Search engine |
| **4. Self-Play RL** | `Encoder` (`state`, `history`, `action`, `reward`) | Multi-threaded C++ `BatchEnv` + pybind11 binding, PyTorch `QGRU` + `BeliefNet`, DMC trainer with BF16 and replay (`train/dmc.py`) | Value & belief nets |
| **5. Bidding** | `BidEncoder` (if the game has an auction) | Counterfactual `BidEnv` (`cardbot/bidding.h`) + streaming EMA `BidNet` trainer (`train/bidding.py`) | Learned bidder |
| **6. Refit** | Swap baseline bidder for trained `BidNet` | Warm-started DMC training on the learned bidder's deal distribution | Refit Q-GRU + BeliefNet |
| **7. Distillation / ExIt** | Optional suit-permutation augmentation or search relabeling | `FastPolicy` distillation (`train/distill.py`) and Expert Iteration (`train/exit.py`) with compact binary export | Tiny 1 to 2 MB fast policy |
| **8. Strong Search** | Wire `FastPolicy` + `BeliefNet` + exact endgame leaf | `fastPolicyAgent`, CRN `sampleLogits`, AVX2/FMA C++ forward passes (`cardbot/nn.h`, `models.h`) | Tournament-strength bot |

Everything is template-based in C++ (zero virtual dispatch in inner search loops) and plain composable functions/classes in Python. You can replace any stage with game-specific code without fighting the framework.

For full architectural notes, see [docs/DESIGN.md](docs/DESIGN.md).

---

## Quickstart: Adding a New Game

See `cpp/tests/mini_tricks.h`, `cpp/tests/mini_trump.h`, and `cpp/tests/python/mini_tricks_module.cpp` for a complete, tested toy game you can copy as a starting template.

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

For fast CPU inference on x86-64, compile your release build with `-O3 -mavx2 -mfma` (portable scalar C++ is used automatically everywhere else, including ARM/Android).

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

With just that struct you immediately get random, ISMCTS, flat determinized rollout search, and duplicate-deal evaluation:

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

Implement an `Encoder` (see `cardbot/env.h`) that writes the observer's public + private state, trick-by-trick play history, legal action features, and optional `BeliefNet` targets:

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

Run DMC self-play, distill into a compact `FastPolicy`, and export raw binary weights that C++ loads directly (zero Python or ONNX dependency at runtime):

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
1. **`cardbot::HiddenDeal<MaxHand>`** (`cardbot/sampler.h`) to count, enumerate, or draw hidden hands respecting voids, pinned cards, and `BeliefNet` per-card seat weights (`sampleWeighted`).
2. **`cardbot::drawWorlds` / `cardbot::dedupWorlds`** (`cardbot/search.h`) to collapse duplicate worlds into multiplicity weights so each unique deal is searched once.
3. **`cardbot::raceMoves`** (`cardbot/search.h`) to evaluate candidate moves in parallel across the persistent work-stealing thread pool, prune clearly losing moves early, blend optional `QGRU` priors (`QBlend`), and apply an overrule guard.

---

## General Strategy: What Actually Works

Lessons proven across Manille (32 cards), Bulgarian Belot (32 cards with declarations and contracts), and Contract Bridge (52 cards, 13 tricks):

### 1. Start minimal: `FastPolicy` + play-history GRU `BeliefNet` does almost all the heavy lifting
You do not need hand-coded signaling rules, carding tables, or suit-combination solvers to beat strong domain-specific engines. On Bridge, a two-component bot (`FastPolicy` + a play-history GRU `BeliefNet` trained purely on self-play, ~14 MB total) beats `ben_dds_auc` across 4,292 unseen deals and beats full `config/onnx.conf` BEN (SuitC + BGADLL + DDS) on 1,292 unseen human deals (+0.30 IMPs/bd, 20.5% faster).

The key is how the two models work together:
- Train `BeliefNet` (`HistoryEncoder` GRU + current state) on 1 to 2M games played by your `FastPolicy` actor to predict per-card hidden-seat probabilities from the public play sequence (plus auction features if any).
- Feed those per-card probabilities straight into `HiddenDeal::sampleWeighted` as proposal weights (`bdraw`), then collapse identical worlds with `dedupWorlds` so multiplicity equals posterior mass. Because `BeliefNet` reads the actual trick history, it automatically recovers hidden-card inference even when human opponents bid or play differently from your self-play bidder.

### 2. Exploit suit symmetry and keep native card identities
- **Canonical suit permutations** (6× in trump games by permuting the 3 non-trump suits, 24× in no-trump games) multiply effective training data and prevent overfitting to arbitrary suit ordering. Pass an `augment` hook to `DMCTrainer` and `distill.train`.
- **Do not collapse spot cards early.** Keeping native card features (every rank distinct) preserves signaling, transportation, and spot-card promotion that aggressive abstractions lose, while still fitting comfortably in a 1 to 2 MB `FastPolicy` MLP.
- **Split models by fundamentally different contract types** when rules change drastically (for example Suit vs No-Trump in Bridge, or Suit / No-Trumps / All-Trumps in Belot).

### 3. Use Expert Iteration (`ExIt`) when tactics outstrip single-step Q-learning
Direct distillation from `QGRU` into `FastPolicy` is fast and already strong on no-trump and simpler trick games. On deep tactical trump contracts (ruffs, trump control, endplays), `QGRU` alone can miss multi-trick tactics. Running `train/exit.py` to label self-play positions with your C++ search engine and distilling `FastPolicy` on those search targets yields a clear jump in both standalone policy strength and rollout quality.

### 4. Combine early neural rollouts with an exact endgame handoff
Exact double-dummy search from Trick 1 has huge variance in runtime (worst-case stalls of several seconds on tricky hands). Running `FastPolicy` rollouts for the opening tricks and handing off to an exact solver (`cardbot/endgame.h` alpha-beta for 32-card games, or an external solver like DDS for 52-card Bridge) at K remaining tricks gets the best of both worlds:
- Exact play in the decisive endgame tricks where tactical precision matters most.
- Fast, predictable latency on early tricks (in Bridge, handing off to DDS at 9 tricks eliminates Trick 1 to 4 tail stalls, cutting worst-case multi-core latency by 25× while staying within ~0.2 IMPs of full-deal DDS at 1.8× higher average speed).
- In `cardbot/endgame.h`, implement the move-ordering and equivalent-card (touching honors/spots) hooks. Deduplicating equivalent cards shrinks the alpha-beta tree dramatically.

### 5. For rollout exploration, stochastic CRN sampling beats tree branching at equal time
In imperfect-information card games, greedy single-path rollouts can miss defensive shifts or subtle counterplay, while branching inside each world (`rbranch`) multiplies compute per world.
- At equal wall-clock budget, **more worlds beat deeper single-world branching**.
- Instead of branching, add mild softmax temperature (`temperature ≈ 0.5`) to `FastPolicy` rollouts using `cardbot::sampleLogits(logits, temp, world_seed, step)`. It costs ~1% runtime, preserves Common Random Numbers across candidate moves, stays bit-identical across thread counts, and meaningfully reduces greedy rollout myopia (+0.60 IMPs/bd on Bridge BBO Daylongs at equal time).

### 6. Measure honestly
- Always evaluate on **mirrored duplicate deals** (`cardbot::duel` or `duelPaired` for nonlinear scoring like IMPs), where each deal is played twice with seats swapped so deal luck cancels out.
- Report **mean ± 95% CI** and win/tie/loss counts on strictly unseen test sets.
- If your game has an auction or human conventions, benchmark on both self-bid deals and real human deals. A bot that looks slightly behind on synthetic self-bid deals can win decisively on human deals if its play-history belief model generalizes better out of distribution.

---

## Common Pitfalls

1. **Double-counting `BeliefNet` weights.** If you draw worlds using `HiddenDeal::sampleWeighted` with `BeliefNet` probabilities, the drawn worlds are *already* distributed according to the belief posterior. Only count their multiplicity (`dedupWorlds`); do not multiply again by `BeliefNet` likelihoods unless you drew from a separate uniform proposal.
2. **Using `pool = 1` with likelihood weighting.** When drawing from a uniform or auction proposal and reweighting by play likelihood (`drawWorlds` with `weighted() == true`), `pool = 1` has no oversampling headroom and leaves `raceMoves` with noisy low-weight worlds. Use `pool = 3` to `6`.
3. **Pruning too aggressively in `raceMoves`.** Small `race_min` (e.g. 8 to 16) or low `race_z` on noisy rollouts will drop the best move before variance settles. Start with `race_min = 32` to `64` and `race_z = 2.0` to `2.4`, and disable racing on exact endgames (`exact = true`, which `raceMoves` enforces automatically).
4. **Breaking Common Random Numbers or thread determinism.** If stochastic rollouts pull from a shared or thread-local RNG, candidate moves see different noise and thread counts change results. Always seed per `(world_seed, step)` (`sampleLogits`) or per-world RNG reset per move (`rolloutAgent`).
5. **Forgetting to refit card play after training the bidder.** Card-play networks trained under a weak or random bidder see distorted hand distributions. Always run a warm-started DMC refit (Step 6) once `BidNet` is trained.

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

In a game app's Gradle setup (see [belote-bot](https://github.com/frigoow/belote-bot) `app/` for a full example):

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
