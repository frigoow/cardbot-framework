# cardbot-framework: design

A header-only C++17 library and a Python package, in the spirit of
[ismcsolver](https://github.com/sfranzen/ismcsolver): a game implements one
plain C++ interface, and gets the pipeline developed across our Manille,
Belgian Belote, Bulgarian Belot, and Contract Bridge bots. A new game is still
real work (its rules, its features), but none of the search, sampling, training
or evaluation has to be written again.

## The pipeline for a new game

| Step | The game writes | The framework provides | Out |
|---|---|---|---|
| 1. Rules, legal moves, states | `Game`: deal, `toMove`, `legalActions`, `apply`, `finished`, `payoff`, `team`, `determinize` | Header-only interface and `playOut` (`cardbot/game.h`), plus `MiniTricks` / `MiniTrump` reference games | Playable game |
| 2. Baselines | Optional heuristic bidder (otherwise random) | `randomAgent`, `ismctsAgent` (bundled `ismcsolver` over `Game`), `phaseAgent` | Baseline players |
| 3. Search bot | Hidden-card domains from voids, pinned cards, and declarations (plus optional `Accept` / log-weights) | DP world sampler (`HiddenDeal` with `Placement` mixtures and `marginals` in `cardbot/sampler.h`), `rolloutAgent`, `drawWorlds` / `dedupWorlds`, multi-threaded `raceMoves` (`cardbot/search.h`), alpha-beta `endgame.h` | Search engine |
| 4. DMC networks | `Encoder`: `encode` (state + history), `encodeAction`, `actionSlot`, `reward`, and dimensions | Multi-threaded C++ `BatchEnv` + pybind11 bindings (`cardbot/env.h`, `python.h`), PyTorch `QGRU` and `BeliefNet`, BF16 DMC trainer with replay (`train/dmc.py`), binary export, C++ forward passes (`cardbot/nn.h`, `models.h`) | `QGRU` & `BeliefNet` |
| 5. Bidding model | `BidEncoder`: `encode`, `isBid`, `bidSlot`, `reward`, `baselineBid` | Counterfactual `BidEnv` (`cardbot/bidding.h`): every legal bid rolled out on the same deal; streaming EMA `BidNet` trainer (`train/bidding.py`) | `BidNet` |
| 6. Refit DMC networks | Swap baseline bidder for trained `BidNet` (`use_bid_model`) | Warm-started DMC training on the deals `BidNet` produces | Refit `QGRU` & `BeliefNet` |
| 7. Fast policy / ExIt | Optional suit-permutation augmentation or search relabeling | `FastPolicy` distillation (`train/distill.py`) and optional Expert Iteration (`train/exit.py`) | Tiny 0.5 to 2 MB `FastPolicy` |
| 8. Strong search | Wire `FastPolicy`, `BeliefNet`, `QGRU`, and exact endgame leaf | `fastPolicyAgent`, deterministic CRN `sampleLogits` (`cardbot/policy.h`), `QBlend` + taper, belief-weighted worlds (`sampleWeighted` / `drawWorlds`) | Tournament-strength search |

At every step, `cardbot/eval.h` provides mirrored duplicate-deal evaluation
(`duel` and `duelPaired` for nonlinear metrics like IMPs) with paired 95%
confidence intervals. Games with match-to-target rules (101 in Manille and
Belgian Belote, 151 in Bulgarian Belot) layer match harnesses on top, and
shipped desktop/Android apps reuse the plain C API + JNI pattern, Gradle
`build-logic/`, and the shared Kotlin Multiplatform Compose UI (`platform/`).

## Everything stays customizable

Every step has a default that works for a new game, and every default can be
replaced by the game's own code at no cost in speed (templates and policy
classes in C++, not virtual calls in inner loops; plain functions and classes
to subclass in Python). Nothing is hard-wired that a strong bot may need to
tune:

- **Rules and scoring**: anything a trick-taking game does, through the `Game`
  interface: auctions, trump selection, knocking/doubling multipliers,
  declarations, held-over points, and match targets. The framework only calls
  the interface.
- **Inference and sampling**: a game's own domains (voids, pinned cards,
  announced combination `Placement` mixtures in Belot), its own extra sampler
  state, its own world weights (residual `BeliefNet` over exact `marginals()`,
  play likelihood, auction/knock likelihood), or its own sampler altogether.
- **Search**: every knob open (worlds, oversampling `pool`, racing thresholds
  `race_min` / `race_z`, exact-endgame handoff trick, `QBlend` and late taper,
  overrule `z` / `margin`), and the play-out policy, leaf evaluation, and alpha-beta
  move ordering replaceable; a game can also skip `rolloutAgent` and compose
  `drawWorlds` / `dedupWorlds` / `raceMoves` directly.
- **Networks**: the game's own encoders and feature sizes, its own models (any
  PyTorch module that exports to the `cardbot/models.h` binary layout, or a
  custom forward pass in C++), and per-contract specialists (such as Manille's
  Trump/Mull split, Belot's Suit/NT/AT split, or Bridge's Suit/NT split).
- **Training**: rewards and multiplier normalization, auxiliary training-only
  heads (such as Belot's `32x3` card-ownership head), suit-permutation
  augmentation, exploration, replay, learning rates and schedules, warm starts,
  mixed-table bidding opponents, and hooks at every stage; the trainers are
  building blocks to compose, not a rigid script.
- **Evaluation and app**: duplicate deals, custom paired metrics, and match
  rules; in the app, the game's own deck, calls, screens, localization, and
  themes on the shared `:platform` module.

A game adopts only the parts it wants: [manil-bot](https://github.com/frigoow/manil-bot)
shares `:platform` and `build-logic` while keeping its pre-extraction engine,
while [belote-bot](https://github.com/frigoow/belote-bot) and
CardBot Bridge use the full C++ and Python
stack.

## The game interface (C++)

A plain copyable type, not a base class (`cardbot/game.h`): the search copies
it freely and nothing pays a virtual call.

```cpp
#include "cardbot/game.h"

struct MyGame {                       // copyable
    using Action = int;               // cards 0..N-1, then bids, declarations ...
    static constexpr int kPlayers = 4;
    int toMove() const;
    bool finished() const;
    std::vector<Action> legalActions() const;
    void apply(Action a);
    double payoff(int seat) const;    // when finished, e.g. the seat's team margin
    int team(int seat) const;
    // The position with hidden cards redrawn consistently with what `observer` knows
    // (cardbot/sampler.h's HiddenDeal does the drawing).
    MyGame determinize(int observer, std::mt19937_64& rng) const;
};
```

With that alone you get `randomAgent`, `ismctsAgent`, `rolloutAgent` (flat
determinized play-out search), and duplicate `duel` / `duelPaired`
(`cardbot/agents.h`, `cardbot/eval.h`). For training, an `Encoder`
(`cardbot/env.h`) writes the networks' inputs:

```cpp
struct MyEncoder {
    static constexpr int kStateDim, kPlyDim, kMaxPlies, kActionDim, kMaxLegal;
    static constexpr int kPolicyDim;                                  // optional: fast-policy slots
    MyGame newGame(std::mt19937_64&) const;
    bool learns(const MyGame&) const;                                 // decisions the trainer makes
    MyGame::Action autoAction(const MyGame&, std::mt19937_64&) const; // the others
    int encode(const MyGame&, int seat, float* state, float* history) const;
    void encodeAction(const MyGame&, int seat, MyGame::Action, float* out) const;
    int actionSlot(const MyGame&, int seat, MyGame::Action) const;    // optional, with kPolicyDim
    float reward(const MyGame&, int team) const;
};

// Optional, for games with an auction (steps 5 and 6), cardbot/bidding.h:
struct MyBidEncoder {
    static constexpr int kFeatDim, kHistDim, kMaxHist, kNumBids;
    MyGame newGame(std::mt19937_64&) const;
    bool isBid(const MyGame&) const;                                  // a decision of the auction
    int bidSlot(const MyGame&, int seat, MyGame::Action) const;
    int encode(const MyGame&, int seat, float* feat, float* hist) const;
    float reward(const MyGame&, int team) const;
    MyGame::Action baselineBid(const MyGame&, std::mt19937_64&) const; // step 2
};

PYBIND11_MODULE(mygame_cpp, m) {      // cardbot/python.h
    cardbot::bindBatchEnv<MyGame, MyEncoder, MyBidEncoder>(m, "BatchEnv");
    cardbot::bindBidEnv<MyGame, MyBidEncoder, MyEncoder>(m, "BidEnv");
    cardbot::bindQGru(m);
    cardbot::bindFastPolicy(m);
    cardbot::bindBeliefModel(m);
    cardbot::bindBidModel(m);
}
```

The bid environment's table (which bidder each seat uses on each deal), its
extra bidders, and its play agent are set in C++, so a game can train against
mixed partners or fixed opponents as Bulgarian Belot does.

A game with its own search composes `HiddenDeal`, `drawWorlds` / `dedupWorlds`,
`raceMoves` (with optional `QBlend` and overrule guards), `sampleLogits`, and
`endgame.h` directly from `cardbot/sampler.h`, `cardbot/search.h`,
`cardbot/policy.h`, and `cardbot/endgame.h`.

## Python

```python
import mygame_cpp
from cardbot.models import QGRU, BeliefNet, FastPolicy, BidNet
from cardbot.train import dmc, distill, bidding, exit as exit_train

env = mygame_cpp.BatchEnv(2048, seed=1, threads=4)    # auctions by the baseline bidder
q = QGRU(env.STATE_DIM, env.PLY_DIM, env.ACTION_DIM)
dmc.train(env, q, dmc.DMCConfig(episodes=5_000_000))               # step 4
fast = FastPolicy(env.STATE_DIM, env.POLICY_DIM)
distill.train(env, q, fast, distill.DistillConfig(rounds=50))      # a first fast net
fast.export_bin("fast.bin", tag=b"MYP1")

benv = mygame_cpp.BidEnv(threads=4)
benv.use_play_policy("fast.bin", "MYP1")                           # cards by the fast net
bid = BidNet(benv.FEAT_DIM, benv.HIST_DIM, benv.NUM_BIDS)
bid = bidding.train(benv, bid, bidding.BidConfig(iters=200, out="bid.bin", tag=b"MYB1"))  # step 5
print(bidding.evaluate(benv))                                       # against the baseline bidder

env.use_bid_model("bid.bin", "MYB1")                                # step 6: refit
dmc.train(env, q, dmc.DMCConfig(episodes=1_000_000, lr=1e-4))
fast = FastPolicy(env.STATE_DIM, env.POLICY_DIM)
distill.train(env, q, fast, distill.DistillConfig(rounds=50))       # step 7 (or exit_train.train for ExIt)
fast.export_bin("fast.bin", tag=b"MYP1")
# step 8, C++: rolloutAgent<MyGame>(fastPolicyAgent<MyGame, MyEncoder>(model)), or compose drawWorlds/raceMoves
```

The trainers carry the recipes proven on Manille, Belote, and Bridge (DMC
replay window, history-length buckets, BF16, AdamW and cosine schedules;
1-pass streaming EMA bid trainer with paired-advantage loss; `FastPolicy`
distillation and Expert Iteration), and each game-specific part is a hook:
`dmc.DMCTrainer` exposes `env_flags`, `augment`, `loss`, `after_round`, and
`on_round_end` (used in Belot for $S_3$ suit permutations, the auxiliary
card-ownership head, `BeliefNet` training, evaluation, and checkpoints);
`distill`, `exit`, and `bidding` accept hook functions for collection,
augmentation, target generation, prediction, export, and loss.

## Status

All core C++ and Python building blocks are implemented, tested in CI
(portable and AVX2 C++, Python end-to-end tests on `MiniTricks` and
`MiniTrump`, and Kotlin Multiplatform desktop/Android builds), and proven
across three shipped repositories:

1. **Network kernels & models** (`cardbot/nn.h`, `cardbot/models.h`): portable scalar and AVX2/FMA forward passes for `QGRU`, `FastPolicy`, `BeliefNet` (play-history GRU), and `BidNet`.
2. **World sampler** (`cardbot/sampler.h`): exact DP counting, enumeration, combination `Placement` mixtures (`addPlacement`, `countFor`), uniform and belief-weighted proposal sampling (`HiddenDeal::sampleWeighted`), and exact per-card `marginals()`.
3. **Search, endgame & evaluation** (`cardbot/game.h`, `agents.h`, `policy.h`, `search.h`, `endgame.h`, `eval.h`): `randomAgent`, `ismctsAgent`, `rolloutAgent`, `fastPolicyAgent`, deterministic CRN `sampleLogits`, `drawWorlds` / `dedupWorlds`, work-stealing multi-threaded `raceMoves` with `QBlend` and overrule guards, alpha-beta `endgame.h`, and paired duplicate `duel` / `duelPaired`.
4. **Python trainers** (`python/cardbot/`): `BatchEnv` and `BidEnv` pybind11 templates, `dmc.py` (BF16 DMC self-play with replay), `bidding.py` (counterfactual EMA bidder), `exit.py` (Expert Iteration on search-labeled deals), and `distill.py` (`FastPolicy` distillation).
5. **Shipped games**: [manil-bot](https://github.com/frigoow/manil-bot) (Manille, `:platform` + `build-logic`), [belote-bot](https://github.com/frigoow/belote-bot) (Bulgarian Belot at 58.75% ± 1.74 pp / +61 Elo vs Master + Belgian Belote, full stack), and CardBot Bridge (Contract Bridge, full C++/Python stack, Docker images `ghcr.io/frigoow/cardbot-rl` & `ghcr.io/frigoow/cardbot-brill`).

## Open source

Apache-2.0. Third-party: `ismcsolver` (MIT). See [README.md](../README.md) for cross-game benchmark results, practical training lessons, and a getting-started guide.
