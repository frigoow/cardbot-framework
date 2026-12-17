// game.h, agents.h and eval.h on a toy trick game: 4 players in two teams, 16
// cards (4 suits x 4 ranks), 4 each, follow suit, the highest card of the led
// suit wins, the winner leads; payoff = own team's tricks minus the others'.
#include "cardbot/agents.h"
#include "cardbot/eval.h"
#include "cardbot/game.h"
#include "cardbot/policy.h"
#include "cardbot/search.h"
#include "mini_tricks.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;
#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) { std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond); ++failures; } \
    } while (0)

using G = cardbot_test::MiniTricks;

}  // namespace

int main() {
    const std::function<G(std::uint64_t)> deal = [](std::uint64_t s) { return G::deal(s); };
    // random against random: even, and reproducible whatever the thread count
    const auto r1 = cardbot::duel<G>(deal, cardbot::randomAgent<G>(), cardbot::randomAgent<G>(), 400, 7, 1);
    const auto r2 = cardbot::duel<G>(deal, cardbot::randomAgent<G>(), cardbot::randomAgent<G>(), 400, 7, 4);
    CHECK(r1.mean == r2.mean && r1.ci95 == r2.ci95);
    CHECK(std::fabs(r1.mean) < 3 * r1.ci95 + 1e-9);
    std::printf("random vs random: %+.3f +- %.3f tricks per deal\n", r1.mean, r1.ci95);
    // ISMCTS beats random clearly
    cardbot::IsmctsOptions o;
    o.iterations = 300;
    o.scale = 0.25;
    const auto r3 = cardbot::duel<G>(deal, cardbot::ismctsAgent<G>(o), cardbot::randomAgent<G>(), 150, 3, 4);
    std::printf("ISMCTS-300 vs random: %+.3f +- %.3f tricks per deal (better on %.0f%% of deals)\n", r3.mean, r3.ci95,
                100 * r3.a_better);
    CHECK(r3.mean - r3.ci95 > 0);
    // flat play-out search with random play-outs: beats random, same result for any thread count
    cardbot::RolloutOptions ro;
    ro.worlds = 16;
    const auto r4 = cardbot::duel<G>(deal, cardbot::rolloutAgent<G>(cardbot::randomAgent<G>(), ro), cardbot::randomAgent<G>(), 150, 5, 4);
    ro.threads = 3;
    const auto r5 = cardbot::duel<G>(deal, cardbot::rolloutAgent<G>(cardbot::randomAgent<G>(), ro), cardbot::randomAgent<G>(), 150, 5, 1);
    std::printf("rollout-16 vs random: %+.3f +- %.3f tricks per deal\n", r4.mean, r4.ci95);
    CHECK(r4.mean - r4.ci95 > 0);
    CHECK(r4.mean == r5.mean);
    // custom paired metric (e.g. IMP-like nonlinear score on table0 + table1)
    const auto r6 = cardbot::duelPaired<G>(
        deal, cardbot::rolloutAgent<G>(cardbot::randomAgent<G>(), ro), cardbot::randomAgent<G>(), 150,
        [](double t0, double t1) { return (t0 + t1) > 0 ? 1.0 : (t0 + t1) < 0 ? -1.0 : 0.0; }, 5, 4);
    CHECK(r6.mean - r6.ci95 > 0);
    CHECK(r6.a_better + r6.a_tied <= 1.0 + 1e-9);
    // sampleLogits: argmax at temperature <= 0, deterministic CRN softmax at temperature > 0
    {
        const std::vector<float> lg = {-1.0f, 2.0f, 1.5f};
        CHECK(cardbot::sampleLogits(lg, 0.0, 42, 3) == 1);
        const std::size_t a = cardbot::sampleLogits(lg, 0.5, 42, 3);
        const std::size_t b = cardbot::sampleLogits(lg, 0.5, 42, 3);
        CHECK(a == b);
        std::array<int, 3> counts{};
        for (std::uint64_t s = 0; s < 2000; ++s) ++counts[cardbot::sampleLogits(lg, 0.5, s, 0)];
        CHECK(counts[1] > counts[2] && counts[2] > counts[0] && counts[0] >= 0);
    }
    // dedupWorlds: collapses duplicate keys while preserving multiplicity weights
    {
        cardbot::WorldSet<int> ws;
        ws.states = {10, 20, 10, 30, 20};
        ws.weights = {1.0, 2.5, 1.0, 0.5, 1.5};
        std::vector<int> keys = {2, 1, 2, 3, 1};
        cardbot::dedupWorlds(keys, ws);
        CHECK(ws.states.size() == 3 && ws.weights.size() == 3);
        CHECK(ws.states[0] == 20 && std::fabs(ws.weights[0] - 4.0) < 1e-9);
        CHECK(ws.states[1] == 10 && std::fabs(ws.weights[1] - 2.0) < 1e-9);
        CHECK(ws.states[2] == 30 && std::fabs(ws.weights[2] - 0.5) < 1e-9);
    }
    // duelSeats (4-table cyclic) & duelBalanced2v2 (6-table balanced)
    {
        const auto rs1 = cardbot::duelSeats<G>(deal, cardbot::randomAgent<G>(), cardbot::randomAgent<G>(), 100, 11, 1);
        const auto rs4 = cardbot::duelSeats<G>(deal, cardbot::randomAgent<G>(), cardbot::randomAgent<G>(), 100, 11, 4);
        CHECK(rs1.mean == rs4.mean && rs1.ci95 == rs4.ci95);
        CHECK(std::fabs(rs1.mean) < 3 * rs1.ci95 + 1e-9);
        const auto rsb = cardbot::duelSeats<G>(deal, cardbot::rolloutAgent<G>(cardbot::randomAgent<G>(), ro),
                                               cardbot::randomAgent<G>(), 80, 13, 4);
        CHECK(rsb.mean - rsb.ci95 > 0);
        const auto rb1 =
            cardbot::duelBalanced2v2<G>(deal, cardbot::randomAgent<G>(), cardbot::randomAgent<G>(), 80, 17, 1);
        const auto rb4 =
            cardbot::duelBalanced2v2<G>(deal, cardbot::randomAgent<G>(), cardbot::randomAgent<G>(), 80, 17, 4);
        CHECK(rb1.mean == rb4.mean && rb1.ci95 == rb4.ci95);
        CHECK(std::fabs(rb1.mean) < 3 * rb1.ci95 + 1e-9);
        const auto rbb = cardbot::duelBalanced2v2<G>(deal, cardbot::rolloutAgent<G>(cardbot::randomAgent<G>(), ro),
                                                     cardbot::randomAgent<G>(), 60, 19, 4);
        CHECK(rbb.mean - rbb.ci95 > 0);
    }
    if (failures) { std::fprintf(stderr, "%d check(s) failed\n", failures); return 1; }
    std::printf("cardbot agents: all checks passed\n");
    return 0;
}
